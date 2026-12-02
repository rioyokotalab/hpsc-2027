# Train the 1.5B GPT with DDP (8 sequences of 1,024 tokens per GPU) and feed it from
#  synthetic: random tokens already on the GPU (Lectures 6-8)
#  shards:    pre-tokenized uint16 shards, memory-mapped, DataLoader with W workers
#  text:      parquet text tokenized on the fly by W DataLoader workers
# torchrun --standalone --nproc_per_node=4 50_feed.py synthetic|shards DIR|text PARQUET W [STEPS]
import sys, os, time, numpy as np, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from gpt import GPT
B, T = 8, 1024
mode = sys.argv[1]
dist.init_process_group("nccl"); r, p = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def lanes():
    w = get_worker_info(); wid, nw = (w.id, w.num_workers) if w else (0, 1)
    return r + p * wid, p * nw          # lane = rank + ranks x worker: each rank's share, split by worker

class Shards(IterableDataset):
    def __init__(self, d): self.files = sorted(f"{d}/{f}" for f in os.listdir(d))
    def __iter__(self):
        lane, nl = lanes()
        for f in self.files[lane::nl]:
            a = np.memmap(f, dtype=np.uint16, mode="r")
            for i in range(0, len(a) - T - 1, T + 1):
                yield torch.from_numpy(a[i:i + T + 1].astype(np.int64))

class Text(IterableDataset):
    # yields (sequence, seconds spent reading+decoding parquet, seconds tokenizing) per sequence
    def __init__(self, path): self.path = path
    def __iter__(self):
        import pyarrow.parquet as pq, tiktoken
        enc = tiktoken.get_encoding("gpt2"); lane, nl = lanes(); buf = []; tr = tt = 0.0
        pf = pq.ParquetFile(self.path)
        for rg in range(lane, pf.num_row_groups, nl):
            t0 = time.perf_counter()
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            tr += time.perf_counter() - t0
            for t in texts:
                t0 = time.perf_counter(); buf += enc.encode_ordinary(t) + [enc.eot_token]; tt += time.perf_counter() - t0
                while len(buf) >= T + 1:
                    yield torch.tensor(buf[:T + 1]), torch.tensor([tr, tt]); buf = buf[T + 1:]; tr = tt = 0.0

steps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
if mode == "synthetic":
    g = torch.Generator(device="cuda").manual_seed(r)
    fixed = torch.randint(0, 50257, (B, T + 1), device="cuda", generator=g)
    batches = iter(lambda: fixed, None)
else:
    W = int(sys.argv[3])
    ds = Shards(sys.argv[2]) if mode == "shards" else Text(sys.argv[2])
    batches = iter(DataLoader(ds, batch_size=B, num_workers=W, pin_memory=True, prefetch_factor=4 if W else None,
                              multiprocessing_context="fork" if W else None))   # Python 3.14 default (forkserver) re-runs this script
torch.manual_seed(0)
m = GPT(T=T, d=1600, L=48, h=25).cuda()
model = DDP(m, device_ids=[torch.cuda.current_device()], bucket_cap_mb=25, gradient_as_bucket_view=True)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=True)
wait = comp = 0.0; stage = torch.zeros(2)
dist.barrier(); tstart = time.perf_counter()
for s in range(steps):
    if s == 5: torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter(); wait = comp = 0.0; stage.zero_()
    tw = time.perf_counter()
    batch = next(batches)
    if isinstance(batch, (list, tuple)): batch, st_ = batch; stage += st_.sum(0)
    batch = batch.cuda(non_blocking=True)
    tc = time.perf_counter(); wait += tc - tw
    if s == 0: first = tc - tstart
    with torch.autocast("cuda", torch.bfloat16):
        loss = model(batch[:, :-1], batch[:, 1:]); loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); comp += time.perf_counter() - tc
k = steps - 5
t = (time.perf_counter() - t0) / k
st = torch.tensor([t, wait / k, comp / k, first, stage[0] / k, stage[1] / k], device="cuda"); dist.all_reduce(st, op=dist.ReduceOp.MAX)
if r == 0:
    print(f"feed {mode:9s} {sys.argv[3] if mode != 'synthetic' else '':>3s} workers: step {st[0]*1e3:7.1f} ms = "
          f"wait for data {st[1]*1e3:7.1f} + compute {st[2]*1e3:6.1f} ms, {p*B*T/st[0]:9.0f} tokens/s, first batch {st[3]:.2f} s"
          + (f"; per step on one rank: parquet read+decode {st[4]*1e3:6.1f} ms, tokenize {st[5]*1e3:6.1f} ms (CPU time in workers)" if mode == "text" else ""),
          flush=True)
dist.destroy_process_group()
