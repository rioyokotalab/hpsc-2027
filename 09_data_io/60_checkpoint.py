# Save and load the training state of the 1.5B GPT (FSDP on 4 GPUs, AdamW) with
# torch.distributed.checkpoint (DCP): every rank writes its own shard.
# torchrun --standalone --nproc_per_node=4 60_checkpoint.py DIR [DIR ...]
import sys, os, time, shutil, torch, torch.distributed as dist, torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from gpt import GPT
dist.init_process_group("cpu:gloo,cuda:nccl"); r, p = dist.get_rank(), dist.get_world_size()   # gloo: async_save works on CPU
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
T = 1024
torch.manual_seed(0)
with torch.device("meta"):
    model = GPT(T=T, d=1600, L=48, h=25)
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for b in model.blocks: fully_shard(b, mp_policy=mp)
fully_shard(model, mp_policy=mp)
model.to_empty(device="cuda"); model.init_weights()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
g = torch.Generator(device="cuda").manual_seed(r)
x = torch.randint(0, 50257, (8, T + 1), device="cuda", generator=g)   # 8 sequences per GPU, as in 50_feed
def step():
    loss = model(x[:, :-1], x[:, 1:]); loss.backward(); opt.step(); opt.zero_grad(); return loss
for _ in range(2): step()                         # creates the Adam state
torch.cuda.synchronize()
def timed(f):
    dist.barrier(); t0 = time.perf_counter(); out = f(); dist.barrier(); return time.perf_counter() - t0, out
for d in sys.argv[1:]:
    d = os.path.expandvars(d) + "/ckpt"
    if r == 0: shutil.rmtree(d, ignore_errors=True)
    msd, osd = get_state_dict(model, opt)
    state = {"model": msd, "optim": osd, "step": 2}
    t, _ = timed(lambda: dcp.save(state, checkpoint_id=d))
    size = sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d))
    if r == 0: print(f"save  {d}: {size/1e9:.2f} GB in {t:.2f} s ({size/t/1e9:.2f} GB/s)", flush=True)
    def steps(k):                                 # k training steps, ms per step
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(k): step()
        torch.cuda.synchronize(); return (time.perf_counter() - t0) / k * 1e3
    base = steps(5)
    t, fut = timed(lambda: dcp.async_save(state, checkpoint_id=d + "_async"))
    t1 = time.perf_counter(); n = 0; flag = torch.zeros(1, device="cuda")
    while True:                                   # train while the save is written in the background
        flag[0] = 1.0 if fut.done() else 0.0; dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if flag.item() == 1.0: break
        step(); n += 1
    torch.cuda.synchronize(); tw = time.perf_counter() - t1; fut.result()
    if r == 0: print(f"async {d}: training blocked {t:.2f} s, background write {tw:.2f} s more, "
                     f"{n} training steps meanwhile at {tw / max(n, 1) * 1e3:.0f} ms (no save: {base:.0f} ms)", flush=True)
    t, _ = timed(lambda: dcp.load(state, checkpoint_id=d))
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    if r == 0: print(f"load  {d}: {t:.2f} s ({size/t/1e9:.2f} GB/s)", flush=True)
    if r == 0: shutil.rmtree(d, ignore_errors=True); shutil.rmtree(d + "_async", ignore_errors=True)
    dist.barrier()
# Baseline: gather the full state on rank 0 and write one file with torch.save (one writer)
from torch.distributed.checkpoint.state_dict import StateDictOptions
for d in sys.argv[1:]:
    d = os.path.expandvars(d)
    t, (msd, osd) = timed(lambda: get_state_dict(model, opt, options=StateDictOptions(full_state_dict=True, cpu_offload=True)))
    if r == 0:
        t1 = time.perf_counter()
        with open(f"{d}/full.pt", "wb") as f:
            torch.save({"model": msd, "optim": osd}, f); f.flush(); os.fsync(f.fileno())
        tw = time.perf_counter() - t1; size = os.path.getsize(f"{d}/full.pt")
        print(f"torch.save one writer {d}: gather to CPU {t:.2f} s, write {size/1e9:.2f} GB in {tw:.2f} s ({size/tw/1e9:.2f} GB/s)", flush=True)
        os.remove(f"{d}/full.pt")
    del msd, osd; dist.barrier()
n = sum(q.numel() for q in model.parameters())
if r == 0: print(f"parameters {n/1e9:.2f} B: FP32 weights {4*n/1e9:.1f} GB + Adam m, v {8*n/1e9:.1f} GB = {12*n/1e9:.1f} GB")
dist.destroy_process_group()
