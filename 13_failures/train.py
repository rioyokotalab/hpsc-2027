"""Lecture 13: a small language model whose training we break, and resume, on purpose.

Every step prints one JSON line: step, loss, the exact bits of the loss (float.hex), gradient norm, memory.

  python train.py                                    # 300 healthy steps
  python train.py --deterministic                    # same bits in every run
  python train.py --bug leak --mem_cap 4             # keeps every step's logits: out of memory after a while
  python train.py --bug bigbatch --mem_cap 4         # a batch 16x larger: out of memory at once
  python train.py --bug emptydoc --trace             # loss = per-document mean: nan for an empty document
  python train.py --deterministic --stop 150 --ckpt c.pt                        # save at step 150, exit
  python train.py --deterministic --resume c.pt --keep model,opt,sched,rng,data # continue from it
"""
import argparse, contextlib, json, math, os, sys, time

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=300)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--bug", default="none", choices=["none", "leak", "bigbatch", "emptydoc"])
p.add_argument("--mem_cap", type=float, default=0, help="GB this process may allocate (0 = no cap)")
p.add_argument("--deterministic", action="store_true")
p.add_argument("--trace", action="store_true", help="report the first module whose output is not finite")
p.add_argument("--stop", type=int, default=0, help="save a checkpoint after this many steps and exit")
p.add_argument("--ckpt", default="ckpt.pt")
p.add_argument("--resume", default="")
p.add_argument("--keep", default="model,opt,sched,rng,data", help="state items restored by --resume")
p.add_argument("--every", type=int, default=1, help="print every n steps")
p.add_argument("--order_seed", type=int, default=None, help="seed of the document order only (default: --seed)")
p.add_argument("--attention", default="auto", choices=["auto", "math"], help="math: plain matmul+softmax attention")
p.add_argument("--docs", default="", help="only compute the loss of these documents (comma-separated ids) and exit")
args = p.parse_args()

if args.deterministic:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # must be set before CUDA starts
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from lm import V, T, LM, make_data, param_bits

dev = "cuda"
if args.deterministic:
    torch.use_deterministic_algorithms(True)
if args.mem_cap:
    torch.cuda.set_per_process_memory_fraction(args.mem_cap * 1e9 / torch.cuda.get_device_properties(0).total_memory)

torch.manual_seed(args.seed)
data, lens = make_data()
model = LM().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
warm = 30  # linear warm-up, then cosine decay to 0 at args.steps
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
batch = args.batch * (16 if args.bug == "bigbatch" else 1)
gdata = torch.Generator().manual_seed(args.seed if args.order_seed is None else args.order_seed)  # document order
cursor = {"epoch": 0, "pos": 0, "perm": torch.randperm(len(data), generator=gdata)}
step = 0

first_bad = []
if args.trace:  # forward hooks: remember the first module (in call order) whose output has inf or nan
    def hook(name, out):
        if not first_bad and isinstance(out, torch.Tensor) and not torch.isfinite(out).all():
            first_bad.append(name)
    for n, m in model.named_modules():
        if n:
            m.register_forward_hook(lambda m, i, o, n=n: hook(n, o))

if args.resume:
    ck = torch.load(args.resume, weights_only=False)
    keep = set(args.keep.split(","))
    if "model" in keep: model.load_state_dict(ck["model"])
    if "opt" in keep: opt.load_state_dict(ck["opt"])
    if "sched" in keep: sched.load_state_dict(ck["sched"])
    if "rng" in keep: torch.set_rng_state(ck["rng_cpu"]); torch.cuda.set_rng_state(ck["rng_cuda"])
    if "data" in keep: gdata.set_state(ck["rng_data"]); cursor = ck["cursor"]
    step = ck["step"]


def next_batch():
    if cursor["pos"] + batch > len(data):  # new epoch, new order
        cursor.update(epoch=cursor["epoch"] + 1, pos=0, perm=torch.randperm(len(data), generator=gdata))
    idx = cursor["perm"][cursor["pos"]:cursor["pos"] + batch]
    cursor["pos"] += batch
    xy = data[idx].to(dev)
    mask = (torch.arange(T, device=dev) < lens[idx].to(dev)[:, None]).float()  # 1 for real tokens
    return idx, xy[:, :-1], xy[:, 1:], mask


def loss_of(logits, y, mask):
    tok = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").view(-1, T)
    if args.bug == "emptydoc":  # mean over each document, then over documents: 0/0 for an empty one
        return ((tok * mask).sum(1) / mask.sum(1)).mean()
    return (tok * mask).sum() / mask.sum()  # mean over all real tokens


if args.docs:  # replay: the loss of the given documents only
    idx = torch.tensor([int(i) for i in args.docs.split(",")])
    xy = data[idx].to(dev)
    mask = (torch.arange(T, device=dev) < lens[idx].to(dev)[:, None]).float()
    print(json.dumps({"docs": idx.tolist(), "lengths": lens[idx].tolist(),
                      "loss": loss_of(model(xy[:, :-1]), xy[:, 1:], mask).item()}))
    sys.exit(0)

attention = sdpa_kernel(SDPBackend.MATH) if args.attention == "math" else contextlib.nullcontext()
attention.__enter__()
history, times = [], []
torch.cuda.synchronize(); t0 = time.time()
while step < args.steps:
    idx, x, y, mask = next_batch()
    try:
        logits = model(x)
        loss = loss_of(logits, y, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
    except torch.OutOfMemoryError as e:
        print(json.dumps({"step": step + 1, "error": "OutOfMemoryError", "msg": str(e).split(". ")[0],
                          "alloc_MB": round(torch.cuda.memory_allocated() / 1e6, 1)}), flush=True)
        sys.exit(1)
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9).item()
    opt.step(); sched.step(); step += 1
    history.append(logits if args.bug == "leak" else loss.item())  # the leak keeps every step's logits
    lv = loss.item()
    times.append(time.time())
    if step % args.every == 0 or not math.isfinite(lv) or step == args.steps:
        print(json.dumps({"step": step, "loss": lv, "bits": float(lv).hex(), "gnorm": gnorm,
                          "w": param_bits(model) if args.every == 1 else None,
                          "alloc_MB": round(torch.cuda.memory_allocated() / 1e6, 1),
                          "reserved_MB": round(torch.cuda.memory_reserved() / 1e6, 1),
                          "peak_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1)}), flush=True)
    if not math.isfinite(lv):
        print(json.dumps({"step": step, "error": "loss is not finite",
                          "first_nonfinite_module": first_bad[0] if first_bad else None,
                          "empty_documents_in_batch": [int(i) for i in idx if lens[i] == 0]}), flush=True)
        sys.exit(2)
    if args.stop and step == args.stop:
        torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(), "rng_data": gdata.get_state(),
                    "cursor": cursor}, args.ckpt)
        break
torch.cuda.synchronize()
model.eval()  # held-out loss: the last 1,000 documents' first 128 tokens under a fixed model, no dropout
with torch.no_grad():
    xy = make_data(21000)[0][20000:].to(dev)
    ev = F.cross_entropy(model(xy[:, :-1]).reshape(-1, V), xy[:, 1:].reshape(-1)).item()
ms = 1000 * (times[-1] - times[min(20, len(times) - 1)]) / max(1, len(times) - 21)
print(json.dumps({"done": step, "s": round(time.time() - t0, 2), "ms_per_step": round(ms, 2), "eval_loss": ev,
                  "param_bits": param_bits(model), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name()}), flush=True)
