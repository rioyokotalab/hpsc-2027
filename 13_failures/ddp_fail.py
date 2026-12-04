"""Lecture 13 (instructor demo, 2 GPUs): one gradient all-reduce per step, broken on purpose.

  TORCH_FR_BUFFER_SIZE=2000 TORCH_FR_DUMP_ON_TIMEOUT=1 TORCH_FR_DUMP_TEMP_FILE=$PWD/fr/rank_ \\
  torchrun --nproc-per-node 2 ddp_fail.py --mode MODE
    ok         20 healthy steps
    stall      rank 1 never returns from its input pipeline at step 10
    logonly0   only rank 0 calls an extra all-reduce (for logging) at step 10
    gpuslow    rank 1 has 3x the GPU work every step
    cpuslow    rank 1 spends 250 ms on the CPU (input pipeline) every step
Per step and rank it prints the step's wall time, the GPU compute time (CUDA events) and the time inside the
all-reduce. Every rank writes the stacks of all its threads to stacks_<mode>_rank<r>.txt if it is still running
after steps + timeout - 20 s (60 s with the defaults: just before a collective that hangs from step 10 times out).
"""
import argparse, datetime, faulthandler, json, sys, time
import torch, torch.distributed as dist

p = argparse.ArgumentParser()
p.add_argument("--mode", default="ok", choices=["ok", "stall", "logonly0", "gpuslow", "cpuslow"])
p.add_argument("--steps", type=int, default=20)
p.add_argument("--timeout", type=int, default=60)
args = p.parse_args()
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=args.timeout))
r = dist.get_rank(); torch.cuda.set_device(r)
stacks = open(f"stacks_{args.mode}_rank{r}.txt", "w")  # each rank writes the stacks of all its threads here
faulthandler.dump_traceback_later(args.steps + args.timeout - 20, exit=False, file=stacks)  # if still running


def load_batch(step):
    """Stands for the input pipeline (reading and decoding data)."""
    if args.mode == "stall" and r == 1 and step == 10:
        time.sleep(3600)  # e.g. a read from a file system that never answers
    if args.mode == "cpuslow" and r == 1:
        time.sleep(0.25)


N = 4096
a = torch.randn(N, N, device="cuda")
grad = torch.randn(25_000_000, device="cuda")  # 100 MB of float32 "gradients"
reps = 3 if (args.mode == "gpuslow" and r == 1) else 1
ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
for step in range(args.steps):
    t0 = time.time()
    load_batch(step)
    ev[0].record()
    for _ in range(20 * reps):
        b = a @ a
    ev[1].record()
    dist.all_reduce(grad)
    ev[2].record()
    if args.mode == "logonly0" and r == 0 and step == 10:
        loss = torch.ones(1, device="cuda")
        dist.all_reduce(loss)  # a collective inside "if rank == 0": rank 1 never calls it
    torch.cuda.synchronize()
    print(json.dumps({"rank": r, "step": step, "wall_ms": round(1000 * (time.time() - t0), 2),
                      "compute_ms": round(ev[0].elapsed_time(ev[1]), 2),
                      "allreduce_ms": round(ev[1].elapsed_time(ev[2]), 2)}), flush=True)
faulthandler.cancel_dump_traceback_later()
if args.mode in ("ok", "gpuslow", "cpuslow"):  # the transfer alone: everyone arrives together
    t = []
    for _ in range(10):
        dist.barrier(); torch.cuda.synchronize()
        ev[1].record(); dist.all_reduce(grad); ev[2].record(); torch.cuda.synchronize()
        t.append(ev[1].elapsed_time(ev[2]))
    print(json.dumps({"rank": r, "transfer_alone_ms": round(sorted(t)[5], 2)}), flush=True)
dist.destroy_process_group()
