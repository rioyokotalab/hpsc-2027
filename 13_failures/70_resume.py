"""Homework 13: resume exactly.

This script trains the Lecture 13 model with a PyTorch DataLoader (2 worker processes, documents in shuffled order,
a random crop of each document) and saves a checkpoint into --dir every 25 steps. When --dir already holds a
checkpoint, it continues from there. Today the resumed run is not the same computation as an uninterrupted one.

Make it so:   cp 70_resume.py my_resume.py, edit my_resume.py, then   python check_resume.py my_resume.py
The checker kills your program at three points, restarts it each time, and compares every step's loss and the final
weights bit for bit with an uninterrupted run. Change save_checkpoint, load_checkpoint and the data pipeline as
you like, but keep what the run computes: a new shuffled order of all 4,000 documents in every epoch, a random crop
of each document, dropout, and the model, optimizer, learning rate, schedule, batch size and number of steps. Each
step prints the first four documents and crop offsets of its batch; a restart must continue at the checkpoint, not
recompute the steps before it.
"""
import argparse, json, math, os, time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from lm import V, T, LM, make_data, param_bits



class Crops(Dataset):
    """4,000 documents of 2T + 1 tokens; item i is a random window of T + 1 tokens from document i."""
    def __init__(self, seed):
        self.x, _ = make_data(n=4000, length=2 * T + 1)
        self.seed = seed

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        s = int(torch.randint(0, T + 1, ()))  # drawn from this worker's random number generator
        return self.x[i, s:s + T + 1], i, s  # the window, its document and its offset


def save_checkpoint(path, step, model, opt, sched, loader):
    torch.save({"step": step, "model": model.state_dict()}, path)  # only the weights


def load_checkpoint(path, model, opt, sched, loader):
    ck = torch.load(path, weights_only=False)
    model.load_state_dict(ck["model"])
    return ck["step"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--dir", default="run")
    p.add_argument("--save_every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    dev = "cuda"
    torch.manual_seed(args.seed)
    loader = DataLoader(Crops(args.seed), batch_size=64, shuffle=True, num_workers=2, drop_last=True)
    model = LM().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    warm = 30
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    os.makedirs(args.dir, exist_ok=True)
    path = os.path.join(args.dir, "ckpt.pt")
    step = load_checkpoint(path, model, opt, sched, loader) if os.path.exists(path) else 0
    print(json.dumps({"start": step}), flush=True)

    it = iter(loader)
    t0 = time.time()
    while step < args.steps:
        try:
            xy = next(it)
        except StopIteration:  # end of an epoch: a new shuffled order
            it = iter(loader)
            xy = next(it)
        xy, docs, crops = xy
        xy = xy.to(dev)
        loss = F.cross_entropy(model(xy[:, :-1]).reshape(-1, V), xy[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step(); step += 1
        print(json.dumps({"step": step, "loss": loss.item(), "bits": loss.item().hex(),
                          "docs": docs[:4].tolist(), "crops": crops[:4].tolist()}), flush=True)
        if step % args.save_every == 0:
            save_checkpoint(path, step, model, opt, sched, loader)
    print(json.dumps({"done": step, "s": round(time.time() - t0, 2), "param_bits": param_bits(model)}), flush=True)


if __name__ == "__main__":  # DataLoader workers re-import this file
    main()
