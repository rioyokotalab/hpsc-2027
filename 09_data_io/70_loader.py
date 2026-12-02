# Homework: a sharded loader. Copy this file to my_loader.py and fix it; check with
#   python check_loader.py my_loader.py
# make_loader(files, rank, world, workers, B, seed, start) returns an iterable of int64 batches of
# shape [b, T + 1] (b <= B) for one rank. Over all ranks, one epoch must yield every window
# shard[i*(T+1) : (i+1)*(T+1)] of every shard exactly once, in an order set by seed, and
# make_loader(..., start=s) must yield the same batches as batches s, s+1, ... of start=0.
# This version splits shards by rank only, ignores seed and start, and repeats windows when workers > 0.
import numpy as np, torch
from torch.utils.data import IterableDataset, DataLoader
T = 1024

class Shards(IterableDataset):
    def __init__(self, files, rank, world): self.files, self.rank, self.world = files, rank, world
    def __iter__(self):
        for f in self.files[self.rank::self.world]:
            a = np.memmap(f, dtype=np.uint16, mode="r")
            for i in range(len(a) // (T + 1)):
                yield torch.from_numpy(a[i * (T + 1):(i + 1) * (T + 1)].astype(np.int64))

def make_loader(files, rank, world, workers, B=8, seed=0, start=0):
    return DataLoader(Shards(files, rank, world), batch_size=B, num_workers=workers)
