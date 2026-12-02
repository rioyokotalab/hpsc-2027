# Does every sample come exactly once when 4 ranks each run a DataLoader with W workers?
# python 40_split.py W
import sys
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
N, RANKS = 1000, 4

class Naive(IterableDataset):          # split by rank only: every worker copy repeats the rank's samples
    def __init__(self, rank): self.rank = rank
    def __iter__(self): return iter(range(self.rank, N, RANKS))

class Split(IterableDataset):          # split by rank, then by worker
    def __init__(self, rank): self.rank = rank
    def __iter__(self):
        w = get_worker_info(); wid, nw = (w.id, w.num_workers) if w else (0, 1)
        return iter(range(self.rank + RANKS * wid, N, RANKS * nw))   # lane = rank + ranks x worker

if __name__ == "__main__":             # the workers import this file, so the test runs only in the main process
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for cls in (Naive, Split):
        seen = []
        for r in range(RANKS):
            for b in DataLoader(cls(r), batch_size=10, num_workers=W): seen += b.tolist()
        print(f"{cls.__name__:5s} {RANKS} ranks x {W} workers: {len(seen)} samples, {len(set(seen))} unique, "
              f"missing {N - len(set(seen))} (expected {N} once each)")
