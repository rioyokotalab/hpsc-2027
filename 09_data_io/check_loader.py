# Homework checker: runs your make_loader on 16 synthetic uint16 shards (random tokens, written to a
# temporary folder) for 4 ranks, on the CPU, and checks
#  1. exactly once: every window comes once over 4 ranks, with 0, 1 and 4 workers
#  2. shuffled: seed 1 gives a different order from seed 0
#  3. resumable: start=s gives batches s, s+1, ... of start=0 (s = 7, 4 workers)
#  4. fast: distinct tokens/s on rank 0 with 4 workers, at least RATE (10 times what one H100 trains on)
# Usage: python check_loader.py my_loader.py
import importlib, hashlib, sys, tempfile, time, os, numpy as np
RANKS, SHARDS, B, RATE = 4, 16, 8, 250_000
def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[1])))     # importable by the worker processes too
    L = importlib.import_module(os.path.basename(sys.argv[1]).removesuffix(".py")); T = L.T
    tmp = tempfile.TemporaryDirectory(); rng = np.random.default_rng(0); files, want = [], set()
    for k in range(SHARDS):
        a = rng.integers(0, 50257, 1_000_000 + 997 * k, dtype=np.uint16); f = f"{tmp.name}/shard_{k:03d}.bin"
        a.tofile(f); files.append(f)
        want |= {hashlib.blake2b(a[i * (T + 1):(i + 1) * (T + 1)].astype(np.int64).tobytes(), digest_size=8).digest()
                 for i in range(len(a) // (T + 1))}
    def run(rank, workers, seed=0, start=0, n=None):
        out = []
        for b in L.make_loader(files, rank, RANKS, workers, B, seed, start):
            assert b.dim() == 2 and b.shape[1] == T + 1 and b.shape[0] <= B, f"batch shape {tuple(b.shape)}"
            out.append(b)
            if n is not None and len(out) == n: break
        return out
    def keys(batches): return [hashlib.blake2b(row.numpy().astype(np.int64).tobytes(), digest_size=8).digest() for b in batches for row in b]
    ok = True
    def report(name, good, msg):
        nonlocal ok; ok &= good; print(f"{'pass' if good else 'FAIL'}  {name:12s} {msg}")
    for w in (0, 1, 4):
        got = [k for r in range(RANKS) for k in keys(run(r, w))]
        report(f"once, {w} wk", len(got) == len(want) == len(set(got)) and set(got) == want,
               f"{len(want)} windows: {len(got)} yielded, {len(set(got))} distinct, {len(want - set(got))} missing")
    a, b = keys(run(0, 0, seed=0, n=4)), keys(run(0, 0, seed=1, n=4))
    report("shuffled", a != b, "seed 0 and seed 1 give " + ("different" if a != b else "the same") + " first batches")
    full = run(0, 4, n=12); part = run(0, 4, start=7, n=5)
    same = len(part) == 5 and all(x.shape == y.shape and bool((x == y).all()) for x, y in zip(full[7:], part))
    report("resumable", same, "start=7 " + ("matches" if same else "does not match") + " batches 7-11 of the full run")
    t0 = time.perf_counter(); n = len(set(keys(run(0, 4)))) * (T + 1); dt = time.perf_counter() - t0   # distinct windows only
    report("fast", n / dt >= RATE, f"rank 0, 4 workers: {n/dt:,.0f} tokens/s ({n:,} tokens in {dt:.2f} s; need {RATE:,})")
    print("PASS" if ok else "FAIL")

if __name__ == "__main__":   # DataLoader workers import this file (Python 3.14 forkserver)
    main()
