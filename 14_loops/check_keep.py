"""Checker for the Lecture 14 homework (standard library only, any computer).

python check_keep.py my_keep.py

1. Simulation: candidates whose true effect on val_bpb is known, with the run-to-run noise we measured
   (loop_trials.json: sigma from repeated runs of the unchanged code). 20,000 decisions per effect size.
   The current best (parent) is re-run once and shared by all candidates, so only candidate re-runs count.
2. Replay (illustration only, not graded): the candidates of our agent loop with their real loop run and three real
   re-runs. The column "held-out change" is the mean held-out (test) bpb of those same three re-runs, so it is not
   independent of what your rule sees; it only shows how your rule would have treated our loop.
"""
import importlib.util, json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "loop_trials.json")))
SIGMA = DATA["sigma"]
EFFECTS = [+0.005, 0.0, -0.002, -0.004, -0.008, -0.015]      # true change of val_bpb (negative = better)
N_SIM = 20000
LIMITS = dict(false_keep=0.05, detect=0.90, detect_at=-0.008, cost=2.0)


class Runs:
    """Gives run k of a commit; counts each re-run (k >= 1) once."""
    def __init__(self, values, free=()):
        self.values, self.paid, self.free = values, set(), set(free)

    def __call__(self, commit, k):
        if not isinstance(k, int) or not 0 <= k <= 3:
            raise ValueError(f"run k must be 0, 1, 2 or 3 (got {k!r})")
        if k >= 1 and commit not in self.free:
            self.paid.add((commit, k))
        return self.values[commit][k]


def load(path):
    spec = importlib.util.spec_from_file_location("rule", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.decide


def simulate(decide, rng):
    rows = []
    for d in EFFECTS:
        keeps = cost = 0
        for _ in range(N_SIM):
            base = 1.12
            vals = {"parent": [base + rng.gauss(0, SIGMA) for _ in range(4)],
                    "cand": [base + d + rng.gauss(0, SIGMA) for _ in range(4)]}
            r = Runs(vals, free=["parent"])   # the best commit is re-run once and shared by all candidates
            keeps += bool(decide(r, "parent", "cand"))
            cost += len(r.paid)
        rows.append((d, keeps / N_SIM, cost / N_SIM))
    return rows


def replay(decide):
    vals = {c["commit"]: [c["loop_val"]] + c["rerun_val"] for c in DATA["trials"]}
    test = {c["commit"]: sum(c["rerun_test"]) / 3 for c in DATA["trials"]}
    r = Runs(vals)
    out = []
    for c in DATA["trials"][1:]:
        p = c["parent"]
        keep = bool(decide(r, p, c["commit"]))
        out.append((c["commit"], c["desc"], keep, c["loop_status"] == "keep", test[c["commit"]] - test[p]))
    return out, len(r.paid)


def main():
    decide = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "70_keep.py"))
    rng = random.Random(14)
    print(f"noise: sigma = {SIGMA:.4f} val_bpb per run (measured)\n")
    print("1. simulation (20,000 candidates per row)")
    print("   true change   kept    extra runs per candidate")
    ok = True
    rows = simulate(decide, rng)
    for d, k, c in rows:
        print(f"   {d:+.3f}       {k:6.1%}   {c:4.2f}")
    fk = max(k for d, k, c in rows if d >= 0)
    det = min(k for d, k, c in rows if d <= LIMITS["detect_at"])
    cost = sum(c for d, k, c in rows) / len(rows)
    checks = [(f"keeps a change that is not better (true change >= 0) at most {LIMITS['false_keep']:.0%} of the time",
               fk <= LIMITS["false_keep"], f"{fk:.1%}"),
              (f"keeps a change of {LIMITS['detect_at']} or better at least {LIMITS['detect']:.0%} of the time",
               det >= LIMITS["detect"], f"{det:.1%}"),
              (f"uses at most {LIMITS['cost']} extra runs per candidate on average", cost <= LIMITS["cost"], f"{cost:.2f}")]
    for text, good, val in checks:
        print(f"   {'PASS' if good else 'FAIL'}  {text}: {val}")
        ok &= good
    out, paid = replay(decide)
    print(f"\n2. replay of our loop, illustration only ({len(out)} candidates; held-out change = mean of the same three re-runs)")
    print("   commit   loop   yours  held-out change  description")
    for c, desc, keep, loop_keep, dt in out:
        print(f"   {c}  {'keep' if loop_keep else '-   '}   {'keep' if keep else '-   '}   {dt:+.4f}        {desc[:44]}")
    print(f"   extra runs: {paid} (about {paid * 5.9 / 60:.1f} GPU-hours on the lab A100)")
    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
