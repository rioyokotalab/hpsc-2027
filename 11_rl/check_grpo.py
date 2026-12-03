# Checker for the Lecture 11 homework: python check_grpo.py my_grpo.py
# Runs on any computer (Python 3, standard library only).
import importlib.util, math, random, sys


def load(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.grpo_loss


def reference(groups, eps):
    adv, total, ntok = [], 0.0, 0
    for g in groups:
        rs = [a["reward"] for a in g]
        mu = sum(rs) / len(rs)
        sd = math.sqrt(sum((r - mu) ** 2 for r in rs) / len(rs))
        adv.append([(r - mu) / (sd + 1e-4) for r in rs])
    for g, ad in zip(groups, adv):
        for a, A in zip(g, ad):
            for new, old in zip(a["new"], a["old"]):
                r = math.exp(new - old)
                total += -min(r * A, min(max(r, 1 - eps), 1 + eps) * A)
                ntok += 1
    return total / ntok, adv


def case(rng, n_groups, size, spread):
    groups = []
    for _ in range(n_groups):
        p = rng.choice([0.0, 1.0, rng.random()])           # some groups all wrong or all right
        g = []
        for _ in range(size):
            n = rng.randint(1, 12)                         # answers of different lengths
            old = [math.log(rng.uniform(0.05, 1.0)) for _ in range(n)]
            g.append(dict(reward=float(rng.random() < p), old=old,
                          new=[o + rng.gauss(0, spread) for o in old]))
        groups.append(g)
    return groups


def main():
    f = load(sys.argv[1])
    rng, bad = random.Random(11), []
    named = {
        "one group, ratios near 1": case(random.Random(1), 1, 8, 0.01),
        "groups with all-equal rewards": [[dict(reward=1.0, old=[-1.0], new=[-0.5])] * 4,
                                          [dict(reward=0.0, old=[-2.0, -1.0], new=[-1.0, -1.5])] * 4],
        "negative advantage, ratio above 1 + eps": [[dict(reward=0.0, old=[-1.0], new=[-0.1]),
                                                     dict(reward=1.0, old=[-0.1], new=[-0.1])]],
        "stale data, large ratios": case(random.Random(2), 6, 8, 0.8),
    }
    tests = list(named.items()) + [(f"random batch {i}", case(rng, rng.randint(1, 8), rng.choice([2, 4, 8, 16]),
                                                               rng.choice([0.0, 0.05, 0.3, 1.0]))) for i in range(200)]
    for name, groups in tests:
        snapshot = repr(groups)
        loss, adv = f(groups, 0.2)
        rl, ra = reference(groups, 0.2)
        ok = repr(groups) == snapshot and abs(loss - rl) < 1e-9 * max(1, abs(rl)) and len(adv) == len(ra) and \
            all(len(x) == len(y) and all(abs(u - v) < 1e-9 for u, v in zip(x, y)) for x, y in zip(adv, ra))
        if not ok:
            bad.append(name)
            if len(bad) <= 3:
                print(f"FAIL {name}: loss {loss:.6f}, expected {rl:.6f}")
    for name in named:
        print(f"{name:42s} {'FAIL' if name in bad else 'PASS'}")
    n_rand = sum(1 for b in bad if b.startswith("random"))
    print(f"{'200 random batches':42s} {'PASS' if n_rand == 0 else f'FAIL ({n_rand})'}")
    print("ALL PASS" if not bad else "FAIL")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
