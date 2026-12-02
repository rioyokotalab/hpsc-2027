# Checker for the Lecture 10 homework: python check_spec.py my_spec.py
# Runs on any computer (Python 3, standard library only).
import importlib.util, itertools, math, random, sys

V, K, N_SEQ = 6, 4, 2


def toy_model(seed, sharp):
    """A deterministic 'language model': next-token probabilities depend on the last two tokens."""
    cache = {}
    def f(ctx):
        key = ctx[-2:]
        if key not in cache:
            r = random.Random(hash((seed, key)) & 0xFFFFFFFF)
            w = [math.exp(sharp * r.gauss(0, 1)) for _ in range(V)]
            if r.random() < 0.3:                 # some tokens impossible for this context
                w[r.randrange(V)] = 0.0
            s = sum(w)
            cache[key] = [x / s for x in w]
        return cache[key]
    return f


def load(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.speculative_step


def run(step, tgt, drf, k, n_runs, seed):
    """Generate N_SEQ tokens n_runs times; return counts of sequences and mean tokens from the first step."""
    calls = [0]
    def target(ctxs):
        calls[0] += 1
        assert len(ctxs) <= k + 1, "target called with more than k+1 contexts"
        return [tgt(c) for c in ctxs]
    rng, counts, toks, steps = random.Random(seed), {}, 0, 0
    for _ in range(n_runs):
        ctx, first = (0,), True
        while len(ctx) - 1 < N_SEQ:
            before = calls[0]
            new = step(target, drf, ctx, k, rng)
            assert calls[0] - before == 1, "each step must call target() exactly once"
            assert 1 <= len(new) <= k + 1, f"a step returned {len(new)} tokens"
            ctx += tuple(new)
            if first:
                toks += len(new); steps += 1; first = False
        s = ctx[1:N_SEQ + 1]
        counts[s] = counts.get(s, 0) + 1
    return counts, toks / steps


def exact(tgt):
    out = {}
    for s in itertools.product(range(V), repeat=N_SEQ):
        p, ctx = 1.0, (0,)
        for x in s:
            p *= tgt(ctx)[x]; ctx += (x,)
        if p > 0:
            out[s] = p
    return out


def main():
    step = load(sys.argv[1])
    ok = True
    for name, sharp_t, sharp_d, seed in (("close draft", 1.0, 1.0, 1), ("poor draft", 1.5, 0.3, 2)):
        tgt = toy_model(seed, sharp_t)
        drf = (lambda f: (lambda c: [0.85 * a + 0.15 * b for a, b in zip(tgt(c), f(c))]))(toy_model(seed + 100, sharp_d)) \
            if name == "close draft" else toy_model(seed + 100, sharp_d)
        n = 200000
        counts, tps = run(step, tgt, drf, K, n, seed)
        ex = exact(tgt)
        tv = 0.5 * sum(abs(counts.get(s, 0) / n - ex.get(s, 0.0)) for s in set(ex) | set(counts))
        bad = [s for s in counts if s not in ex]
        # exact expected tokens from one step, and the sampling noise of n runs
        ref = reference_tokens_per_step(tgt, drf, K, seed)
        noise = 0.5 * math.sqrt(2 / (math.pi * n)) * sum(math.sqrt(p * (1 - p)) for p in ex.values())
        lim = 3 * noise
        good_tv = tv < lim and not bad
        good_tps = abs(tps - ref) < 0.03 * ref
        ok &= good_tv and good_tps
        print(f"{name:11s}: distance to the target distribution {tv:.4f} ({'PASS' if good_tv else 'FAIL'}, limit {lim:.4f})"
              + (f", {len(bad)} impossible sequences generated" if bad else ""))
        print(f"{'':11s}  tokens from the first step {tps:.3f}, expected {ref:.3f} ({'PASS' if good_tps else 'FAIL'})")
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def reference_tokens_per_step(tgt, drf, k, seed):
    """Exact expected number of tokens from the first step (Leviathan et al. 2023, sec. 3.1):
    1 + sum over j of P(the first j draft tokens are all accepted)."""
    e, ctx = 0.0, (0,)
    for xs in itertools.product(range(V), repeat=k):
        pq, c, acc, n = 1.0, ctx, 1.0, 1.0
        for x in xs:
            q, p = drf(c)[x], tgt(c)[x]
            pq *= q
            if pq == 0:
                break
            acc *= min(1.0, p / q)
            n += acc
            c += (x,)
        else:
            e += pq * n
    return e


if __name__ == "__main__":
    main()
