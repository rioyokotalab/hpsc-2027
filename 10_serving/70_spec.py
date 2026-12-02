# Homework template: one step of speculative sampling (Leviathan et al. 2023; Chen et al. 2023)
# Copy to my_spec.py and fix speculative_step(). Check with: python check_spec.py my_spec.py
#
#   target(ctxs) -> list of probability vectors, one per context: ONE call = one forward pass of the big model
#   draft(ctx)   -> probability vector for the next token after ctx: cheap, called k times per step
#   ctx          -> tuple of token ids generated so far
#   rng          -> random.Random; use only rng.random() and sample(prob, rng) below
#
# Return the list of new tokens (1 to k+1 of them). Over many calls, the tokens must follow exactly the
# distribution of sampling from target() one token at a time.
import random


def sample(prob, rng):
    u, c = rng.random(), 0.0
    for i, p in enumerate(prob):
        c += p
        if u < c:
            return i
    return max(i for i, p in enumerate(prob) if p > 0)


def speculative_step(target, draft, ctx, k, rng):
    # 1. the draft proposes k tokens, one after another
    xs, qs, c = [], [], ctx
    for _ in range(k):
        q = draft(c)
        x = sample(q, rng)
        xs.append(x); qs.append(q); c = c + (x,)
    # 2. the target scores all k+1 prefixes in one forward pass
    ps = target([ctx + tuple(xs[:i]) for i in range(k + 1)])
    # 3. accept or reject each proposal
    out = []
    for i, x in enumerate(xs):
        p, q = ps[i], qs[i]
        if rng.random() < min(1.0, p[x] / q[x]):
            out.append(x)
        else:
            out.append(sample(p, rng))   # BUG: this is not the right distribution after a rejection
            return out
    return out                           # BUG?: all k accepted, but the target's last prediction is unused
