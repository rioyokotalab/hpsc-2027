# Greedy generation with our GPT (Lectures 6-9), without and with a KV cache
# python 00_decode.py [--size 1.5b|124m] [--prompt 512] [--new 128] [--batch 1]
import argparse, time, torch, torch.nn.functional as F
from gpt import GPT

SIZES = {"124m": dict(d=768, L=12, h=12), "1.5b": dict(d=1600, L=48, h=25)}


def step(m, idx, pos, cache, last=True):
    """Run new tokens idx (B, t) at positions pos..pos+t-1; append their K, V to cache; return the logits
    of the last position (or of every position if last=False)."""
    x = m.wte(idx) + m.wpe(torch.arange(pos, pos + idx.shape[1], device=idx.device))
    for i, b in enumerate(m.blocks):
        B, T, C = x.shape
        q, k, v = b.qkv(b.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, b.h, C // b.h).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
        # new queries see every earlier position: causal only within the new tokens
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        x = x + b.proj(y.transpose(1, 2).reshape(B, T, C))
        x = x + b.out(F.gelu(b.fc(b.ln2(x)), approximate="tanh"))
    return m.head(m.ln(x[:, -1] if last else x))


@torch.no_grad()
def generate(m, prompt, new, use_cache):
    seq, cache = prompt, ([None] * m.L if use_cache else None)
    logits = step(m, seq, 0, cache)                        # prefill: the whole prompt at once
    hist = [logits]
    for _ in range(new - 1):
        nxt = logits.argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
        if use_cache:
            logits = step(m, nxt, seq.shape[1] - 1, cache)  # decode: one new token, old K, V reused
        else:
            logits = step(m, seq, 0, None)                  # recompute the whole sequence every token
        hist.append(logits)
    return torch.cat([seq, logits.argmax(-1, keepdim=True)], 1), cache, torch.stack(hist, 1)


def timed(f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize()
    return time.perf_counter() - t, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1.5b", choices=SIZES)
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(0)
    with torch.device("cuda"):                             # build on the GPU: CPU init of 1.5B weights is slow
        m = GPT(T=1024, **SIZES[a.size]).to(torch.bfloat16).eval()
    wbytes = sum(p.numel() * p.element_size() for p in m.parameters())
    prompt = torch.randint(0, 50257, (a.batch, a.prompt), device="cuda")
    generate(m, prompt[:, :16], 4, True)                     # warm-up
    t0, (s0, _, _) = timed(lambda: generate(m, prompt, a.new, False))
    t1, (s1, cache, lc) = timed(lambda: generate(m, prompt, a.new, True))
    with torch.no_grad():                                  # same tokens, recomputed in one pass without a cache
        lf = step(m, s1[:, :-1], 0, None, last=False)[:, a.prompt - 1:]
    tp, _ = timed(lambda: generate(m, prompt, 1, True))
    kv = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache)
    n = a.prompt + a.new
    print(f"GPT {a.size}: {wbytes / 1e9:.2f} GB of BF16 weights, batch {a.batch}, prompt {a.prompt}, {a.new} new tokens")
    diff = (lc.float() - lf.float()).abs().max().item()
    agree = (lc.argmax(-1) == lf.argmax(-1)).float().mean().item()
    print(f"cached vs recomputed logits for the same tokens: largest difference {diff:.3f} "
          f"(logits up to {lf.float().abs().max().item():.1f}); same next token at {agree * 100:.1f} % of positions")
    print(f"without KV cache: {t0:6.2f} s, {t0 / a.new * 1e3:6.1f} ms per token")
    print(f"with KV cache:    {t1:6.2f} s, {(t1 - tp) / (a.new - 1) * 1e3:6.1f} ms per token after a {tp * 1e3:.0f} ms prefill")
    print(f"KV cache: {kv / 1e6:.1f} MB for {a.batch} x {n} tokens = {kv / (a.batch * n) / 1e3:.0f} kB per token "
          f"(2 x {m.L} layers x {m.d} x 2 B = {2 * m.L * m.d * 2 / 1e3:.0f} kB)")
    print(f"weights / measured time per token = {wbytes / ((t1 - tp) / (a.new - 1)) / 1e9:.0f} GB/s "
          f"(HBM peak 2,396 GB/s)")
