# Decode and prefill speed of one model on one GPU with vLLM's offline engine
# python 20_batch.py MODEL [--batches 1,8,64] [--prompt 128] [--out 256] [--prefill 512,2048,8192]
import argparse, time
from vllm import LLM, SamplingParams

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batches", default="1,8,64")
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--out", type=int, default=256)
    ap.add_argument("--prefill", default="")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--quant", default=None)          # e.g. fp8: weights in FP8
    ap.add_argument("--kv-dtype", default="auto")     # e.g. fp8: KV cache in FP8
    ap.add_argument("--spec", default=None)           # draft model for speculative decoding
    ap.add_argument("--k", type=int, default=4)       # draft tokens per step
    ap.add_argument("--eager", action="store_true")   # no CUDA graphs / torch.compile: faster start
    ap.add_argument("--text", action="store_true")    # English prompts instead of synthetic token ids
    ap.add_argument("--max-len", type=int, default=10240)
    a = ap.parse_args()

    kw = dict(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len,
              gpu_memory_utilization=0.9, enforce_eager=a.eager, kv_cache_dtype=a.kv_dtype, seed=0,
              enable_prefix_caching=False)  # every run computes its prompt; a cache hit would hide the prefill
    if a.quant:
        kw["quantization"] = a.quant
    if a.spec:
        kw["speculative_config"] = {"model": a.spec, "num_speculative_tokens": a.k}
        kw["disable_log_stats"] = False  # keep counters of drafted and accepted tokens
    t = time.perf_counter()
    llm = LLM(**kw)
    print(f"engine start {time.perf_counter() - t:.1f} s", flush=True)
    tag = f"tp={a.tp}" + (f" quant={a.quant}" if a.quant else "") + (f" kv={a.kv_dtype}" if a.kv_dtype != "auto" else "") \
        + (f" spec k={a.k}" if a.spec else "") + (" text" if a.text else "")

    def run(B, P, O, text=False):
        if text:  # a real prompt, so that a draft model has something to predict
            prompts = [f"Write a detailed essay about the history of computing, part {i}." for i in range(B)]
            sp = SamplingParams(max_tokens=O, temperature=0, ignore_eos=True)
        else:
            prompts = [{"prompt_token_ids": [(13 * i + 7 * j) % 30000 + 1000 for j in range(P)]} for i in range(B)]
            sp = SamplingParams(max_tokens=O, temperature=0, ignore_eos=True)
        llm.generate(prompts[:1], SamplingParams(max_tokens=4, ignore_eos=True), use_tqdm=False)  # warm-up
        t = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        return time.perf_counter() - t, sum(len(o.outputs[0].token_ids) for o in outs)

    for B in [int(x) for x in a.batches.split(",") if x]:
        dt, n = run(B, a.prompt, a.out, text=a.text or bool(a.spec))
        dt1, _ = run(B, a.prompt, 1, text=a.text or bool(a.spec))  # prefill + first token only
        per = (dt - dt1) / (a.out - 1) * 1e3
        print(f"decode {tag} batch {B:4d}: {n / dt:8.0f} tokens/s, {per:6.2f} ms per step "
              f"({dt:.2f} s for {a.out} tokens each; prefill+first {dt1 * 1e3:.0f} ms)", flush=True)
    if a.spec:
        m = {x.name: x for x in llm.get_metrics()}
        get = lambda n: getattr(m.get(n), "value", None)
        dr, ac = get("vllm:spec_decode_num_draft_tokens"), get("vllm:spec_decode_num_accepted_tokens")
        nd = get("vllm:spec_decode_num_drafts")
        if dr and nd:
            print(f"spec: {nd:.0f} draft steps, {dr:.0f} tokens drafted, {ac:.0f} accepted ({ac / dr * 100:.1f} %), "
                  f"{1 + ac / nd:.2f} tokens per target step", flush=True)
    for P in [int(x) for x in a.prefill.split(",") if x]:
        dt, _ = run(1, P, 1)
        print(f"prefill {tag} {P:6d} tokens: {dt * 1e3:7.1f} ms, {P / dt:9.0f} tokens/s", flush=True)

if __name__ == "__main__":
    main()
