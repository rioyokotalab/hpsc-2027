# Static vs continuous batching with the same engine and the same 64 slots
# python 40_continuous.py MODEL [--n 512] [--slots 64]
import argparse, random, time
from vllm import LLM, SamplingParams

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    rng = random.Random(0)
    outlen = [rng.choice([16, 32, 64, 128, 256, 512, 1024]) for _ in range(a.n)]  # replies differ in length
    prompts = [{"prompt_token_ids": [(13 * i + 7 * j) % 30000 + 1000 for j in range(128)]} for i in range(a.n)]
    sps = [SamplingParams(max_tokens=o, temperature=0, ignore_eos=True) for o in outlen]
    llm = LLM(model=a.model, max_num_seqs=a.slots, max_model_len=2048, gpu_memory_utilization=0.9,
              enforce_eager=a.eager, seed=0)
    llm.generate(prompts[:1], SamplingParams(max_tokens=4), use_tqdm=False)  # warm-up
    tokens = sum(outlen)
    # static: groups of `slots` requests; a group ends when its longest reply ends
    t = time.perf_counter()
    for g in range(0, a.n, a.slots):
        llm.generate(prompts[g:g + a.slots], sps[g:g + a.slots], use_tqdm=False)
    ts = time.perf_counter() - t
    # continuous: all requests queued; a finished request's slot is refilled at the next step
    t = time.perf_counter()
    llm.generate(prompts, sps, use_tqdm=False)
    tc = time.perf_counter() - t
    busy = sum(sum(outlen[g:g + a.slots]) / (a.slots * max(outlen[g:g + a.slots])) for g in range(0, a.n, a.slots)) / (a.n // a.slots)
    print(f"{a.n} requests, replies of 16-1024 tokens ({tokens:,} tokens), {a.slots} slots")
    print(f"static batching:     {ts:6.2f} s, {tokens / ts:7.0f} tokens/s (slots busy {busy * 100:.0f} % of steps)")
    print(f"continuous batching: {tc:6.2f} s, {tokens / tc:7.0f} tokens/s, {ts / tc:.2f}x")

if __name__ == "__main__":
    main()
