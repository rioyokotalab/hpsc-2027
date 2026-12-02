# Does FP8 change the answers? GSM8K accuracy of Qwen3-8B with BF16, FP8 weights and an FP8 KV cache
# python 50_quality.py MODEL [--n 500] [--quant fp8] [--kv-dtype fp8]
import argparse, json, re
from vllm import LLM, SamplingParams

DATA = "/gs/bs/tga-hpc-lecture/hpsc-data/gsm8k/test.jsonl"
ASK = "\nReason step by step, then give the final number after 'Answer:'."


def correct(text, gold):
    """The first number after the last 'Answer' (as in '**Answer:** 18' or 'Final Answer: \\boxed{18}')."""
    k = text.rfind("Answer")
    if k < 0:
        return False
    m = re.search(r"-?\d+(?:\.\d+)?", text[k + 6:].replace(",", ""))
    return bool(m) and abs(float(m.group(0)) - float(gold)) < 1e-6


ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--n", type=int, default=500)
ap.add_argument("--quant", default=None); ap.add_argument("--kv-dtype", default="auto")
a = ap.parse_args()
rows = [json.loads(l) for l in open(DATA)][:a.n]
gold = [r["answer"].split("####")[-1].strip().replace(",", "") for r in rows]
llm = LLM(a.model, quantization=a.quant, kv_cache_dtype=a.kv_dtype, max_model_len=2048, seed=0)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{"role": "user", "content": r["question"] + ASK}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False) for r in rows]
outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=512), use_tqdm=False)
ok = [correct(o.outputs[0].text, g) for o, g in zip(outs, gold)]
tag = (f"quant={a.quant} " if a.quant else "") + (f"kv={a.kv_dtype}" if a.kv_dtype != "auto" else "") or "BF16"
print(f"quality {tag}: GSM8K {sum(ok)}/{len(ok)} = {sum(ok) / len(ok) * 100:.1f} % correct (greedy, first {a.n} test questions)")
json.dump([o.outputs[0].text for o in outs], open(f"answers_{tag.replace(' ', '_').replace('=', '-')}.json", "w"))
