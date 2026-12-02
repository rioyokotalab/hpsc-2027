# Lecture 10: Inference and serving

How a trained model generates text, and how one GPU serves many users: prefill and decode, the KV cache of our
own GPT, KV bytes per token, decode speed against the memory-bandwidth bound, batching, paged KV memory,
continuous batching, latency under load, FP8, speculative decoding and the cost per million tokens.
The model is Qwen3-8B (Apache 2.0) with Qwen3-0.6B as draft model, served with vLLM.
Your own job uses one H100 (`gpu_1`) for about five minutes; the class measurements run once for the whole
class, and their output is `probe_output_example.txt`.

The models are stored once for the class at `/gs/bs/tga-hpc-lecture/hpsc-models/` (Qwen3-8B, Qwen3-0.6B) and
GSM8K (MIT license) at `/gs/bs/tga-hpc-lecture/hpsc-data/gsm8k/`.
vLLM needs its own environment (8.8 GB; two minutes to install with uv):

```
module load python/3.14.10
python -m venv ~/hpsc-serve        # or: uv venv --python $(which python) ~/hpsc-serve
. ~/hpsc-serve/bin/activate
pip install vllm==0.34.0           # brings torch 2.14 and transformers
```

## Run

```
cd 10_serving
qsub -g <group> job.sh                 # your job: one H100, about 5 min (288 s in the rehearsal)
qsub -g <group> probe.sh               # the class measurements: one H100, about 1.5 h (teacher only)
python check_spec.py my_spec.py        # Homework: no GPU, runs anywhere
```

| File | What it shows |
| --- | --- |
| `00_decode.py`, `gpt.py` | greedy generation with our GPT of Lectures 6–9, recomputing the text at every step vs a KV cache; the logits of both for the same tokens; KV bytes per token |
| `10_kv_size.py` | KV bytes per token of a Hugging Face model from its `config.json`, and how many tokens fit on a 94 GB H100 |
| `20_batch.py` | vLLM decode speed at batch 1–256, prefill speed, FP8 weights (`--quant fp8`), FP8 KV cache (`--kv-dtype fp8`), speculative decoding (`--spec`), eager mode (`--eager`); prefix caching is off so that every prompt is computed |
| `40_continuous.py` | 512 requests with replies of 16–1,024 tokens: static batches of 64 vs continuous batching |
| `50_quality.py` | GSM8K accuracy of BF16, FP8 weights and FP8 KV cache (500 questions, greedy) |
| `job.sh`, `probe.sh` | your job and the class measurements (`probe.sh` also runs `vllm serve` and `vllm bench serve`) |
| `70_spec.py`, `check_spec.py` | Homework: one step of speculative sampling and its checker |
| `job_output_example.txt` | output of `job.sh`, job 9660941 on 2026-12-03 (288 s). vLLM runs in eager mode here (no CUDA graphs), so its step takes about 16 ms; the class measurements with CUDA graphs take 8.4 ms |
| `probe_output_example.txt` | the class measurements of 2026-12-03, collected from the jobs that ran the parts of `probe.sh`. The first `50_quality.py` run used an answer pattern that missed `**Answer:** 18`; its saved answers were rescored with the current pattern |

## Homework

Copy `70_spec.py` to `my_spec.py` and fix `speculative_step()`: after a rejection it must sample from the
normalized `max(0, p − q)`, and when all k draft tokens are accepted it must add one token from the target's last
distribution. `python check_spec.py my_spec.py` passes when, over 200,000 runs on two small toy models, the
generated sequences follow the target's distribution within sampling noise and one step gives the expected number
of tokens. The template fails both checks, and so does a version with only one of the two fixes. Then write
`homework.md` with the checker output, what you changed, and why accepting with min(1, p/q) and resampling from
max(0, p − q) gives exactly the target's distribution.
