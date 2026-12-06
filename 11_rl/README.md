# Lecture 11: Reinforcement learning for LLMs

The loop behind reasoning models such as DeepSeek-R1, on a small scale: Qwen3-0.6B answers GSM8K training
questions (8 answers per question, 32 questions per step), a rule checks the final number, GRPO turns the rewards
into advantages per question, PPO's clipped objective updates the weights, and the new weights are copied into the
vLLM generator. The class run took about 30 minutes on one H100 (`gpu_1`); its per-step log is `log_example.jsonl`.
Your job runs the same loop for 12 steps synchronously and 12 steps overlapped, about 10 minutes on one H100.

Models and data are the class copies of Lecture 10: `/gs/bs/tga-hpc-lecture/hpsc-models/Qwen3-0.6B` (Apache 2.0)
and `/gs/bs/tga-hpc-lecture/hpsc-data/gsm8k/` (MIT). `rl_grpo.py` needs the vLLM environment `~/hpsc-serve` of
Lecture 10.

## Run

```
cd 11_rl
qsub -g <group> job.sh                  # your job, at the start of class: one H100, about 10 min
python 30_timing.py sync.jsonl          # hands-on: any computer (log_example.jsonl if your job is still queued)
python 30_timing.py async.jsonl         # the measured step with generation overlapped
python check_grpo.py my_grpo.py         # homework: any computer, no GPU
qsub -g <group> class_run.sh            # the class run: one H100, about 30 min (teacher only)
```

| File | What it is |
| --- | --- |
| `rl_grpo.py` | GRPO on GSM8K: vLLM rollouts, rule reward, group advantages, PPO-clip update, weight copy; `--async` generates the next batch while the learner trains (one step stale); `--dtype bf16|fp16`; `--trunc-zero` scores answers cut off at `--max-new` tokens 0; one JSON line per step |
| `job.sh` | your job: 12 steps synchronous (`sync.jsonl`), then 12 with `--async` (`async.jsonl`), FP16, cut-off answers scored 0; 9 min on a TSUBAME4.0 H100 (2026-12-06) |
| `class_run.sh` | the class run (200 steps, FP16, cut-off answers scored 0) |
| `log_example.jsonl` | the class run of 2026-12-03 (job 9660326, "run A"): per step `t_gen`, `t_train`, `t_sync`, `t_reward`, `reward`, answer lengths, `truncated`, `zero_adv_groups`, `mean_abs_logp_diff`, `ratio_max`, `clip_frac`; every 25 steps `eval` (GSM8K accuracy, 500 test questions, greedy) |
| `runs/` | the other runs on the slides: `fp16_runB` (job 9660638), `fp16_cutoff_scored` (9664577, cut-off answers scored like finished ones), `fp16_sync_100steps` and `fp16_async_100steps` (9664339, the same GPU, synchronous then one-step asynchronous), `bf16_lr2e-6` (9659773), `bf16_strict` (9660324, exactly one "Answer:" required), `bf16_lr1e-6` (9660323), `bf16_cutoff_scored` (9659772, cut-off answers scored like finished ones) |
| `30_timing.py` | hands-on: a timing model of the loop from a log; fill in `overlapped()`, then compare with the measured step of `async.jsonl` |
| `70_grpo.py`, `check_grpo.py` | homework: the GRPO loss of one batch, and its checker |

## Homework

Copy `70_grpo.py` to `my_grpo.py` and fix `grpo_loss()`: the advantages must use the mean and standard deviation
of each group (all answers to one question), not of the whole batch, and the loss must be PPO's clipped objective,
the minimum of ratio × A and clip(ratio, 1 − ε, 1 + ε) × A, not the clipped ratio alone. `python check_grpo.py
my_grpo.py` compares your loss and advantages with a reference on hand-made cases and 200 random batches, including
stale ones with large ratios; the template fails, and so does a version with only one of the two fixes. Then write
`homework.md` with the checker output, what you changed, and why taking the minimum makes the objective a lower
bound (PPO, Schulman et al. 2017).
