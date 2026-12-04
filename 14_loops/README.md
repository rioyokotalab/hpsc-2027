# Lecture 14: Autonomous Experiment Loops and Resources

An agent edits a training script, trains it for a fixed time, keeps the change if the score improves, and repeats. What
does such a loop cost, where does its GPU time go, and which of its improvements are real? The model and training
script are from Karpathy's autoresearch (<https://github.com/karpathy/autoresearch>, MIT, commit 228791f), adapted to
run with the PyTorch of Lecture 3: PyTorch's scaled_dot_product_attention instead of the FlashAttention-3 kernel
package, full context in every layer, and `SEED`, `BATCH_EXP`, `WARMDOWN`, `TIME_BUDGET` from the environment.

The programs use the environment of Lecture 3 (`~/hpsc-venv`, see `../03_python/README.md`) plus four small packages,
installed once on the login node:

```
. ~/hpsc-venv/bin/activate
pip install rustbpe tiktoken pyarrow requests
```

## Run

```
cd 14_loops
qsub -g <group> job.sh 1234        # hands-on: your seed (e.g. the last 4 digits of your student ID); writes l14.txt
cp 70_keep.py my_keep.py           # homework (edit my_keep.py)
python check_keep.py my_keep.py    # any computer, standard library only, a few seconds
```

| File | What it is |
| --- | --- |
| `train.py`, `prepare.py` | the autoresearch model and training (adapted, see above); `prepare.py` downloads data and trains the tokenizer |
| `job.sh` | hands-on: three 60 s trainings with your seed: A original, B half the batch, C half the batch and a longer LR decay |
| `job_output_example.txt` | the same job on a lab A100 80GB PCIe, seed 1 (use it if your job waits) |
| `70_keep.py`, `check_keep.py`, `loop_trials.json` | homework: the keep rule of the loop, its checker, and the measured noise and trials of our loop |

The job reads the data and tokenizer from the course copy in `/gs/bs/tga-hpc-lecture/hpsc-data/autoresearch`; if that
is missing it prepares two shards in `~/.cache/autoresearch` once. Instructor, once before the lecture:
`AR_CACHE=/gs/bs/tga-hpc-lecture/hpsc-data/autoresearch python prepare.py --num-shards 2` in a cpu_8 job, then make the
directory group-readable.

## Homework

`70_keep.py` is the loop's keep rule: keep a candidate if its one run beats the current best. Copy it to `my_keep.py`
and write a rule that keeps a change only when it is really better, at a small extra cost: it may ask for up to three
re-runs of a commit with other seeds, each costing one more trial. `check_keep.py` simulates candidates whose true
effect is known, with the run-to-run noise we measured, and passes a rule that keeps at most 5 % of changes that are
not better, keeps at least 90 % of changes that improve val_bpb by 0.008, and uses at most two re-runs per candidate on
average over candidates whose true change of val_bpb is +0.005, 0, −0.002, −0.004, −0.008 or −0.015 (equal shares). It also replays our agent loop (illustration only). In `homework.md`, give your
rule, the checker output, which of our loop's keeps your rule rejects and why, and the GPU time your re-runs would
cost. Commit `my_keep.py` and `homework.md`, then push to your fork.
