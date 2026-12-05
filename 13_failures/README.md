# Lecture 13: Failure Diagnosis and Reproducibility

A job failed, or gave a different answer: how do we find out why, and how do we show that a rerun is the same
computation? We cause the common failures on purpose (silent CUDA errors, out-of-bounds reads, out of memory, NaN,
hangs, a slow rank, same seed but different bits, a resume that is not exact) and find each cause with one
measurement. The C++/CUDA examples are from the HPSC 2026 debugging lecture (`hpsc-2026/10_debugger`).

The Python programs use the environment of Lecture 3 (`~/hpsc-venv`, see `../03_python/README.md`).

## Run

```
cd 13_failures
qsub -g <group> job.sh              # hands-on: one GPU, about 5 min; writes l13_1.txt ... l13_5.txt
cp 70_resume.py my_resume.py        # homework (edit my_resume.py)
qsub -g <group> hw_job.sh           # runs python check_resume.py my_resume.py
```

| File | What it is |
| --- | --- |
| `00_bounds.cpp`, `01_factorial.cpp` | out-of-bounds write and uninitialized variable (HPSC 2026); see what -Wall, -O and -fsanitize=address report |
| `08_check.cu` | a kernel launch with 2048 threads per block, with (`check`) and without (`nocheck`) an error check |
| `09_scan.cu` | a prefix sum that prints the right answer while reading out of bounds; run `compute-sanitizer ./scan_g` |
| `Makefile` | builds all of the above (`make`, GPU `ARCH=sm_90` by default) |
| `lm.py` | the data (sequences from a random Markov chain) and a 2-layer transformer |
| `train.py` | training with planted failures: `--bug leak`, `--bug bigbatch`, `--bug emptydoc`, `--deterministic`, `--stop`/`--resume --keep ...` |
| `compare.py` | first step at which two runs' weights and losses differ |
| `grads.py` | which parameter's gradient differs between two identical backward passes |
| `ddp_fail.py` | instructor demo on two GPUs: a stuck rank, a collective only one rank calls, a slow rank (GPU or CPU) |
| `job.sh` | hands-on: sections 1–5 into l13_1.txt ... l13_5.txt |
| `job_output_example/` | the class run's output of the same job, one file per section (lab RTX A6000) |
| `70_resume.py`, `check_resume.py`, `hw_job.sh` | homework: a training run that resumes exactly, its checker, and the job that runs it |

## Homework

`70_resume.py` trains the lecture's model with a DataLoader (2 worker processes, a new shuffled order every epoch,
a random crop of each document) and saves a checkpoint every 25 steps; when its directory holds a checkpoint it
continues from there. It saves only the weights. Copy it to `my_resume.py` and make a resumed run the same
computation as an uninterrupted one. `python check_resume.py my_resume.py` kills it (SIGKILL) after steps 37, 130
and 291, restarts it each time, and compares every step's loss, batch and the final weights bit for bit with an
uninterrupted run; it also kills it eight times while it is saving, and the restart must still work. Keep what the
run computes (shuffling, random crops, dropout, model, optimizer, schedule, batch size, steps). In `homework.md`,
list what your checkpoint holds and why each item is needed, its size and save time, and what you expect to differ
on another GPU. Commit `my_resume.py` and `homework.md`, then push to your fork.
