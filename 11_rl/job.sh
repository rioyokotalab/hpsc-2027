#!/bin/sh
# Your hands-on job: one H100, the GRPO loop for 12 steps synchronous, then 12 steps with generation
# overlapped with training (--async), about 10 min
# (9 min on a TSUBAME4.0 H100, 2026-12-06).   qsub -g <group> job.sh
# Then: python 30_timing.py sync.jsonl  (the hands-on), and compare the measured step with async.jsonl
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:20:00
#$ -N l11job
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. ~/hpsc-serve/bin/activate                     # the vLLM environment of Lecture 10
hostname; nvidia-smi -L
A="--steps 12 --eval-every 1000 --eval-n 100 --learner-gpu 0 --vllm-mem 0.3 --trunc-zero --dtype fp16"
python rl_grpo.py $A --out sync.jsonl 2>&1 | grep '^{'
python rl_grpo.py $A --async --out async.jsonl 2>&1 | grep '^{'
