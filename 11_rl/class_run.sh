#!/bin/sh
# The class run of Lecture 11 (teacher only): one H100, about 30 min per 200 steps
#   qsub -g <group> class_run.sh
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=1:15:00
#$ -N l11rl
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. ~/hpsc-serve/bin/activate                     # the vLLM environment of Lecture 10
hostname; nvidia-smi -L
python rl_grpo.py --steps 200 --eval-every 25 --learner-gpu 0 --vllm-mem 0.3 --trunc-zero --dtype fp16 --out log.jsonl 2>&1 | grep '^{'
