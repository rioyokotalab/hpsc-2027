#!/bin/sh
# Lecture 12 hands-on: the FNO and the Fourier solver on the same 200 test flows, one H100, about 1 min (53 s on TSUBAME4.0)
#   qsub -g <group> job.sh
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:10:00
#$ -N l12science
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. $HOME/hpsc-venv/bin/activate
nvidia-smi -L
python gen.py --n 200 --batch 200 --s 64 --T 50 --seed 21 --out test.pt         # 200 test flows, float64, t = 0..50
python eval.py --data test.pt --model fno_ns.pt                    # FNO and 11 solver settings: error and time
