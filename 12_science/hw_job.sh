#!/bin/sh
# Lecture 12 homework: check your CUDA Graph solver and time it (one H100, about a minute)
#   cp 70_graph.py my_graph.py   (then edit my_graph.py)
#   qsub -g <group> hw_job.sh
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:10:00
#$ -N l12homework
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. $HOME/hpsc-venv/bin/activate
python check_graph.py my_graph.py
python my_graph.py
