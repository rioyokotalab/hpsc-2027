#!/bin/sh
# Lecture 13 homework: check that my_resume.py resumes exactly (one H100, about 2-3 min)
#   cp 70_resume.py my_resume.py   (then edit my_resume.py)
#   qsub -g <group> hw_job.sh
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:05:00
#$ -N l13homework
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. $HOME/hpsc-venv/bin/activate
python check_resume.py my_resume.py
