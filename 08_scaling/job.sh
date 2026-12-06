#!/bin/sh
#$ -cwd
#$ -l node_f=2
#$ -l h_rt=0:10:00
#$ -N l08job
# Usage: qsub -g <group> job.sh     your hands-on job: two full nodes, 8 H100s, Exercises 1 and 2
#   (about 3 min on TSUBAME4.0, 2026-12-06)
# One message inside and between nodes (00_pingpong.py), then all-reduce on 8 GPUs and on subsets (10_allreduce.py).
# Exercise 3 (DDP scaling) and the NCCL variants use the class run, class_run.sh, whose output is job_output_example.txt.
# Uses the Python environment of Lecture 3 (see ../03_python/README.md).
module load python/3.14.10 openmpi/5.0.10-gcc
. $HOME/hpsc-venv/bin/activate
export MASTER_ADDR=$(head -1 $PE_HOSTFILE | cut -d' ' -f1) MASTER_PORT=29500
awk '{print $1" slots=4"}' $PE_HOSTFILE > hosts.$JOB_ID
M="mpirun --hostfile hosts.$JOB_ID -x MASTER_ADDR -x MASTER_PORT -x PATH -x LD_LIBRARY_PATH -x VIRTUAL_ENV"
echo "=== nodes"; cut -d' ' -f1 $PE_HOSTFILE; nvidia-smi topo -m | head -9
echo "=== 00_pingpong";  $M -npernode 4 -n 8 python 00_pingpong.py
echo "=== 10_allreduce"; $M -npernode 4 -n 8 python 10_allreduce.py
rm -f hosts.$JOB_ID
