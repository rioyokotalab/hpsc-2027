#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:10:00
#$ -N final
#$ -j y
# Final report: build and time the kernels against cuBLAS on one H100. Submit: qsub -g tga-hpc-lecture job.sh
module load cuda/13.1.1
make
./07_shared
./13_tensorcore
