#!/bin/sh
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=0:40:00
# Usage: qsub -g <group> job_class.sh     one full node, 4 H100s (about 30 min)
# Lecture 9 runs this job once for the whole class; its output is job_output_example.txt.
module load python/3.14.10 openmpi/5.0.10-gcc
. $HOME/hpsc-venv/bin/activate
PQ=/gs/bs/tga-hpc-lecture/hpsc-data/fineweb-edu-000_00000.parquet
BS=/gs/bs/tga-hpc-lecture/class-$JOB_ID; FS=/gs/fs/tga-hpc-lecture/class-$JOB_ID; LO=$T4TMPDIR
mkdir -p $BS $FS $BS/s8 && lfs setstripe -c 8 $BS/s8          # s8: new files striped over 8 OSTs
make -s
echo "=== 10_mpi_io: one 2 GB file written by P ranks, and one file per rank"
for d in $BS $BS/s8 $FS $LO; do
  echo "# $d"
  for P in 1 4 16 64; do for m in indep coll; do mpirun -np $P --bind-to core ./10_mpi_io $m $d/shared.dat 500000000; rm -f $d/shared.dat; done; done
  for P in 4 16 64; do mkdir -p $d/fpr; mpirun -np $P --bind-to core ./11_file_per_rank $d/fpr 500000000; rm -rf $d/fpr; done
done
echo "=== 20_tokenize: 100,000 documents into shards of 4 M tokens"
python 20_tokenize.py $PQ 100000 --shards $BS/shards 4000000; du -sh --apparent-size $BS/shards   # uint16: 2 B per token
echo "=== 30_files: 20,000 small files on Lustre and on the node SSD"
python 30_files.py make $BS/files 20000; python 30_files.py make $LO/files 20000; python 30_files.py read $LO/files
TR="torchrun --standalone --nproc_per_node=4"
echo "=== 50_feed (Exercise 2)"
$TR 50_feed.py synthetic
for W in 0 1 4; do $TR 50_feed.py shards $BS/shards $W; done
nvidia-smi dmon -s u -d 1 > dmon.$JOB_ID.txt &
for W in 0 1 4 8; do $TR 50_feed.py text $PQ $W; done
kill %1
echo "=== 60_checkpoint (Exercises 3 and 4)"
$TR 60_checkpoint.py $LO $BS $BS/s8
rm -rf $BS $FS
