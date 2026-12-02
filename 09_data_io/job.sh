#!/bin/sh
#$ -cwd
#$ -l cpu_16=1
#$ -l h_rt=0:10:00
# Usage: qsub -g <group> job.sh     16 CPU cores, no GPU; runs Exercise 1 and the storage comparison (about 5 min)
# Uses the Python environment of Lecture 3 (see ../03_python/README.md) with tiktoken and pyarrow (see README.md).
module load python/3.14.10 openmpi/5.0.10-gcc
. $HOME/hpsc-venv/bin/activate
PQ=/gs/bs/tga-hpc-lecture/hpsc-data/fineweb-edu-000_00000.parquet
HM=$HOME/hpsc-io-$JOB_ID; BS=/gs/bs/tga-hpc-lecture/$USER-$JOB_ID; LO=$T4TMPDIR
mkdir -p $HM $BS                 # /gs/fs left out: its group quota is small
make -s 00_write 01_read
echo "=== 00_write: 10^8 integers as text and binary, 10^9 as binary, on three storages"
for d in $HM $BS $LO; do
  echo "# $d"; ./00_write ascii $d/a.dat; ./00_write binary $d/b.dat; ./00_write binary $d/c.dat 1000000000
  ./01_read $d/c.dat                   # just written, so it comes from memory (page cache), not from storage
done
echo "=== 20_tokenize (Exercise 1)"; python 20_tokenize.py $PQ 20000 1 2 4 8 16
echo "=== 30_files"; python 30_files.py make $LO/files 20000; python 30_files.py read $LO/files
echo "=== 40_split"; python 40_split.py 4
rm -rf $HM $BS
