#!/bin/sh
# Lecture 14 hands-on: three 60-second trainings of the autoresearch model with your own seed, one H100, a few minutes.
# Submit it at the start of the lecture:   qsub -g <group> job.sh <your seed, e.g. the last 4 digits of your student ID>
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:15:00
#$ -N l14loops
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. $HOME/hpsc-venv/bin/activate
SEED=${1:-1}
export TIME_BUDGET=60                                  # training seconds per run (autoresearch uses 300)
# data and tokenizer: the course copy (read-only, staged once by the instructor); otherwise prepared in your home once
export AR_CACHE=/gs/bs/tga-hpc-lecture/hpsc-data/autoresearch
export TORCHINDUCTOR_CACHE_DIR=$T4TMPDIR/inductor      # compile cache on the node's local scratch
T0=$(date +%s)
if [ ! -e $AR_CACHE/tokenizer/token_bytes.pt ]; then
  export AR_CACHE=$HOME/.cache/autoresearch
  [ -e $AR_CACHE/tokenizer/token_bytes.pt ] || python prepare.py --num-shards 2 > prepare.log 2>&1
fi
echo "data: $AR_CACHE ($(( $(date +%s) - T0 )) s)" > l14.txt
for cfg in "A 19 0.5" "B 18 0.5" "C 18 0.75"; do       # name, log2(tokens per step), warmdown fraction
  set -- $cfg
  t=$(date +%s)
  SEED=$SEED BATCH_EXP=$2 WARMDOWN=$3 python train.py > run_$1.log 2>&1
  echo "$1 seed $SEED  batch 2^$2  warmdown $3  $(grep -h '^val_bpb\|^num_steps' run_$1.log | tr -s ' ' | tr '\n' ' ') wall $(( $(date +%s) - t )) s"
done >> l14.txt
echo "job: $(( $(date +%s) - T0 )) s" >> l14.txt
