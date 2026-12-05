#!/bin/sh
# Lecture 13 hands-on: planted failures, one H100, about 5 min. Submit it at the start of the lecture.
# Each section is written to its own file l13_1.txt ... l13_5.txt; open a file only when the lecture asks for it.
#   qsub -g <group> job.sh
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:10:00
#$ -N l13failures
. /etc/profile.d/modules.sh
module load python/3.14.10 cuda/13.1.1 2>/dev/null
. $HOME/hpsc-venv/bin/activate
# ---- hands-on (the same lines run in the class run)
T0=$(date +%s)
run() { echo "\$ $*"; out=$("$@" 2>&1); code=$?; echo "$out" | head -8; echo "exit code $code"; }
{ echo "## 1. loud and silent failures (C++ and CUDA)"
  make ARCH=${ARCH:-sm_90} 2>&1
  for p in ./factorial ./factorial ./factorial_O ./bounds ./bounds_asan ./nocheck ./check ./scan; do run $p; done
  run compute-sanitizer ./nocheck
  run compute-sanitizer ./scan_g
  echo "t = $(( $(date +%s) - T0 )) s"; } > l13_1.txt
{ echo "## 2. out of memory (4 GB allowed)"
  python train.py --bug leak --mem_cap 4 --every 400 --steps 3000
  python train.py --bug bigbatch --mem_cap 4
  echo "t = $(( $(date +%s) - T0 )) s"; } > l13_2.txt 2>&1
{ echo "## 3. nan"
  python train.py --bug emptydoc --trace --every 100
  python train.py --bug emptydoc --order_seed 1 --trace --every 100
  python train.py --bug emptydoc --docs 1059
  echo "t = $(( $(date +%s) - T0 )) s"; } > l13_3.txt 2>&1
{ echo "## 4. same seed, twice: default, then deterministic"
  python train.py --every 1 > run_a.jsonl; python train.py --every 1 > run_b.jsonl; python compare.py run_a.jsonl run_b.jsonl
  python train.py --every 1 --deterministic > det_a.jsonl; python train.py --every 1 --deterministic > det_b.jsonl
  python compare.py det_a.jsonl det_b.jsonl
  tail -1 run_a.jsonl; tail -1 det_a.jsonl
  echo "t = $(( $(date +%s) - T0 )) s"; } > l13_4.txt 2>&1
{ echo "## 5. stop at step 150, resume with everything / with the weights only"
  python train.py --deterministic --stop 150 --every 150
  python train.py --deterministic --resume ckpt.pt --every 1 > res_all.jsonl; python compare.py det_a.jsonl res_all.jsonl
  python train.py --deterministic --resume ckpt.pt --keep model --every 1 > res_model.jsonl; python compare.py det_a.jsonl res_model.jsonl
  echo "t = $(( $(date +%s) - T0 )) s"; } > l13_5.txt 2>&1
echo "done in $(( $(date +%s) - T0 )) s; open l13_1.txt ... l13_5.txt when the lecture asks"
