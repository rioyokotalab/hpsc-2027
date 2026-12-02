#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=0:10:00
#$ -N l10job
#$ -j y
# Lecture 10: one H100 for about 5 minutes. Submit: qsub -g tga-hpc-lecture job.sh
module load python/3.14.10 cuda/13.1.1
source ~/hpsc-serve/bin/activate          # vLLM venv (see README)
M=/gs/bs/tga-hpc-lecture/hpsc-models
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
S=$(date +%s)
echo "=== 00_decode: our 1.5B GPT without and with a KV cache"
python 00_decode.py --size 1.5b --batch 64 --new 64
echo "($(( $(date +%s) - S )) s)"
echo "=== 10_kv_size: Qwen3-8B"
python 10_kv_size.py $M/Qwen3-8B
echo "($(( $(date +%s) - S )) s)"
echo "=== 20_batch: Qwen3-8B decode at batch 1 and 64 (eager mode: no CUDA graphs, starts fast)"
python 20_batch.py $M/Qwen3-8B --batches 1,64 --eager 2>&1 | grep -E "^(decode|engine)|KV cache size"
echo "job: $(( $(date +%s) - S )) s"
