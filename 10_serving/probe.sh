#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=2:00:00
#$ -N l10probe
#$ -j y
# The class measurements of Lecture 10 (one H100, about 1.5 hours; run by the teacher, not by students).
# Output of 2026-12-03: probe_output_example.txt
module load python/3.14.10 cuda/13.1.1
source ~/hpsc-serve/bin/activate
M=/gs/bs/tga-hpc-lecture/hpsc-models
Q=$M/Qwen3-8B; D=$M/Qwen3-0.6B
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
F="^(decode|prefill|engine|spec)|Traceback|Error"
python 20_batch.py $Q --batches 1,4,16,64,256 --prefill 512,2048,8192 2>&1 | grep -E "$F"
python 20_batch.py $Q --batches 1,16,64,256 --quant fp8 --prefill 8192 2>&1 | grep -E "$F"
python 20_batch.py $Q --batches 1,64,256 --kv-dtype fp8 2>&1 | grep -E "$F"
python 20_batch.py $Q --batches 1,16,64 --spec $D --k 4 2>&1 | grep -E "$F"
python 20_batch.py $Q --batches 1,16,64 --text 2>&1 | grep -E "$F"
python 40_continuous.py $Q 2>&1 | grep -E "batching|requests|Traceback|Error"
echo "=== serving: Poisson arrivals, 512 tokens in, 256 out"
vllm serve $Q --port 8137 --max-model-len 4096 --gpu-memory-utilization 0.9 --seed 0 > serve.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s localhost:8137/v1/models >/dev/null && break; sleep 5; done
for R in 32 48 64 96 128; do
  vllm bench serve --backend vllm --model $Q --port 8137 --dataset-name random --random-input-len 512 \
    --random-output-len 256 --num-prompts 1000 --request-rate $R --seed 0 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 --goodput ttft:500 tpot:50 2>&1 \
    | grep -E "Request rate|Successful|Benchmark duration|Request throughput|Output token throughput|Request goodput|TTFT|TPOT|ITL" | sed "s/^/rate $R | /"
done
kill $SP; wait $SP 2>/dev/null
grep -E "KV cache size" serve.log | head -1
for P in 64 192 448 960; do python 00_decode.py --size 1.5b --batch 64 --prompt $P --new 64; done
python 50_quality.py $Q 2>&1 | grep "^quality"
python 50_quality.py $Q --quant fp8 2>&1 | grep "^quality"
python 50_quality.py $Q --kv-dtype fp8 2>&1 | grep "^quality"
