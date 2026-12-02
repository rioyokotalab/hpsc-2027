# KV cache bytes per token and weight bytes, from a model's config.json (no GPU)
# python 10_kv_size.py MODEL_DIR [GPU_GB]
import json, sys, glob, os

d = sys.argv[1]
gpu_gb = float(sys.argv[2]) if len(sys.argv) > 2 else 94.0
c = json.load(open(os.path.join(d, "config.json")))
L, Hkv = c["num_hidden_layers"], c["num_key_value_heads"]
hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
s = 2  # BF16
kv = 2 * L * Hkv * hd * s  # K and V, every layer
w = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors")))
print(f"layers {L}, KV heads {Hkv} (query heads {c['num_attention_heads']}), head dim {hd}")
print(f"KV cache: 2 x {L} x {Hkv} x {hd} x {s} B = {kv:,} B = {kv / 1024:.0f} KiB per token")
print(f"weights: {w / 1e9:.2f} GB (safetensors files)")
for n in (1_000, 8_192, 32_768):
    print(f"  one request of {n:6,} tokens: {n * kv / 1e9:6.2f} GB of KV")
free = 0.9 * gpu_gb - w / 1e9
print(f"0.9 x {gpu_gb:.0f} GB - weights = {free:.1f} GB -> about {free * 1e9 / kv:,.0f} tokens of KV (before activations)")
