# Tokenize text from a FineWeb-Edu parquet file with the GPT-2 tokenizer (tiktoken):
# tokens per second with 1, 2, 4, ... threads (Exercise 1), and optionally write token shards.
# python 20_tokenize.py PARQUET [DOCS] [threads ...]
# python 20_tokenize.py PARQUET DOCS --shards OUTDIR TOKENS_PER_SHARD
import sys, time, os, numpy as np, pyarrow.parquet as pq, tiktoken
path = sys.argv[1]
docs = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
enc = tiktoken.get_encoding("gpt2")
t0 = time.perf_counter()
pf = pq.ParquetFile(path)
texts = []
for rg in range(pf.num_row_groups):
    texts += pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
    if len(texts) >= docs: break
texts = texts[:docs]
t_read = time.perf_counter() - t0
nbytes = sum(len(t.encode()) for t in texts)
print(f"read+decode parquet: {docs} documents, {nbytes/1e6:.1f} MB of text in {t_read:.2f} s "
      f"({nbytes/t_read/1e6:.0f} MB/s)", flush=True)
if "--shards" in sys.argv:
    out, per = sys.argv[sys.argv.index("--shards") + 1], int(sys.argv[sys.argv.index("--shards") + 2])
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter()
    ids = enc.encode_ordinary_batch(texts, num_threads=os.cpu_count())
    flat = np.array([x for t in ids for x in t + [enc.eot_token]], dtype=np.uint16)
    for i in range(0, len(flat), per):
        flat[i:i + per].tofile(f"{out}/shard_{i // per:05d}.bin")
    print(f"wrote {len(flat):,} tokens in {(len(flat) + per - 1) // per} shards in {time.perf_counter() - t0:.1f} s")
    sys.exit()
threads = [int(a) for a in sys.argv[3:]] or [1, 2, 4, 8, 16]
for k in threads:
    t0 = time.perf_counter()
    ids = enc.encode_ordinary_batch(texts, num_threads=k)
    t = time.perf_counter() - t0
    ntok = sum(len(i) for i in ids)
    print(f"tokenize threads={k:3d}: {ntok/1e6:.2f} M tokens in {t:.2f} s = {ntok/t/1e6:.2f} M tokens/s "
          f"({ntok/t/k/1e6:.2f} M per thread), {nbytes/ntok:.2f} bytes/token", flush=True)
