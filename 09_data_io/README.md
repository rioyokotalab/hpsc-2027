# Lecture 9: Data pipeline and I/O

Where training data and training state live: text or binary files on four TSUBAME4.0 storages, tokenizing
text into shards, many small files on Lustre, splitting data exactly once over ranks and DataLoader workers,
feeding the 1.5B GPT of Lectures 6–8 from real text, and saving and loading its 19 GB training state.
Your own job uses 16 CPU cores and no GPU. The GPU part runs once for the whole class, and its output is
`job_output_example.txt`.

The data is the first file of FineWeb-Edu (`sample/10BT/000_00000.parquet`, 726,000 web pages of
educational text, 2.15 GB, ODC-By license), at `/gs/bs/tga-hpc-lecture/hpsc-data/`.
The Python programs use the environment of Lecture 3 (`~/hpsc-venv`, see `../03_python/README.md`) plus two packages:

```
. ~/hpsc-venv/bin/activate
pip install tiktoken pyarrow
```

## Run

```
cd 09_data_io
qsub -g <group> job.sh                 # your job: 16 CPU cores, about 5 min
qsub -g <group> job_class.sh           # the class run: one node with 4 H100s, about 30 min (TA only)
python check_loader.py 70_loader.py    # Homework: no GPU, runs anywhere
```

| File | What it shows |
| --- | --- |
| `00_write.cpp`, `01_read.cpp` | 10⁸ integers written as text and as binary; time to write and to `fsync` (until the data is on the storage) |
| `10_mpi_io.cpp` | P ranks write one shared file with MPI-IO, independently (`MPI_File_write_at`) or collectively (`MPI_File_write_all`) |
| `11_file_per_rank.cpp` | P ranks write one file each |
| `20_tokenize.py` | parquet read, GPT-2 tokenizer (tiktoken) with 1–16 threads, and `uint16` token shards (Exercise 1) |
| `30_files.py` | 20,000 files of 4 KiB vs one file of the same bytes |
| `40_split.py` | 4 ranks × 4 workers: which samples are repeated, and the split that gives each once |
| `50_feed.py`, `gpt.py` | DDP training of the 1.5B GPT fed from GPU memory, from shards and from text, with 0–8 workers (Exercise 2) |
| `60_checkpoint.py` | FSDP training state saved with `torch.save` (one writer) and with `torch.distributed.checkpoint` (every rank), synchronous and asynchronous, to the node SSD and /gs/bs with 1 and 8 stripes (Exercises 3 and 4) |
| `job.sh`, `job_class.sh` | your job and the class run |
| `70_loader.py`, `check_loader.py` | Homework: a sharded loader and its checker |
| `job_output_example.txt` | output of `job_class.sh` on one node_f; run 9649413 on 2026-12-02; the slides quote earlier runs of the same scripts. GPU step times repeat within a few percent; shared-storage numbers do not: small-file creation took 17 s in one run and 41 s in this one, and a file per rank reached 10 GB/s in one run and 5.5 GB/s here, because every other job uses the same disks. The shard size here was printed by plain `du` right after the write (105M); the script now prints the apparent size, 2 B × 104.5 M tokens ≈ 200M |

## Homework

Copy `70_loader.py` to `my_loader.py` and fix it. `python check_loader.py my_loader.py` passes when, over 4 ranks
with 0, 1 and 4 workers, every window of every shard comes exactly once, the order changes with `seed`,
`start=s` resumes at batch s exactly as the uninterrupted run, and one rank delivers at least 250,000 tokens/s,
10 times what one H100 trains on in `job_output_example.txt`. Then write `homework.md` with your prediction,
the checker output, how your loader decides which windows each rank and worker reads, and what a checkpoint must
store so that training resumes on the same data.
