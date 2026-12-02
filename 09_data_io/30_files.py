# Many small files vs one file with the same bytes (metadata cost).
# python 30_files.py make DIR NFILES      write NFILES files of 4 KiB, and one file of the same total size
# python 30_files.py read DIR             read them back (run in another job, so the page cache is cold)
import sys, os, time
mode, d = sys.argv[1], sys.argv[2]
blk = b"x" * 4096
if mode == "make":
    n = int(sys.argv[3]); os.makedirs(f"{d}/small", exist_ok=True)
    t0 = time.perf_counter()
    for i in range(n):
        with open(f"{d}/small/{i:07d}.txt", "wb") as f: f.write(blk)
    t1 = time.perf_counter()
    with open(f"{d}/one.bin", "wb") as f:
        for i in range(n): f.write(blk)
        f.flush(); os.fsync(f.fileno())
    t2 = time.perf_counter()
    print(f"create {n} files of 4 KiB: {t1-t0:.2f} s ({n/(t1-t0):.0f} files/s); one file of {4096*n/1e6:.0f} MB: {t2-t1:.2f} s")
else:
    names = sorted(os.listdir(f"{d}/small"))
    t0 = time.perf_counter(); nb = 0
    for nm in names:
        with open(f"{d}/small/{nm}", "rb") as f: nb += len(f.read())
    t1 = time.perf_counter()
    with open(f"{d}/one.bin", "rb") as f: nb2 = len(f.read())
    t2 = time.perf_counter()
    print(f"read {len(names)} small files ({nb/1e6:.0f} MB): {t1-t0:.2f} s ({len(names)/(t1-t0):.0f} files/s, {nb/(t1-t0)/1e6:.1f} MB/s); "
          f"one file ({nb2/1e6:.0f} MB): {t2-t1:.3f} s ({nb2/(t2-t1)/1e6:.0f} MB/s)")
