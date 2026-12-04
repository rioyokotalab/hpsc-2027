# Final Report: A Fast Matrix Multiplication on Tensor Cores

Assigned in Lecture 10 (the same final report as HPSC 2026). Implement a matrix multiplication on the GPU and make it
as fast as possible, using the Tensor Cores of TSUBAME's H100.

- Start from `13_tensorcore.cu`: the shared-memory kernel `07_shared.cu` changed to use Tensor Cores (WMMA).
- Write the CUDA code yourself; do not call a library. `cublasGemmEx` is the reference: how close to its performance
  can you get?
- You can use as much AI as you want.
- Write `report.md`: each step you took, its GFLOP/s next to cuBLAS, its error against cuBLAS, and what limits it
  (use the roofline of Lecture 2).
- Submit: commit this folder with your kernel and `report.md`, then push to your fork. The final report is 30 % of the
  grade; the deadline is announced in class.

## Run

```
cd final_report
qsub -g <group> job.sh      # builds with make (ARCH=sm_90) and runs both programs on one H100
```

| File | What it is |
| --- | --- |
| `07_shared.cu` | shared-memory FP32 kernel (HPSC 2026 `07_cache`), timed against cuBLAS SGEMM |
| `13_tensorcore.cu` | the same kernel with WMMA Tensor Core tiles, timed against `cublasGemmEx` (FP16 Tensor Cores, FP32 accumulation) |
| `Makefile`, `job.sh` | build (`ARCH=sm_90` by default) and one gpu_1 job |

Both programs print the cuBLAS and kernel GFLOP/s for m = 10240, n = 8192, k = 4096, and the mean absolute difference
from cuBLAS. On a lab A100 80GB PCIe (CUDA 13.2, `make ARCH=sm_80`): `07_shared` 8,644 GFLOP/s (cuBLAS SGEMM 18,665),
`13_tensorcore` 10,924 GFLOP/s (cuBLAS 164,246).
