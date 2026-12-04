#include <cstdio>
#include <cstdlib>

// Check the last CUDA error and name the line that called CHECK (HPSC 2026 used a function, which named its own line)
#define CHECK(call) do { call; cudaError_t e = cudaGetLastError(); \
  if (e != cudaSuccess) { fprintf(stderr, "CUDA failure %s:%d: '%s'\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } \
} while (0)

__global__ void thread(float *a) {
  a[threadIdx.x] = threadIdx.x;
}

int main(void) {
  const int N = 2048;
  float *a;
  cudaMallocManaged(&a, N*sizeof(float));
#ifdef NOCHECK
  thread<<<1,N>>>(a);
#else
  CHECK((thread<<<1,N>>>(a)));
#endif
  cudaDeviceSynchronize();
  for (int i=0; i<N; i+=1023)
    printf("a[%d] = %g\n", i, a[i]);
  cudaFree(a);
}
