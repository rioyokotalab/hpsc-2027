// Write N integers to a file as text or as binary; time the write and the fsync separately.
// Usage: ./00_write ascii|binary FILE [N]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  const char* mode = argv[1];
  const char* path = argv[2];
  long N = argc > 3 ? atol(argv[3]) : 100000000;
  vector<int> buffer(N, 1);
  double t0 = now();
  FILE* f = fopen(path, "w");
  if (!strcmp(mode, "ascii"))
    for (long i = 0; i < N; i++) fprintf(f, "%d\n", buffer[i]);
  else
    fwrite(&buffer[0], sizeof(int), N, f);
  fflush(f);
  double t1 = now();
  fsync(fileno(f));                    // wait until the data is on the storage servers
  fclose(f);
  double t2 = now();
  long bytes = !strcmp(mode, "ascii") ? 2 * N : 4 * N;
  printf("%-6s N=%ld %.0f MB: write %.3f s (%.2f GB/s), +fsync %.3f s (%.2f GB/s)\n", mode, N,
         bytes / 1e6, t1 - t0, bytes / (t1 - t0) / 1e9, t2 - t0, bytes / (t2 - t0) / 1e9);
}
