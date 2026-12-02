// Read a binary file back and time it.  Usage: ./01_read FILE
#include <cstdio>
#include <chrono>
#include <vector>
using namespace std;
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "r");
  fseek(f, 0, SEEK_END); long bytes = ftell(f); fseek(f, 0, SEEK_SET);
  vector<char> buffer(bytes);
  auto tic = chrono::steady_clock::now();
  size_t got = fread(&buffer[0], 1, bytes, f);
  auto toc = chrono::steady_clock::now();
  fclose(f);
  double t = chrono::duration<double>(toc - tic).count();
  printf("read %.0f MB: %.3f s (%.2f GB/s)\n", got / 1e6, t, got / t / 1e9);
}
