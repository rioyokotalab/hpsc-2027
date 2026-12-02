// Every rank writes its own file (N files).  Usage: mpirun -np P ./11_file_per_rank DIR [N]
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>
using namespace std;
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  long N = argc > 2 ? atol(argv[2]) : 100000000;
  long Nlocal = N / size;
  vector<int> buffer(Nlocal, rank);
  char name[4096];
  snprintf(name, sizeof(name), "%s/part%04d.dat", argv[1], rank);
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();
  FILE* f = fopen(name, "w");
  fwrite(&buffer[0], sizeof(int), Nlocal, f);
  fflush(f); fsync(fileno(f)); fclose(f);
  MPI_Barrier(MPI_COMM_WORLD);
  double t = MPI_Wtime() - t0;
  if (!rank) printf("files P=%d %.0f MB: %.3f s (%.2f GB/s)\n", size, 4.0 * Nlocal * size / 1e6, t,
                    4.0 * Nlocal * size / t / 1e9);
  MPI_Finalize();
}
