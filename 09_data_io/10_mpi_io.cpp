// All ranks write one shared file with MPI-IO, independently (write_at) or collectively (write_all).
// Usage: mpirun -np P ./10_mpi_io indep|coll FILE [N]
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace std;
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  bool coll = !strcmp(argv[1], "coll");
  long N = argc > 3 ? atol(argv[3]) : 100000000;
  long Nlocal = N / size;
  MPI_Offset offset = (MPI_Offset)Nlocal * rank * sizeof(int);    // in bytes
  vector<int> buffer(Nlocal, rank);
  MPI_File file;
  MPI_File_open(MPI_COMM_WORLD, argv[2], MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file);
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();
  if (coll) {
    MPI_File_set_view(file, offset, MPI_INT, MPI_INT, "native", MPI_INFO_NULL);
    MPI_File_write_all(file, &buffer[0], Nlocal, MPI_INT, MPI_STATUS_IGNORE);
  } else {
    MPI_File_write_at(file, offset, &buffer[0], Nlocal, MPI_INT, MPI_STATUS_IGNORE);
  }
  MPI_File_sync(file);
  MPI_File_close(&file);
  MPI_Barrier(MPI_COMM_WORLD);
  double t = MPI_Wtime() - t0;
  if (!rank) printf("%-5s P=%d %.0f MB: %.3f s (%.2f GB/s)\n", coll ? "coll" : "indep", size,
                    4.0 * Nlocal * size / 1e6, t, 4.0 * Nlocal * size / t / 1e9);
  MPI_Finalize();
}
