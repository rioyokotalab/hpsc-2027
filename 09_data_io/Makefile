CXX = g++ -O3
MPICXX = mpicxx -O3
all: 00_write 01_read 10_mpi_io 11_file_per_rank
00_write: 00_write.cpp
	$(CXX) $< -o $@
01_read: 01_read.cpp
	$(CXX) $< -o $@
10_mpi_io: 10_mpi_io.cpp
	$(MPICXX) $< -o $@
11_file_per_rank: 11_file_per_rank.cpp
	$(MPICXX) $< -o $@
clean:
	rm -f 00_write 01_read 10_mpi_io 11_file_per_rank
