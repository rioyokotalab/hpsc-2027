# Lecture 13: the HPSC 2026 debugging examples (C++ and CUDA). Override the GPU with ARCH=sm_86 etc.
ARCH ?= sm_90
all: bounds bounds_asan factorial factorial_O check nocheck scan scan_g
bounds: 00_bounds.cpp
	g++ 00_bounds.cpp -o bounds
bounds_asan: 00_bounds.cpp
	g++ 00_bounds.cpp -g -fsanitize=address -o bounds_asan
factorial: 01_factorial.cpp
	g++ 01_factorial.cpp -Wall -O0 -o factorial
factorial_O: 01_factorial.cpp
	g++ 01_factorial.cpp -Wall -O -o factorial_O
check: 08_check.cu
	nvcc 08_check.cu -arch=$(ARCH) -o check
nocheck: 08_check.cu
	nvcc 08_check.cu -arch=$(ARCH) -DNOCHECK -o nocheck
scan: 09_scan.cu
	nvcc 09_scan.cu -arch=$(ARCH) -o scan
scan_g: 09_scan.cu
	nvcc 09_scan.cu -arch=$(ARCH) -g -G -o scan_g
clean:
	rm -f bounds bounds_asan factorial factorial_O check nocheck scan scan_g
