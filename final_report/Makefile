ARCH ?= sm_90
all: 07_shared 13_tensorcore
07_shared: 07_shared.cu
	nvcc 07_shared.cu -O3 -arch=$(ARCH) -Xcompiler "-O3 -fopenmp" -lcublas -o 07_shared
13_tensorcore: 13_tensorcore.cu
	nvcc 13_tensorcore.cu -O3 -arch=$(ARCH) -Xcompiler "-O3 -fopenmp" -lcublas -o 13_tensorcore
clean:
	rm -f 07_shared 13_tensorcore
