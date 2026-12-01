NVCC ?= nvcc
TARGET=image_pipeline
SRC=src/main.cu
FLAGS=-O3

all:
	$(NVCC) $(FLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET) output_cpu.ppm output_gpu.ppm
