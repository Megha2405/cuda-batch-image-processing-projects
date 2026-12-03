NVCC ?= nvcc
NVCC_FLAGS ?= -O2 -std=c++14
TARGET = cuda_image_processor
SOURCE = src/main.cu

.PHONY: all clean run
all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCC_FLAGS) -Iinclude $(SOURCE) -o $(TARGET)

run: $(TARGET)
	./$(TARGET) --input input/sample.ppm --output output/sample_grayscale.ppm --operation grayscale

clean:
	rm -f $(TARGET) output/*.ppm results/performance.csv
