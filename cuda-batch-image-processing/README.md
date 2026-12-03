# GPU-Accelerated Batch Image Processing Using CUDA

A CUDA C++ capstone starter project that processes PPM (P6) images using GPU kernels.
It supports grayscale conversion, 3x3 Gaussian blur, and Sobel edge detection. It
also measures GPU kernel time and a CPU reference implementation.

## Features
- CUDA kernels for grayscale, Gaussian blur, and Sobel edge detection.
- CPU reference implementations for output validation and timing.
- Command-line options for input, output, operation, and CUDA block size.
- CSV performance report written to `results/performance.csv`.
- PPM P6 input/output to avoid external image-library dependencies.

## Requirements
- NVIDIA GPU with CUDA support.
- NVIDIA driver compatible with the installed CUDA Toolkit.
- CUDA Toolkit (`nvcc`).
- A C++ compiler supported by your CUDA Toolkit.
- GNU Make (for the provided Makefile).

This project uses **native NVIDIA CUDA**. An Intel-only or AMD-only GPU cannot run
these CUDA kernels. If your Windows laptop has no compatible NVIDIA GPU, use a
CUDA-enabled Google Colab runtime or another NVIDIA GPU machine.

## Build (Linux / CUDA-enabled environment)
```bash
make
```
Or directly:
```bash
nvcc -O2 -std=c++14 -Iinclude src/main.cu -o cuda_image_processor
```

## Run
```bash
./cuda_image_processor --input input/sample.ppm --output output/result.ppm --operation grayscale
./cuda_image_processor --input input/sample.ppm --output output/blur.ppm --operation blur --block 16
./cuda_image_processor --input input/sample.ppm --output output/edges.ppm --operation sobel
```

Supported operations: `grayscale`, `blur`, `sobel`.

Options:
- `--input PATH`: input PPM image (required)
- `--output PATH`: output PPM image (required)
- `--operation NAME`: operation (required)
- `--block N`: threads per block dimension; default 16 (valid range 1–32)
- `--help`: show usage

## Input format
The program accepts binary PPM (P6), 8-bit RGB images with max value 255.
A sample image is included at `input/sample.ppm`.

## Output and performance
The processed image is written to the output path. GPU kernel time, CPU reference
time, and speedup are appended to `results/performance.csv`. The first run may
include CUDA initialization overhead outside the measured kernel interval.
For small images, GPU execution may not be faster because data-transfer and
launch overhead can dominate.

## Validation
The program compares the GPU result with a CPU reference result and reports the
maximum per-channel absolute difference. A difference of 0 is expected for
grayscale and Sobel; blur may differ by at most rounding effects.

## Repository structure
```text
src/main.cu                 CUDA kernels, CPU references, CLI, image I/O
include/                    Reserved for future shared headers
input/sample.ppm            Sample P6 RGB image
output/                     Generated processed images
results/performance.csv     Generated timing data
screenshots/                Add screenshots of successful runs
Makefile                    Build instructions
```

## Notes for the capstone submission
1. Run the program on actual NVIDIA CUDA hardware.
2. Keep your own execution screenshots and generated outputs.
3. Test with larger images or a batch of images before claiming large-data support.
4. Update this README with your GPU model, CUDA version, image sizes, and actual
   measured results.
5. Review and understand the code, modify it, and ensure the final submission
   reflects your own work and your course's AI-use rules.
