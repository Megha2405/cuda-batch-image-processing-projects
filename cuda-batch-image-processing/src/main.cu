#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

void CheckCuda(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(error);
    throw std::runtime_error(message.str());
  }
}

std::string ReadToken(std::istream& input) {
  std::string token;
  while (input >> token) {
    if (!token.empty() && token[0] == '#') {
      std::string ignored;
      std::getline(input, ignored);
      continue;
    }
    return token;
  }
  throw std::runtime_error("Unexpected end of PPM header.");
}

Image ReadPpm(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot open input image: " + path);
  if (ReadToken(input) != "P6") {
    throw std::runtime_error("Only binary PPM (P6) files are supported.");
  }

  Image image;
  image.width = std::stoi(ReadToken(input));
  image.height = std::stoi(ReadToken(input));
  const int max_value = std::stoi(ReadToken(input));
  if (image.width <= 0 || image.height <= 0 || max_value != 255) {
    throw std::runtime_error("Invalid PPM dimensions or max value (must be 255).");
  }
  input.get();  // Consume the single whitespace character after max value.

  const std::size_t byte_count =
      static_cast<std::size_t>(image.width) * image.height * 3;
  image.pixels.resize(byte_count);
  input.read(reinterpret_cast<char*>(image.pixels.data()),
             static_cast<std::streamsize>(byte_count));
  if (input.gcount() != static_cast<std::streamsize>(byte_count)) {
    throw std::runtime_error("Input PPM pixel data is incomplete.");
  }
  return image;
}

void WritePpm(const std::string& path, const Image& image) {
  std::ofstream output(path, std::ios::binary);
  if (!output) throw std::runtime_error("Cannot create output image: " + path);
  output << "P6\n" << image.width << " " << image.height << "\n255\n";
  output.write(reinterpret_cast<const char*>(image.pixels.data()),
               static_cast<std::streamsize>(image.pixels.size()));
  if (!output) throw std::runtime_error("Failed while writing output image.");
}

__device__ __forceinline__ unsigned char ClampByte(float value) {
  value = fminf(255.0f, fmaxf(0.0f, value));
  return static_cast<unsigned char>(value + 0.5f);
}

__global__ void GrayscaleKernel(const unsigned char* input,
                                unsigned char* output, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int index = (y * width + x) * 3;
  const float gray = 0.299f * input[index] + 0.587f * input[index + 1] +
                     0.114f * input[index + 2];
  const unsigned char value = ClampByte(gray);
  output[index] = value;
  output[index + 1] = value;
  output[index + 2] = value;
}

__global__ void BlurKernel(const unsigned char* input, unsigned char* output,
                           int width, int height) {
  __shared__ float weights[9];
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    const float values[9] = {1.0f, 2.0f, 1.0f, 2.0f, 4.0f,
                             2.0f, 1.0f, 2.0f, 1.0f};
    for (int i = 0; i < 9; ++i) weights[i] = values[i] / 16.0f;
  }
  __syncthreads();

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  for (int channel = 0; channel < 3; ++channel) {
    float sum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int px = max(0, min(width - 1, x + dx));
        const int py = max(0, min(height - 1, y + dy));
        const int source_index = (py * width + px) * 3 + channel;
        const int weight_index = (dy + 1) * 3 + (dx + 1);
        sum += input[source_index] * weights[weight_index];
      }
    }
    output[(y * width + x) * 3 + channel] = ClampByte(sum);
  }
}

__global__ void SobelKernel(const unsigned char* input, unsigned char* output,
                            int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int gx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  const int gy[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
  float sum_x = 0.0f;
  float sum_y = 0.0f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const int px = max(0, min(width - 1, x + dx));
      const int py = max(0, min(height - 1, y + dy));
      const int index = (py * width + px) * 3;
      const float gray = 0.299f * input[index] + 0.587f * input[index + 1] +
                         0.114f * input[index + 2];
      const int kernel_index = (dy + 1) * 3 + (dx + 1);
      sum_x += gray * gx[kernel_index];
      sum_y += gray * gy[kernel_index];
    }
  }
  const unsigned char edge = ClampByte(sqrtf(sum_x * sum_x + sum_y * sum_y));
  const int output_index = (y * width + x) * 3;
  output[output_index] = edge;
  output[output_index + 1] = edge;
  output[output_index + 2] = edge;
}

void CpuProcess(const Image& source, Image* destination,
                const std::string& operation) {
  const int width = source.width;
  const int height = source.height;
  destination->width = width;
  destination->height = height;
  destination->pixels.resize(source.pixels.size());

  const float blur_weights[9] = {1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
                                 2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
                                 1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f};
  const int gx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  const int gy[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int out_index = (y * width + x) * 3;
      if (operation == "grayscale") {
        const float gray = 0.299f * source.pixels[out_index] +
                           0.587f * source.pixels[out_index + 1] +
                           0.114f * source.pixels[out_index + 2];
        const auto value = static_cast<std::uint8_t>(
            std::min(255.0f, std::max(0.0f, gray + 0.5f)));
        destination->pixels[out_index] = value;
        destination->pixels[out_index + 1] = value;
        destination->pixels[out_index + 2] = value;
      } else if (operation == "blur") {
        for (int channel = 0; channel < 3; ++channel) {
          float sum = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              const int px = std::max(0, std::min(width - 1, x + dx));
              const int py = std::max(0, std::min(height - 1, y + dy));
              const int weight_index = (dy + 1) * 3 + dx + 1;
              sum += source.pixels[(py * width + px) * 3 + channel] *
                     blur_weights[weight_index];
            }
          }
          destination->pixels[out_index + channel] =
              static_cast<std::uint8_t>(std::min(255.0f, std::max(0.0f, sum + 0.5f)));
        }
      } else if (operation == "sobel") {
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const int px = std::max(0, std::min(width - 1, x + dx));
            const int py = std::max(0, std::min(height - 1, y + dy));
            const int index = (py * width + px) * 3;
            const float gray = 0.299f * source.pixels[index] +
                               0.587f * source.pixels[index + 1] +
                               0.114f * source.pixels[index + 2];
            const int kernel_index = (dy + 1) * 3 + dx + 1;
            sum_x += gray * gx[kernel_index];
            sum_y += gray * gy[kernel_index];
          }
        }
        const auto edge = static_cast<std::uint8_t>(
            std::min(255.0f, std::max(0.0f, std::sqrt(sum_x * sum_x + sum_y * sum_y) + 0.5f)));
        destination->pixels[out_index] = edge;
        destination->pixels[out_index + 1] = edge;
        destination->pixels[out_index + 2] = edge;
      }
    }
  }
}

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program
            << " --input FILE --output FILE --operation grayscale|blur|sobel"
               " [--block 1..32]\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string input_path;
    std::string output_path;
    std::string operation;
    int block_size = 16;

    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--help") {
        PrintUsage(argv[0]);
        return 0;
      }
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + argument);
      if (argument == "--input") input_path = argv[++i];
      else if (argument == "--output") output_path = argv[++i];
      else if (argument == "--operation") operation = argv[++i];
      else if (argument == "--block") block_size = std::stoi(argv[++i]);
      else throw std::runtime_error("Unknown argument: " + argument);
    }

    if (input_path.empty() || output_path.empty() || operation.empty()) {
      PrintUsage(argv[0]);
      return 1;
    }
    if (operation != "grayscale" && operation != "blur" && operation != "sobel") {
      throw std::runtime_error("Operation must be grayscale, blur, or sobel.");
    }
    if (block_size < 1 || block_size > 32) {
      throw std::runtime_error("Block size must be between 1 and 32.");
    }

    const Image source = ReadPpm(input_path);
    Image cpu_output;
    const auto cpu_start = std::chrono::high_resolution_clock::now();
    CpuProcess(source, &cpu_output, operation);
    const auto cpu_end = std::chrono::high_resolution_clock::now();
    const double cpu_ms =
        std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    const std::size_t byte_count = source.pixels.size();
    unsigned char* device_input = nullptr;
    unsigned char* device_output = nullptr;
    CheckCuda(cudaMalloc(&device_input, byte_count), "cudaMalloc input");
    CheckCuda(cudaMalloc(&device_output, byte_count), "cudaMalloc output");
    CheckCuda(cudaMemcpy(device_input, source.pixels.data(), byte_count,
                         cudaMemcpyHostToDevice), "copy input to GPU");

    const dim3 block(block_size, block_size);
    const dim3 grid((source.width + block_size - 1) / block_size,
                    (source.height + block_size - 1) / block_size);
    const auto gpu_start = std::chrono::high_resolution_clock::now();

    if (operation == "grayscale") {
      GrayscaleKernel<<<grid, block>>>(device_input, device_output,
                                       source.width, source.height);
    } else if (operation == "blur") {
      BlurKernel<<<grid, block>>>(device_input, device_output,
                                  source.width, source.height);
    } else {
      SobelKernel<<<grid, block>>>(device_input, device_output,
                                   source.width, source.height);
    }
    CheckCuda(cudaGetLastError(), "kernel launch");
    CheckCuda(cudaDeviceSynchronize(), "kernel execution");
    const auto gpu_end = std::chrono::high_resolution_clock::now();
    const double gpu_ms =
        std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    Image gpu_output;
    gpu_output.width = source.width;
    gpu_output.height = source.height;
    gpu_output.pixels.resize(byte_count);
    CheckCuda(cudaMemcpy(gpu_output.pixels.data(), device_output, byte_count,
                         cudaMemcpyDeviceToHost), "copy output from GPU");
    cudaFree(device_input);
    cudaFree(device_output);

    int max_difference = 0;
    for (std::size_t i = 0; i < byte_count; ++i) {
      max_difference = std::max(
          max_difference,
          std::abs(static_cast<int>(gpu_output.pixels[i]) -
                   static_cast<int>(cpu_output.pixels[i])));
    }

    WritePpm(output_path, gpu_output);
    const double speedup = gpu_ms > 0.0 ? cpu_ms / gpu_ms : 0.0;
    std::ofstream csv("results/performance.csv", std::ios::app);
    if (csv) {
      csv << "operation,width,height,block_size,cpu_ms,gpu_kernel_ms,speedup,max_difference\n";
      csv << operation << "," << source.width << "," << source.height << ","
          << block_size << "," << std::fixed << std::setprecision(6) << cpu_ms
          << "," << gpu_ms << "," << speedup << "," << max_difference << "\n";
    }

    std::cout << "Image: " << source.width << "x" << source.height << "\n"
              << "Operation: " << operation << "\n"
              << "GPU kernel time (ms): " << gpu_ms << "\n"
              << "CPU reference time (ms): " << cpu_ms << "\n"
              << "CPU/GPU kernel-time ratio: " << speedup << "\n"
              << "Maximum CPU/GPU output difference: " << max_difference << "\n"
              << "Output saved to: " << output_path << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
