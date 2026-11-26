#include "dense_gemm/dense_gemm.cuh"

#include "common/bench_options.h"
#include "common/benchmark.cuh"
#include "common/bf16.cuh"
#include "common/cuda_check.cuh"
#include "common/device_buffer.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

namespace {

struct Shape {
  int64_t m;
  int64_t n;
  int64_t k;
};

// Two small cases plus all five official XPUOJ shapes.
constexpr Shape kShapes[] = {
    {2, 2, 3},           {128, 256, 512},    {6400, 6400, 1792},  {20480, 2048, 3072},
    {1792, 18176, 2816}, {9248, 6176, 1248}, {113408, 128, 5120},
};

std::size_t a_elements(const Shape& shape) {
  return static_cast<std::size_t>(shape.m) * static_cast<std::size_t>(shape.k);
}

std::size_t b_elements(const Shape& shape) {
  return static_cast<std::size_t>(shape.n) * static_cast<std::size_t>(shape.k);
}

std::size_t c_elements(const Shape& shape) {
  return static_cast<std::size_t>(shape.m) * static_cast<std::size_t>(shape.n);
}

int run_benchmark(const xpu::test::BenchCliOptions& options) {
  cudaDeviceProp properties{};
  XPU_CUDA_CHECK(cudaGetDeviceProperties(&properties, options.device));

  int sm_major = 0;
  int sm_minor = 0;
  XPU_CUDA_CHECK(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, options.device));
  XPU_CUDA_CHECK(cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, options.device));

  std::printf("== dense_gemm benchmark ==\n");
  std::printf("C = A @ B^T, A=(M,K), B=(N,K), C=(M,N), bf16 in/out\n");
  std::printf("device %d: %s (sm_%d%d, %.1f GiB)\n", options.device, properties.name, sm_major, sm_minor,
              static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
  std::printf("variants:");
  for (const auto& variant : xpu::dense_gemm::kVariants) {
    std::printf(" %s", variant.name);
  }
  std::printf("\n");

  int cases = 0;
  int failures = 0;

  for (const Shape& shape : kShapes) {
    const std::size_t a_count = a_elements(shape);
    const std::size_t b_count = b_elements(shape);
    const std::size_t c_count = c_elements(shape);
    const double a_mib = static_cast<double>(a_count * sizeof(xpu::bf16)) / (1024.0 * 1024.0);
    const double b_mib = static_cast<double>(b_count * sizeof(xpu::bf16)) / (1024.0 * 1024.0);
    const double c_mib = static_cast<double>(c_count * sizeof(xpu::bf16)) / (1024.0 * 1024.0);
    const double flops =
        2.0 * static_cast<double>(shape.m) * static_cast<double>(shape.n) * static_cast<double>(shape.k);

    std::printf("\nM = %lld, N = %lld, K = %lld  (A %.1f MiB, B %.1f MiB, C %.1f MiB)\n",
                static_cast<long long>(shape.m), static_cast<long long>(shape.n), static_cast<long long>(shape.k),
                a_mib, b_mib, c_mib);

    // Performance does not depend on the values; avoid a long random fill.
    const std::vector<xpu::bf16> h_A(a_count, xpu::bf16_from_float(1.0f));
    const std::vector<xpu::bf16> h_B(b_count, xpu::bf16_from_float(1.0f));

    const auto d_A = xpu::make_device_buffer(h_A);
    const auto d_B = xpu::make_device_buffer(h_B);
    xpu::DeviceBuffer<xpu::bf16> d_C(c_count);

    for (const auto& variant : xpu::dense_gemm::kVariants) {
      const xpu::test::BenchOptions bench_options{options.warmup, options.iters, options.rounds};
      try {
        const auto stats = xpu::test::benchmark(
            [&] { variant.launch(d_A.data(), d_B.data(), d_C.data(), shape.m, shape.n, shape.k, nullptr); }, nullptr,
            bench_options);
        const double tflops = stats.median_ms > 0.0 ? flops / (stats.median_ms * 1e-3) / 1e12 : 0.0;
        std::printf("  %-12s median=%.4f ms  min=%.4f  max=%.4f  %.2f TFLOP/s  (iters=%d, rounds=%d)\n", variant.name,
                    stats.median_ms, stats.min_ms, stats.max_ms, tflops, stats.iters, stats.rounds);
        ++cases;
      } catch (const std::exception& error) {
        std::printf("  %-12s FAIL  %s\n", variant.name, error.what());
        ++failures;
      }
    }
  }

  std::printf("\nBenchmarked %d case(s), %d failure(s)\n", cases, failures);
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const auto options = xpu::test::parse_bench_options(argc, argv, "dense_gemm: CUDA kernel benchmark");

  try {
    XPU_CUDA_CHECK(cudaSetDevice(options.device));
    return run_benchmark(options);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "fatal: %s\n", error.what());
    return 1;
  }
}
