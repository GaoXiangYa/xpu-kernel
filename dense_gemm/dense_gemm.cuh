#pragma once

#include "common/bf16.cuh"

#include <cstdint>

namespace xpu::dense_gemm {

// Dense GEMM for XPUOJ "Dense GeMM (bf16)":
//
//   A: (M, K), row-major contiguous, bf16
//   B: (N, K), row-major contiguous, bf16
//   C: (M, N), row-major contiguous, bf16
//
//   C[i, j] = sum_k A[i, k] * B[j, k]        (i.e. C = A @ B^T)
using LaunchFn = void (*)(const bf16* A, const bf16* B, bf16* C, int64_t M, int64_t N, int64_t K, cudaStream_t stream);

// Version 0: student implementation.
void launch_v0(const bf16* A, const bf16* B, bf16* C, int64_t M, int64_t N, int64_t K, cudaStream_t stream = nullptr);

void launch_v1(const bf16* A, const bf16* B, bf16* C, int64_t M, int64_t N, int64_t K, cudaStream_t stream = nullptr);

void launch_v2(const bf16* A, const bf16* B, bf16* C, int64_t M, int64_t N, int64_t K, cudaStream_t stream = nullptr);

void launch_v3(const bf16* A, const bf16* B, bf16* C, int64_t M, int64_t N, int64_t K, cudaStream_t stream = nullptr);

struct Variant {
  const char* name;
  LaunchFn launch;
};

// Add every new implementation here. The test driver iterates this table.
inline constexpr Variant kVariants[] = {
    {"v0_naive", &launch_v0},
    {"v1", &launch_v1},
    {"v2", &launch_v2},
    {"v3", &launch_v3},
};

inline constexpr int kNumVariants = static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0]));

// CPU reference: double accumulation, then round to bf16.
inline void reference(const bf16* A, const bf16* B, bf16* C, int64_t M, int64_t N, int64_t K) {
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < N; ++j) {
      double acc = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<double>(bf16_to_float(A[i * K + k])) * static_cast<double>(bf16_to_float(B[j * K + k]));
      }
      C[i * N + j] = bf16_from_float(static_cast<float>(acc));
    }
  }
}

}  // namespace xpu::dense_gemm

// XPUOJ entry point. Must remain a C symbol with exactly this signature.
extern "C" void run_kernel(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int64_t M, int64_t N,
                           int64_t K);
