// Self-contained submission skeleton for XPUOJ "Dense GeMM (bf16)".
//
// Copy this file to the judge as-is; all OJ-facing pieces live here:
//   * bf16 conversion helpers
//   * one __global__ kernel
//   * launch_v0 (grid/block configuration)
//   * extern "C" run_kernel entry point
//
// TODO:
//   1. Implement C[i, j] = sum_k A[i, k] * B[j, k].
//   2. Choose a tiling / block strategy and configure the grid.
//   3. Remember that M can be as large as 113408 in the official cases:
//      do not blindly use blockIdx.y = row if that exceeds CUDA's grid.y limit
//      (65535). A flattened grid or row-tile grid is safer.
//   4. Store the accumulated result as bf16.
#include <stdint.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace xpu {
namespace dense_gemm {

using bf16 = __nv_bfloat16;

__host__ __device__ __forceinline__ bf16 bf16_from_float(float value) {
  return __float2bfloat16(value);
}

__host__ __device__ __forceinline__ float bf16_to_float(bf16 value) {
  return __bfloat162float(value);
}

__global__ void dense_gemm_kernel_v0(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ C,
                                     int64_t M, int64_t N, int64_t K) {
  // TODO: compute one or more C elements per thread/block.
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= N || row >= M) {
    return;
  }
  float sum = 0.0f;
  for (int i = 0; i < K; ++ i) {
    float a = bf16_to_float(A[row * K + i]);
    float b = bf16_to_float(B[col * K + i]);
    sum += a * b;
  }
  C[row * N + col] = bf16_from_float(sum);
}

void launch_v0(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int64_t M, int64_t N, int64_t K,
               cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) {
    return;
  }

  // TODO: choose block size and grid, then launch:
  //   dense_gemm_kernel_v0<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  constexpr int kThreadX = 32;
  constexpr int kThreadY = 32;
  dim3 block(kThreadX, kThreadY);
  dim3 grid((N + kThreadX - 1) / kThreadX, (M + kThreadY - 1) / kThreadY);
  dense_gemm_kernel_v0<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace dense_gemm
}  // namespace xpu

// XPUOJ entry point. Must stay a C symbol with exactly this signature.
//
// For local multi-version builds CMake defines XPU_DISABLE_OJ_ENTRY on every
// version file except v0, so only one run_kernel is linked. When this file is
// submitted to XPUOJ standalone, the macro is not defined and the entry point
// is included.
#ifndef XPU_DISABLE_OJ_ENTRY
extern "C" void run_kernel(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int64_t M, int64_t N,
                           int64_t K) {
  xpu::dense_gemm::launch_v0(A, B, C, M, N, K, nullptr);
}
#endif
