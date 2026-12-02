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
#include <cstdint>
#include <stdexcept>

namespace xpu {
namespace dense_gemm {

using bf16 = __nv_bfloat16;

__host__ __device__ __forceinline__ bf16 bf16_from_float(float value) {
  return __float2bfloat16(value);
}

__host__ __device__ __forceinline__ float bf16_to_float(bf16 value) {
  return __bfloat162float(value);
}

template <int BM, int BN, int BK>
__global__ void dense_gemm_kernel_v1(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ C,
                                     int64_t M, int64_t N, int64_t K) {
  const int tx = threadIdx.x;  // 0..BN-1
  const int ty = threadIdx.y;  // 0..BM-1
  const int64_t col = (int64_t)blockIdx.x * BN + tx;
  const int64_t row = (int64_t)blockIdx.y * BM + ty;

  __shared__ bf16 As[BM][BK];
  __shared__ bf16 Bs[BN][BK];

  float sum = 0.0f;

  for (int k = 0; k < K; k += BK) {
    // A tile: As[r][c] = A[by*BM + r][k0 + c], load by (tx as c, ty as r)
    {
      const int r = ty;
      const int c = tx;  // but BK may != BN... assume BM==BN==BK==32
      const int64_t gr = row;
      const int64_t gc = k + c;
      As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : bf16_from_float(0.f);
    }
    // B tile: Bs[r][c] = B[bx*BN + r][k0 + c], load by (tx as c, ty as r)
    {
      const int r = ty;
      const int c = tx;
      const int64_t gr = (int64_t)blockIdx.x * BN + r;  // B row = N index
      const int64_t gc = k + c;
      Bs[r][c] = (gr < N && gc < K) ? B[gr * K + gc] : bf16_from_float(0.f);
    }
    __syncthreads();

    for (int ik = 0; ik < BK; ++ik) {
      float a = bf16_to_float(As[ty][ik]);
      float b = bf16_to_float(Bs[tx][ik]);
      sum += a * b;
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = bf16_from_float(sum);
  }
}

void launch_v1(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int64_t M, int64_t N, int64_t K,
               cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) {
    return;
  }

  // TODO: choose block size and grid, then launch:
  constexpr int kBN = 32;
  constexpr int kBM = 32;
  constexpr int kBK = 32;
  constexpr int kDimX = kBN;
  constexpr int kDimY = kBM;

  const int64_t grid_x = (N + kBN - 1) / kBN;
  const int64_t grid_y = (M + kBM - 1) / kBM;

  constexpr int kMaxGridY = 65535;
  constexpr int kMaxGridX = (int64_t(1) << 31) - 1;
  if (grid_x > kMaxGridX) {
    throw std::invalid_argument("launch_v1: N is too large for a single grid.x");
  }
  dim3 block(kDimX, kDimY);
  const int64_t chunk_rows = kMaxGridY * kBM;
  for (int64_t m0 = 0; m0 < M; m0 += chunk_rows) {
    const int64_t rows = std::min(chunk_rows, M - m0);
    const int64_t grid_y_chunk = (rows + kBM - 1) / kBM;
    dim3 grid(grid_x, grid_y_chunk);
    dense_gemm_kernel_v1<kBN, kBM, kBK><<<grid, block, 0, stream>>>(A + m0 * K, B, C + m0 * N, rows, N, K);
  }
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
  xpu::dense_gemm::launch_v1(A, B, C, M, N, K, nullptr);
}
#endif
