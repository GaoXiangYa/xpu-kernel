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
#include <cmath>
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

template <int BM, int BK, int TM>
static __forceinline__ __device__ void load_a_shared(const bf16* __restrict__ src, bf16* dst, int M, int K,
                                                     int col_st) {
  const int ty = threadIdx.y;  // 0 ~ BM / TM
  const int tx = threadIdx.x;  // 0 ~ BN / TN
  const int row_st = blockIdx.y * BM;
  const int thread_size = blockDim.x * blockDim.y;
  const int thread_id = ty * blockDim.x + tx;
  for (int idx = thread_id; idx < BM * BK; idx += thread_size) {
    const int r = idx / BK;
    const int c = idx % BK;
    const int64_t gr = row_st + r;
    const int64_t gc = col_st + c;
    dst[r * BK + c] = (gr < M && gc < K) ? src[gr * K + gc] : bf16_from_float(0.f);
  }
}

template <int BN, int BK, int TN>
static __forceinline__ __device__ void load_b_shared(const bf16* __restrict__ src, bf16* dst, int N, int K,
                                                     int col_st) {
  const int ty = threadIdx.y;  // 0 ~ BM / TM
  const int tx = threadIdx.x;  // 0 ~ BN / TN
  const int row_st = blockIdx.x * BN;
  const int thread_size = blockDim.x * blockDim.y;
  const int thread_id = ty * blockDim.x + tx;
  for (int idx = thread_id; idx < BN * BK; idx += thread_size) {
    const int r = idx / BK;
    const int c = idx % BK;
    const int64_t gr = row_st + r;
    const int64_t gc = col_st + c;
    dst[r * BK + c] = (gr < N && gc < K) ? src[gr * K + gc] : bf16_from_float(0.f);
  }
}

template <int BN, int BM, int BK, int TN, int TM, int PAD = 1>
__global__ void dense_gemm_kernel_v2(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ C,
                                     int64_t M, int64_t N, int64_t K) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col_st = blockIdx.x * BN + tx * TN;
  const int row_st = blockIdx.y * BM + ty * TM;

  constexpr int LDS = BK + PAD;

  __shared__ bf16 As[BM][LDS];
  __shared__ bf16 Bs[BN][LDS];

  double reg_A[TM];
  double reg_B[TN];
  double reg_C[TM][TN] = {};

  for (int k = 0; k < K; k += BK) {
    load_a_shared<BM, LDS, TM>(A, &As[0][0], M, K, k);
    load_b_shared<BN, LDS, TN>(B, &Bs[0][0], N, K, k);

    __syncthreads();

    for (int ik = 0; ik < BK; ++ik) {
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        reg_A[m] = static_cast<double>(bf16_from_float(As[ty * TM + m][ik]));
      }
#pragma unroll
      for (int n = 0; n < TN; ++n) {
        reg_B[n] = static_cast<double>(bf16_from_float(Bs[tx * TN + n][ik]));
      }
#pragma unroll
      for (int m = 0; m < TM; ++m) {
#pragma unroll
        for (int n = 0; n < TN; ++n) {
          reg_C[m][n] = __fma_rn(reg_A[m], reg_B[n], reg_C[m][n]);
        }
      }
    }

    __syncthreads();
  }

#pragma unroll
  for (int m = 0; m < TM; ++m) {
#pragma unroll
    for (int n = 0; n < TN; ++n) {
      const int64_t row = row_st + m;
      const int64_t col = col_st + n;
      if (row < M && col < N) {
        C[row * N + col] = __double2bfloat16(reg_C[m][n]);
      }
    }
  }
}

void launch_v2(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int64_t M, int64_t N, int64_t K,
               cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) {
    return;
  }

  // TODO: choose block size and grid, then launch:
  constexpr int kBN = 64;
  constexpr int kBM = 64;
  constexpr int kBK = 64;

  constexpr int kTM = 4;
  constexpr int kTN = 4;

  constexpr int kDimX = (kBN + kTN - 1) / kTN;
  constexpr int kDimY = (kBM + kTM - 1) / kTM;

  const int64_t grid_x = (N + kBN - 1) / kBN;
  // const int64_t grid_y = (M + kDimY - 1) / kDimY;

  constexpr int kMaxGridY = 65535;
  constexpr int kMaxGridX = (int64_t(1) << 31) - 1;
  if (grid_x > kMaxGridX) {
    throw std::invalid_argument("launch_v2: N is too large for a single grid.x");
  }
  dim3 block(kDimX, kDimY);
  const int64_t chunk_rows = kMaxGridY * kBM;
  for (int64_t m0 = 0; m0 < M; m0 += chunk_rows) {
    const int64_t rows = std::min(chunk_rows, M - m0);
    const int64_t grid_y_chunk = (rows + kBM - 1) / kBM;
    dim3 grid(grid_x, grid_y_chunk);
    dense_gemm_kernel_v2<kBN, kBM, kBK, kTN, kTM, 4><<<grid, block, 0, stream>>>(A + m0 * K, B, C + m0 * N, rows, N, K);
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
  xpu::dense_gemm::launch_v2(A, B, C, M, N, K, nullptr);
}
#endif
