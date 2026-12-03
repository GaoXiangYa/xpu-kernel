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

__device__ __forceinline__ uint2 pack_double4_to_bf16x4(const double4_32a& v) {
  const uint32_t x = __bfloat16_as_ushort(__double2bfloat16(v.x));

  const uint32_t y = __bfloat16_as_ushort(__double2bfloat16(v.y));

  const uint32_t z = __bfloat16_as_ushort(__double2bfloat16(v.z));

  const uint32_t w = __bfloat16_as_ushort(__double2bfloat16(v.w));

  return make_uint2(x | (y << 16), z | (w << 16));
}

__device__ __forceinline__ double4_32a unpack_bf16x4_to_double4(const uint2& v) {
  return make_double4_32a(
      static_cast<double>(__uint_as_float(v.x << 16)), static_cast<double>(__uint_as_float(v.x & 0xFFFF0000u)),
      static_cast<double>(__uint_as_float(v.y << 16)), static_cast<double>(__uint_as_float(v.y & 0xFFFF0000u)));
}

__device__ __forceinline__ double4_32a vector_fma(const double4_32a& a, const double4_32a& b, const double4_32a& c) {
  return make_double4_32a(__fma_rn(a.x, b.x, c.x), __fma_rn(a.y, b.y, c.y), __fma_rn(a.z, b.z, c.z),
                          __fma_rn(a.w, b.w, c.w));
}

template <int ROWS, int LDS, int TM>
static __forceinline__ __device__ void load_a_shared(const bf16* __restrict__ src, bf16* dst, int M, int K,
                                                     int col_st) {
  const int ty = threadIdx.y;  // 0 ~ BM / TM
  const int tx = threadIdx.x;  // 0 ~ BN / TN
  const int row_st = blockIdx.y * ROWS;
  const int thread_size = blockDim.x * blockDim.y;
  const int thread_id = ty * blockDim.x + tx;
  for (int idx = thread_id; idx < ROWS * LDS; idx += thread_size) {
    const int r = idx / LDS;
    const int c = idx % LDS;
    const int64_t gr = row_st + r;
    const int64_t gc = col_st + c;
    dst[c * LDS + r] = (gr < M && gc < K) ? src[gr * K + gc] : bf16_from_float(0.f);
  }
}

template <int ROWS, int LDS, int TM, int VEC_SIZE = 4>
static __forceinline__ __device__ void load_a_shared_vec(const bf16* __restrict__ src, bf16* dst, int M, int K,
                                                         int col_st) {
  const int ty = threadIdx.y;  // 0 ~ BM / TM
  const int tx = threadIdx.x;  // 0 ~ BN / TN
  const int row_st = blockIdx.y * ROWS;
  const int thread_size = blockDim.x * blockDim.y;
  const int thread_id = ty * blockDim.x + tx;
  for (int idx = thread_id; idx < ROWS * LDS / VEC_SIZE; idx += thread_size) {
    const int r = idx / LDS;
    const int c = idx % LDS * VEC_SIZE;
    const int64_t gr = row_st + r;
#pragma unroll
    for (int v = 0; v < VEC_SIZE; ++v) {
      const int64_t gc = col_st + c + v;
      dst[c * LDS + r] = (gr < M && gc < K) ? src[gr * K + gc] : bf16_from_float(0.f);
    }
  }
}

template <int ROWS, int LDS, int TN>
static __forceinline__ __device__ void load_b_shared(const bf16* __restrict__ src, bf16* dst, int N, int K,
                                                     int col_st) {
  const int ty = threadIdx.y;  // 0 ~ BM / TM
  const int tx = threadIdx.x;  // 0 ~ BN / TN
  const int row_st = blockIdx.x * ROWS;
  const int thread_size = blockDim.x * blockDim.y;
  const int thread_id = ty * blockDim.x + tx;
  for (int idx = thread_id; idx < ROWS * LDS; idx += thread_size) {
    const int r = idx / LDS;
    const int c = idx % LDS;
    const int64_t gr = row_st + r;
    const int64_t gc = col_st + c;
    dst[c * LDS + r] = (gr < N && gc < K) ? src[gr * K + gc] : bf16_from_float(0.f);
  }
}

template <int ROWS, int LDS, int TN, int VEC_SIZE = 4>
static __forceinline__ __device__ void load_b_shared_vec(const bf16* __restrict__ src, bf16* dst, int N, int K,
                                                         int col_st) {
  const int ty = threadIdx.y;  // 0 ~ BM / TM
  const int tx = threadIdx.x;  // 0 ~ BN / TN
  const int row_st = blockIdx.x * ROWS;
  const int thread_size = blockDim.x * blockDim.y;
  const int thread_id = ty * blockDim.x + tx;
  for (int idx = thread_id; idx < ROWS * LDS / VEC_SIZE; idx += thread_size) {
    const int r = idx / LDS;
    const int c = idx % LDS * VEC_SIZE;
    const int64_t gr = row_st + r;
    const int64_t gc = col_st + c;
#pragma unroll
    for (int v = 0; v < VEC_SIZE; ++v) {
      dst[c * LDS + r] = (gr < N && gc < K) ? src[gr * K + gc] : bf16_from_float(0.f);
    }
  }
}
__device__ __forceinline__ void store_bf16x4(bf16* __restrict__ C, const double4_32a& v, int64_t row, int64_t col,
                                             int64_t M, int64_t N) {
  if (row >= M || col >= N) {
    return;
  }

  bf16* dst = C + row * N + col;

  // Full Fragment + Aligned Fast Path
  if (col + 3 < N && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
    *reinterpret_cast<uint2*>(dst) = pack_double4_to_bf16x4(v);

    return;
  }

  // Scalar Fallback
  dst[0] = __double2bfloat16(v.x);

  if (col + 1 < N) {
    dst[1] = __double2bfloat16(v.y);
  }

  if (col + 2 < N) {
    dst[2] = __double2bfloat16(v.z);
  }

  if (col + 3 < N) {
    dst[3] = __double2bfloat16(v.w);
  }
}

template <int BN, int BM, int BK, int TN, int TM, int PAD = 1>
__global__ void dense_gemm_kernel_v3(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ C,
                                     int64_t M, int64_t N, int64_t K) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int col_st = blockIdx.x * BN + tx * TN;
  const int row_st = blockIdx.y * BM + ty * TM;

  __shared__ bf16 As[BK][BM];
  __shared__ bf16 Bs[BK][BN];

  double4_32a reg_A;
  double4_32a reg_B;
  double4_32a reg_C[4] = {};

  for (int k = 0; k < K; k += BK) {
    load_a_shared_vec<BM, BK, TM>(A, &As[0][0], M, K, k);
    load_b_shared_vec<BN, BK, TN>(B, &Bs[0][0], N, K, k);

    __syncthreads();

    for (int ik = 0; ik < BK; ++ik) {
      reg_A = unpack_bf16x4_to_double4(*reinterpret_cast<uint2*>(&As[ik][ty * TM]));
      reg_B = unpack_bf16x4_to_double4(*reinterpret_cast<uint2*>(&Bs[ik][tx * TM]));

      reg_C[0].x = __fma_rn(reg_A.x, reg_B.x, reg_C[0].x);
      reg_C[0].y = __fma_rn(reg_A.x, reg_B.y, reg_C[0].y);
      reg_C[0].z = __fma_rn(reg_A.x, reg_B.z, reg_C[0].z);
      reg_C[0].w = __fma_rn(reg_A.x, reg_B.w, reg_C[0].w);

      reg_C[1].x = __fma_rn(reg_A.y, reg_B.x, reg_C[1].x);
      reg_C[1].y = __fma_rn(reg_A.y, reg_B.y, reg_C[1].y);
      reg_C[1].z = __fma_rn(reg_A.y, reg_B.z, reg_C[1].z);
      reg_C[1].w = __fma_rn(reg_A.y, reg_B.w, reg_C[1].w);

      reg_C[2].x = __fma_rn(reg_A.z, reg_B.x, reg_C[2].x);
      reg_C[2].y = __fma_rn(reg_A.z, reg_B.y, reg_C[2].y);
      reg_C[2].z = __fma_rn(reg_A.z, reg_B.z, reg_C[2].z);
      reg_C[2].w = __fma_rn(reg_A.z, reg_B.w, reg_C[2].w);

      reg_C[3].x = __fma_rn(reg_A.w, reg_B.x, reg_C[3].x);
      reg_C[3].y = __fma_rn(reg_A.w, reg_B.y, reg_C[3].y);
      reg_C[3].z = __fma_rn(reg_A.w, reg_B.z, reg_C[3].z);
      reg_C[3].w = __fma_rn(reg_A.w, reg_B.w, reg_C[3].w);
    }

    __syncthreads();
  }

#pragma unroll
  for (int m = 0; m < TM; ++m) {
    store_bf16x4(C, reg_C[m], row_st + m, col_st, M, N);
  }
}

void launch_v3(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int64_t M, int64_t N, int64_t K,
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
    dense_gemm_kernel_v3<kBN, kBM, kBK, kTN, kTM, 4><<<grid, block, 0, stream>>>(A + m0 * K, B, C + m0 * N, rows, N, K);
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
  xpu::dense_gemm::launch_v3(A, B, C, M, N, K, nullptr);
}
#endif
