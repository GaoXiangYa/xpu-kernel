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

template <int ROWS, int LDS>
static __forceinline__ __device__ void load_shared(const bf16* __restrict__ src, bf16* dst, int64_t row_size,
                                                   int64_t col_size, int64_t row_st, int64_t col_st) {
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  const int64_t num_threads = (int64_t)blockDim.x * blockDim.y;
  const int64_t thread_id = (int64_t)ty * blockDim.x + tx;

  for (int idx = thread_id; idx < ROWS * LDS; idx += num_threads) {
    int r = idx / LDS;
    int c = idx % LDS;
    const int gr = row_st + r;
    const int gc = col_st + c;
    dst[r * LDS + c] = (gr < row_size && gc < col_size) ? src[gr * col_size + gc] : bf16_from_float(0.f);
  }
}

template <int ROWS, int LDS, int VEC_SIZE = 8>
static __forceinline__ __device__ void load_shared_vectorized(const bf16* __restrict__ src, bf16* dst, int64_t row_size,
                                                              int64_t col_size, int64_t row_st, int64_t col_st) {
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  static_assert(LDS % VEC_SIZE == 0, "LDS cannot mod VEC_SIZE");
  const int64_t vec_per_row = LDS / VEC_SIZE;
  const int64_t num_threads = blockDim.x * blockDim.y;
  const int64_t thread_id = (int64_t)ty * blockDim.x + tx;
  int64_t idx = thread_id;

  for (; idx < ROWS * vec_per_row; idx += num_threads) {
    int64_t r = idx / vec_per_row;
    int64_t c = idx % vec_per_row * VEC_SIZE;
    const int64_t gr = row_st + r;
    const int64_t gc = col_st + c;
    bf16* dst_ptr = dst + r * LDS + c;
    if (gr >= row_size || gc >= col_size) {
      *reinterpret_cast<uint4*>(dst_ptr) = make_uint4(0u, 0u, 0u, 0u);

      continue;
    }
    if (gc + VEC_SIZE <= col_size) {
      const bf16* src_ptr = src + gr * col_size + gc;

      if ((reinterpret_cast<uintptr_t>(src_ptr) & 0xF) == 0) {
        *reinterpret_cast<uint4*>(dst_ptr) = *reinterpret_cast<const uint4*>(src_ptr);
        continue;
      }
    }
#pragma unroll
    for (int v = 0; v < VEC_SIZE; ++v) {
      dst_ptr[v] = (gr < row_size && gc + v < col_size) ? src[gr * col_size + gc + v] : bf16_from_float(0.0f);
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

static __device__ __forceinline__ void broadcast_fma(const double reg_A, const double4_32a& reg_B, double4_32a& reg_C) {
  reg_C.x = __fma_rn(reg_A, reg_B.x, reg_C.x);
  reg_C.y = __fma_rn(reg_A, reg_B.y, reg_C.y);
  reg_C.z = __fma_rn(reg_A, reg_B.z, reg_C.z);
  reg_C.w = __fma_rn(reg_A, reg_B.w, reg_C.w);
}

static __device__ __forceinline__ void broadcast_fma_fp32(float a, const float4& b, float4& c) {
  c.x = __fmaf_rn(a, b.x, c.x);
  c.y = __fmaf_rn(a, b.y, c.y);
  c.z = __fmaf_rn(a, b.z, c.z);
  c.w = __fmaf_rn(a, b.w, c.w);
}

static __device__ __forceinline__ void accumulate_fp64(const float4& src, double4_32a& dst) {
  dst.x += static_cast<double>(src.x);
  dst.y += static_cast<double>(src.y);
  dst.z += static_cast<double>(src.z);
  dst.w += static_cast<double>(src.w);
}

template <int BN, int BM, int BK, int TN, int TM, int PAD = 1>
__global__ void dense_gemm_kernel_v3(const bf16* __restrict__ A, const bf16* __restrict__ B, bf16* __restrict__ C,
                                     int64_t M, int64_t N, int64_t K) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t col_st = (int64_t)blockIdx.x * BN + tx * TN;
  const int64_t row_st = (int64_t)blockIdx.y * BM + ty * TM;

  constexpr int LDS = BK + PAD;

  __shared__ __align__(16) bf16 As[BM][LDS];
  __shared__ __align__(16) bf16 Bs[BN][LDS];

  // double4_32a reg_A;
  // double4_32a reg_B;
  double4_32a reg_C[4] = {};

  for (int k = 0; k < K; k += BK) {
    load_shared_vectorized<BM, LDS>(A, &As[0][0], M, K, blockIdx.y * BM, k);
    load_shared_vectorized<BN, LDS>(B, &Bs[0][0], N, K, blockIdx.x * BN, k);

    __syncthreads();

    float4 partial_C[4] = {};

    for (int ik = 0; ik < BK; ++ik) {
      const float4 reg_A = make_float4(bf16_to_float(As[ty * TM + 0][ik]), bf16_to_float(As[ty * TM + 1][ik]),
                                       bf16_to_float(As[ty * TM + 2][ik]), bf16_to_float(As[ty * TM + 3][ik]));

      const float4 reg_B = make_float4(bf16_to_float(Bs[tx * TN + 0][ik]), bf16_to_float(Bs[tx * TN + 1][ik]),
                                       bf16_to_float(Bs[tx * TN + 2][ik]), bf16_to_float(Bs[tx * TN + 3][ik]));

      broadcast_fma_fp32(reg_A.x, reg_B, partial_C[0]);
      broadcast_fma_fp32(reg_A.y, reg_B, partial_C[1]);
      broadcast_fma_fp32(reg_A.z, reg_B, partial_C[2]);
      broadcast_fma_fp32(reg_A.w, reg_B, partial_C[3]);
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      accumulate_fp64(partial_C[m], reg_C[m]);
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
    dense_gemm_kernel_v3<kBN, kBM, kBK, kTN, kTM, 8><<<grid, block, 0, stream>>>(A + m0 * K, B, C + m0 * N, rows, N, K);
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
