// Self-contained submission skeleton for XPUOJ "Gelu and Mul".
//
// Copy this file to the judge as-is; all OJ-facing pieces live here:
//   * bf16 conversion helpers
//   * one __global__ kernel
//   * launch_v0 (grid/block configuration)
//   * extern "C" run_kernel entry point
//
// TODO:
//   1. Implement the exact erf GELU.
//   2. Map one output element to one thread, split input row [2 * hidden_size]
//      into x1 = input[row, col] and x2 = input[row, hidden_size + col].
//   3. Configure a 2D grid (columns x rows) and launch the kernel.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace xpu {
namespace gelu_mul {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

__host__ __device__ __forceinline__ bf16 bf16_from_float(float value) {
  return __float2bfloat16(value);
}

__host__ __device__ __forceinline__ float bf16_to_float(bf16 value) {
  return __bfloat162float(value);
}

__host__ __device__ __forceinline__ float4 bf16_to_float4(const bf162* src) {
  float2 f0 = __bfloat1622float2(src[0]);
  float2 f1 = __bfloat1622float2(src[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__host__ __device__ __forceinline__ void float4_to_bf16(float4 v, bf162* dst) {
  dst[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
  dst[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* src, __nv_bfloat162 dst[4]) {
  uint4 raw = *reinterpret_cast<const uint4*>(src);

  dst[0] = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
  dst[1] = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
  dst[2] = *reinterpret_cast<__nv_bfloat162*>(&raw.z);
  dst[3] = *reinterpret_cast<__nv_bfloat162*>(&raw.w);
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* dst, const __nv_bfloat162 src[4]) {
  uint4 raw;
  raw.x = *reinterpret_cast<const uint*>(&src[0]);
  raw.y = *reinterpret_cast<const uint*>(&src[1]);
  raw.z = *reinterpret_cast<const uint*>(&src[2]);
  raw.w = *reinterpret_cast<const uint*>(&src[3]);
  *reinterpret_cast<uint4*>(dst) = raw;
}

// TODO: return 0.5 * x * (1 + erf(x / sqrt(2))).
__device__ __forceinline__ float gelu_exact(float x) {
  constexpr float kInvSqrt2 = 0.707106781186;
  return 0.5 * x * (1 + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float2 gelu2_exact(float2 v) {
  constexpr float kInvSqrt2 = 0.707106781186;
  return make_float2(0.5 * v.x * (1 + erff(v.x * kInvSqrt2)), 0.5 * v.y * (1 + erff(v.y * kInvSqrt2)));
}

__device__ __forceinline__ float4 gelu4_exact(float4 v) {
  constexpr float kInvSqrt2 = 0.707106781186;
  return make_float4(0.5 * v.x * (1 + erff(v.x * kInvSqrt2)), 0.5 * v.y * (1 + erff(v.y * kInvSqrt2)),
                     0.5 * v.z * (1 + erff(v.z * kInvSqrt2)), 0.5 * v.w * (1 + erff(v.w * kInvSqrt2)));
}

static __global__ void gelu_mul_kernel_normal(const bf16* __restrict__ input, bf16* __restrict__ out,
                                              long hidden_size) {
  // TODO: compute one output element per thread.
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (col < hidden_size) {
    const int input_base = (row << 1) * hidden_size + col;
    float gelu = gelu_exact(bf16_to_float(input[input_base]));
    float gate = bf16_to_float(input[input_base + hidden_size]);
    out[row * hidden_size + col] = bf16_from_float(gelu * gate);
  }
}

static __global__ void gelu_mul_kernel_bf16x8(const bf16* __restrict__ input, bf16* __restrict__ out,
                                              long hidden_size) {
  // TODO: compute one output element per thread.
  const int64_t row = blockIdx.y;
  const int64_t col = blockIdx.x * (blockDim.x << 3) + (threadIdx.x << 3);

  bf162 input_v[4];
  bf162 gate_v[4];
  bf162 output_v[4];

  if (col + 7 < hidden_size) {
    const int64_t input_base = (row << 1) * hidden_size + col;
    load_bf16x8(input + input_base, input_v);
    load_bf16x8(input + input_base + hidden_size, gate_v);

    const float4 v0 = bf16_to_float4(input_v);
    const float4 v1 = bf16_to_float4(input_v + 2);
    const float4 gelu_v0 = gelu4_exact(v0);
    const float4 gelu_v1 = gelu4_exact(v1);

    const float4 gate_v0 = bf16_to_float4(gate_v);
    const float4 gate_v1 = bf16_to_float4(gate_v + 2);

    float4 ret =
        make_float4(gelu_v0.x * gate_v0.x, gelu_v0.y * gate_v0.y, gelu_v0.z * gate_v0.z, gelu_v0.w * gate_v0.w);
    float4 ret1 =
        make_float4(gelu_v1.x * gate_v1.x, gelu_v1.y * gate_v1.y, gelu_v1.z * gate_v1.z, gelu_v1.w * gate_v1.w);
    float4_to_bf16(ret, output_v);
    float4_to_bf16(ret1, output_v + 2);
    store_bf16x8(out + row * hidden_size + col, output_v);
  }
}

static __global__ void gelu_mul_kernel_bf16x2(const bf16* __restrict__ input, bf16* __restrict__ out,
                                              long hidden_size) {
  // TODO: compute one output element per thread.
  const int row = blockIdx.y;
  const int col = blockIdx.x * (blockDim.x << 1) + (threadIdx.x << 1);

  if (col + 1 < hidden_size) {
    const int input_base = (row << 1) * hidden_size + col;
    const float2 v = __bfloat1622float2(*reinterpret_cast<const bf162*>(input + input_base));
    const float2 gelu2 = gelu2_exact(v);
    const float2 gate2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(input + input_base + hidden_size));
    float2 ret = make_float2(gelu2.x * gate2.x, gelu2.y * gate2.y);
    bf162 bf_ret = __float22bfloat162_rn(ret);
    __stwb(reinterpret_cast<bf162*>(out + row * hidden_size + col), bf_ret);
  }
}

void launch_v2(const __nv_bfloat16* input, __nv_bfloat16* out, long batch_size, long hidden_size, cudaStream_t stream) {
  if (batch_size <= 0 || hidden_size <= 0) {
    return;
  }

  // TODO: choose block size, build a 2D grid (columns x rows), then launch:
  if (hidden_size % 8 == 0) {
    constexpr int kBlockSize = 512;
    const int block_x = (hidden_size + 8 * kBlockSize - 1) / (8 * kBlockSize);
    const int block_y = batch_size;
    dim3 grid(block_x, block_y);

    gelu_mul_kernel_bf16x8<<<grid, kBlockSize, 0, stream>>>(input, out, hidden_size);

  } else if (hidden_size % 2 == 0) {
    constexpr int kBlockSize = 512;
    const int block_x = (hidden_size + 2 * kBlockSize - 1) / (2 * kBlockSize);
    const int block_y = batch_size;
    dim3 grid(block_x, block_y);

    gelu_mul_kernel_bf16x2<<<grid, kBlockSize, 0, stream>>>(input, out, hidden_size);
  } else {
    constexpr int kBlockSize = 512;
    const int block_x = (hidden_size + kBlockSize - 1) / kBlockSize;
    const int block_y = batch_size;
    dim3 grid(block_x, block_y);

    gelu_mul_kernel_normal<<<grid, kBlockSize, 0, stream>>>(input, out, hidden_size);
  }
}

}  // namespace gelu_mul
}  // namespace xpu

// XPUOJ entry point. Must stay a C symbol with exactly this signature.
//
// For local multi-version builds CMake defines XPU_DISABLE_OJ_ENTRY on every
// version file except v0, so only one run_kernel is linked. When this file is
// submitted to XPUOJ standalone, the macro is not defined and the entry point
// is included.
#ifndef XPU_DISABLE_OJ_ENTRY
extern "C" void run_kernel(const __nv_bfloat16* input, __nv_bfloat16* out, long batch_size, long hidden_size) {
  xpu::gelu_mul::launch_v2(input, out, batch_size, hidden_size, nullptr);
}
#endif