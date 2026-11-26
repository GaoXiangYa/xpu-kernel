#include "dense_gemm/dense_gemm.cuh"

#include "common/bf16.cuh"
#include "common/cuda_check.cuh"
#include "common/cuda_test.h"
#include "common/device_buffer.cuh"
#include "common/test_utils.cuh"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

struct Shape {
  int64_t m;
  int64_t n;
  int64_t k;
};

// Small correctness shapes plus a few cheap edge cases.
constexpr Shape kShapes[] = {
    {1, 1, 1},    {2, 2, 3},      {7, 5, 9},    {64, 64, 64},  {128, 96, 53}, {1, 128, 64},
    {128, 1, 64}, {32, 32, 1024}, {2, 2, 5120}, {70000, 1, 1}, {1, 18176, 1},
};

// Official XPUOJ test shapes. A full CPU reference would be too expensive
// (case 1 alone is ~73G MACs), so OfficialShapesSampled checks sampled C
// elements and scans all outputs for untouched/NaN values.
constexpr Shape kOfficialShapes[] = {
    {6400, 6400, 1792}, {20480, 2048, 3072}, {1792, 18176, 2816}, {9248, 6176, 1248}, {113408, 128, 5120},
};

// bf16 output with fp32 accumulation. These tolerances are intentionally
// bf16-sized: larger K sums still have a small relative error.
constexpr double kRtol = 1e-2;
constexpr double kAtol = 1e-2;

class DenseGemmTest : public xpu::test::CudaTest {};

std::size_t a_elements(const Shape& shape) {
  return static_cast<std::size_t>(shape.m) * static_cast<std::size_t>(shape.k);
}

std::size_t b_elements(const Shape& shape) {
  return static_cast<std::size_t>(shape.n) * static_cast<std::size_t>(shape.k);
}

std::size_t c_elements(const Shape& shape) {
  return static_cast<std::size_t>(shape.m) * static_cast<std::size_t>(shape.n);
}

bool unchanged(const std::vector<xpu::bf16>& before, const std::vector<xpu::bf16>& after) {
  return before.size() == after.size() &&
         std::memcmp(before.data(), after.data(), before.size() * sizeof(xpu::bf16)) == 0;
}

xpu::bf16 pattern_value(std::size_t index, std::uint32_t salt) {
  std::uint32_t x = static_cast<std::uint32_t>(index) * 2654435761u + salt;
  x ^= x >> 16;
  x *= 2246822519u;
  x ^= x >> 13;
  return xpu::bf16_from_float(static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f);
}

std::vector<xpu::bf16> make_pattern_vector(std::size_t count, std::uint32_t salt) {
  std::vector<xpu::bf16> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = pattern_value(i, salt);
  }
  return values;
}

// CPU-only sanity check for the reference implementation. Keeping this test
// independent of CUDA means it runs even on machines without a GPU.
TEST(DenseGemmReference, KnownValues) {
  // A: (2, 3), B: (2, 3), C = A @ B^T: (2, 2)
  const float a_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const float b_values[] = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  const float expected[] = {50.0f, 68.0f, 122.0f, 167.0f};

  std::vector<xpu::bf16> a(6);
  std::vector<xpu::bf16> b(6);
  std::vector<xpu::bf16> c(4);
  for (std::size_t i = 0; i < 6; ++i) {
    a[i] = xpu::bf16_from_float(a_values[i]);
    b[i] = xpu::bf16_from_float(b_values[i]);
  }

  xpu::dense_gemm::reference(a.data(), b.data(), c.data(), 2, 2, 3);

  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(xpu::bf16_to_float(c[i]), expected[i], 1e-3f) << "index=" << i;
  }
}

// Empty dimensions are a no-op. This does not need a GPU because the launcher
// must return before touching the device.
TEST(DenseGemm, NonPositiveSizeIsNoOp) {
  for (const auto& variant : xpu::dense_gemm::kVariants) {
    SCOPED_TRACE(::testing::Message() << "variant=" << variant.name);
    EXPECT_NO_THROW(variant.launch(nullptr, nullptr, nullptr, 0, 0, 0, nullptr));
    EXPECT_NO_THROW(variant.launch(nullptr, nullptr, nullptr, -1, -1, -1, nullptr));
  }

  EXPECT_NO_THROW(run_kernel(nullptr, nullptr, nullptr, 0, 0, 0));
  EXPECT_NO_THROW(run_kernel(nullptr, nullptr, nullptr, -1, -1, -1));
}

TEST_F(DenseGemmTest, AllVersionsMatchReference) {
  for (const Shape& shape : kShapes) {
    SCOPED_TRACE(::testing::Message() << "M=" << shape.m << ", N=" << shape.n << ", K=" << shape.k);

    const auto h_A = xpu::test::make_random_vector<xpu::bf16>(
        a_elements(shape), 0x9E3779B9u ^ static_cast<std::uint32_t>(shape.m * 131 + shape.n * 17 + shape.k), -1.0, 1.0);
    const auto h_B = xpu::test::make_random_vector<xpu::bf16>(
        b_elements(shape), 0x85EBCA6Bu ^ static_cast<std::uint32_t>(shape.m * 7 + shape.n * 191 + shape.k), -1.0, 1.0);

    std::vector<xpu::bf16> h_expected(c_elements(shape));
    xpu::dense_gemm::reference(h_A.data(), h_B.data(), h_expected.data(), shape.m, shape.n, shape.k);

    const auto d_A = xpu::make_device_buffer(h_A);
    const auto d_B = xpu::make_device_buffer(h_B);
    xpu::DeviceBuffer<xpu::bf16> d_C(c_elements(shape));

    for (const auto& variant : xpu::dense_gemm::kVariants) {
      SCOPED_TRACE(::testing::Message() << "variant=" << variant.name);

      // Poison the output so an implementation that skips elements fails.
      const std::vector<xpu::bf16> poisoned(c_elements(shape),
                                            xpu::bf16_from_float(std::numeric_limits<float>::quiet_NaN()));
      d_C.copy_from_host(poisoned);

      const auto h_A_before = h_A;
      const auto h_B_before = h_B;

      ASSERT_NO_THROW(variant.launch(d_A.data(), d_B.data(), d_C.data(), shape.m, shape.n, shape.k, nullptr))
          << "kernel launch failed";
      ASSERT_NO_THROW(XPU_CUDA_SYNC_CHECK()) << "kernel execution failed";

      const auto h_C = d_C.to_host();
      const auto result = xpu::test::compare_arrays(h_C.data(), h_expected.data(), h_C.size(), kRtol, kAtol);

      EXPECT_TRUE(result.passed) << result.num_mismatches << "/" << h_C.size() << " elements mismatch, first at index "
                                 << result.first_mismatch << ": actual=" << result.actual_at_first_mismatch
                                 << ", expected=" << result.expected_at_first_mismatch
                                 << ", max_abs=" << result.max_abs_error;

      // The OJ contract says A and B must not be modified.
      const auto h_A_after = d_A.to_host();
      const auto h_B_after = d_B.to_host();
      EXPECT_TRUE(unchanged(h_A_before, h_A_after)) << "kernel modified A";
      EXPECT_TRUE(unchanged(h_B_before, h_B_after)) << "kernel modified B";
    }
  }
}

// Official XPUOJ dimensions. This intentionally uses sampled reference values
// instead of a full O(M*N*K) CPU reference; every output element is still
// checked for untouched/NaN values.
TEST_F(DenseGemmTest, OfficialShapesSampled) {
  constexpr std::size_t kSamples = 256;

  for (const Shape& shape : kOfficialShapes) {
    SCOPED_TRACE(::testing::Message() << "M=" << shape.m << ", N=" << shape.n << ", K=" << shape.k);

    const auto h_A = make_pattern_vector(a_elements(shape), 0x1234u);
    const auto h_B = make_pattern_vector(b_elements(shape), 0x5678u);

    const auto d_A = xpu::make_device_buffer(h_A);
    const auto d_B = xpu::make_device_buffer(h_B);
    xpu::DeviceBuffer<xpu::bf16> d_C(c_elements(shape));

    for (const auto& variant : xpu::dense_gemm::kVariants) {
      SCOPED_TRACE(::testing::Message() << "variant=" << variant.name);

      const std::vector<xpu::bf16> poisoned(c_elements(shape),
                                            xpu::bf16_from_float(std::numeric_limits<float>::quiet_NaN()));
      d_C.copy_from_host(poisoned);

      ASSERT_NO_THROW(variant.launch(d_A.data(), d_B.data(), d_C.data(), shape.m, shape.n, shape.k, nullptr))
          << "kernel launch failed";
      ASSERT_NO_THROW(XPU_CUDA_SYNC_CHECK()) << "kernel execution failed";

      const auto h_C = d_C.to_host();

      std::size_t nonfinite_count = 0;
      for (const auto& value : h_C) {
        if (!std::isfinite(xpu::bf16_to_float(value))) {
          ++nonfinite_count;
        }
      }
      EXPECT_EQ(nonfinite_count, 0u) << "output contains untouched/NaN/Inf elements";

      std::mt19937 generator(0xC0FFEEu ^ static_cast<std::uint32_t>(shape.k));
      std::uniform_int_distribution<int64_t> row_dist(0, shape.m - 1);
      std::uniform_int_distribution<int64_t> col_dist(0, shape.n - 1);

      for (std::size_t sample = 0; sample < kSamples; ++sample) {
        int64_t row = row_dist(generator);
        int64_t col = col_dist(generator);
        if (sample == 0) {
          row = 0;
          col = 0;
        } else if (sample == 1) {
          row = shape.m - 1;
          col = shape.n - 1;
        } else if (sample == 2) {
          row = 0;
          col = shape.n - 1;
        } else if (sample == 3) {
          row = shape.m - 1;
          col = 0;
        }

        double acc = 0.0;
        for (int64_t k = 0; k < shape.k; ++k) {
          acc += static_cast<double>(xpu::bf16_to_float(h_A[row * shape.k + k])) *
                 static_cast<double>(xpu::bf16_to_float(h_B[col * shape.k + k]));
        }
        const float expected = xpu::bf16_to_float(xpu::bf16_from_float(static_cast<float>(acc)));
        const float actual = xpu::bf16_to_float(h_C[row * shape.n + col]);
        const double tolerance = kAtol + kRtol * std::fabs(static_cast<double>(expected));
        EXPECT_NEAR(actual, expected, tolerance) << "sample row=" << row << ", col=" << col;
      }
    }
  }
}

// Verify the exact XPUOJ entry point, not just the internal launch function.
TEST_F(DenseGemmTest, RunKernelEntryPointMatchesReference) {
  constexpr Shape shape{17, 13, 19};

  const auto h_A = xpu::test::make_random_vector<xpu::bf16>(a_elements(shape), 0x12345678u, -1.0, 1.0);
  const auto h_B = xpu::test::make_random_vector<xpu::bf16>(b_elements(shape), 0x87654321u, -1.0, 1.0);
  std::vector<xpu::bf16> h_expected(c_elements(shape));
  xpu::dense_gemm::reference(h_A.data(), h_B.data(), h_expected.data(), shape.m, shape.n, shape.k);

  const auto d_A = xpu::make_device_buffer(h_A);
  const auto d_B = xpu::make_device_buffer(h_B);
  xpu::DeviceBuffer<xpu::bf16> d_C(c_elements(shape));
  const std::vector<xpu::bf16> poisoned(c_elements(shape),
                                        xpu::bf16_from_float(std::numeric_limits<float>::quiet_NaN()));
  d_C.copy_from_host(poisoned);

  ASSERT_NO_THROW(run_kernel(d_A.data(), d_B.data(), d_C.data(), shape.m, shape.n, shape.k))
      << "run_kernel launch failed";
  ASSERT_NO_THROW(XPU_CUDA_SYNC_CHECK()) << "run_kernel execution failed";

  const auto h_C = d_C.to_host();
  const auto result = xpu::test::compare_arrays(h_C.data(), h_expected.data(), h_C.size(), kRtol, kAtol);
  EXPECT_TRUE(result.passed) << result.num_mismatches << "/" << h_C.size() << " elements mismatch, first at index "
                             << result.first_mismatch << ": actual=" << result.actual_at_first_mismatch
                             << ", expected=" << result.expected_at_first_mismatch
                             << ", max_abs=" << result.max_abs_error;
}

}  // namespace
