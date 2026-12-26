#include "elementwise.cuh"
#include "tiny_llm/cuda_utils.h"
#include "transpose_weights.cuh"
#include "w8a16_matmul.cuh"
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <random>

// 对已有 [N,K] 标准转置布局施加列内置换（out[n*K+pos(r)] = in[n*K+r]）
static std::vector<int8_t> permuteTransposedCols(const std::vector<int8_t> &weight_t, int N,
                                                 int K) {
    std::vector<int8_t> out(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const size_t r = static_cast<size_t>(k);
            const size_t pos = (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
            out[static_cast<size_t>(n) * K + pos] = weight_t[static_cast<size_t>(n) * K + k];
        }
    return out;
}

// host 端列内置换布局构造（与 transpose_int8_permuted 同一置换定义）
static std::vector<int8_t> permuteWeightT(const std::vector<int8_t> &weight, int N, int K) {
    std::vector<int8_t> out(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const size_t r = static_cast<size_t>(k);
            const size_t pos = (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
            out[static_cast<size_t>(n) * K + pos] = weight[static_cast<size_t>(k) * N + n];
        }
    return out;
}

// host 端 activation lane 置换（与 transpose_int8_permuted 的列内 pos 相同）：
// out[m*K+pos(k)] = in[m*K+k]，纯布局复制，供 lane-input bitwise 测试对照。
static std::vector<half> permuteInputLaneRows(const std::vector<half> &input, int M, int K) {
    std::vector<half> out(input.size());
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) {
            const size_t r = static_cast<size_t>(k);
            const size_t pos = (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
            out[static_cast<size_t>(m) * K + pos] = input[static_cast<size_t>(m) * K + k];
        }
    return out;
}

// host 端 256-k pair-wide activation 置换：out[m*K+pos(k)] = in[m*K+k]，
// pos 低位为 lane*8 + group_parity*4 + j。纯布局复制，供 pairinput bitwise 测试对照。
static std::vector<half> permuteInputPairRows(const std::vector<half> &input, int M, int K) {
    std::vector<half> out(input.size());
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) {
            const size_t r = static_cast<size_t>(k);
            const size_t pos = (r & ~static_cast<size_t>(255)) | ((r & 31) << 3) |
                               (((r >> 7) & 1) << 2) | ((r >> 5) & 3);
            out[static_cast<size_t>(m) * K + pos] = input[static_cast<size_t>(m) * K + k];
        }
    return out;
}

// #include <rapidcheck.h>
// NOTE: rapidcheck/gtest is disabled in .cu tests due to GCC 11/12 + nvcc
// std::function compatibility issues during CI builds.
// #include <rapidcheck/gtest.h>
#include <vector>

using namespace tiny_llm;
using namespace tiny_llm::kernels;

// Helper to check if CUDA device is available
static bool hasCudaDevice() {
    static bool checked = false;
    static bool has_device = false;
    if (!checked) {
        int         device_count = 0;
        cudaError_t err = cudaGetDeviceCount(&device_count);
        has_device = (err == cudaSuccess && device_count > 0);
        checked = true;
    }
    return has_device;
}

// Helper class for GPU test fixtures
class W8A16MatMulTest : public ::testing::Test {
  protected:
    void SetUp() override {
        int         device_count = 0;
        cudaError_t err = cudaGetDeviceCount(&device_count);
        if (err != cudaSuccess || device_count == 0) {
            GTEST_SKIP() << "No CUDA device available";
        }
        cudaSetDevice(0);
    }

    void TearDown() override { cudaDeviceSynchronize(); }

    // Generate random FP16 matrix
    static std::vector<half> randomFP16(int rows, int cols, float scale = 1.0f) {
        std::vector<half>                     data(rows * cols);
        std::mt19937                          gen(42);
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (auto &v : data) {
            v = __float2half(dist(gen));
        }
        return data;
    }

    // Generate random INT8 weights
    static std::vector<int8_t> randomINT8(int rows, int cols) {
        std::vector<int8_t>                data(rows * cols);
        std::mt19937                       gen(123);
        std::uniform_int_distribution<int> dist(-127, 127);
        for (auto &v : data) {
            v = static_cast<int8_t>(dist(gen));
        }
        return data;
    }

    // Generate random scales
    static std::vector<half> randomScales(int num_groups, int cols) {
        std::vector<half>                     data(num_groups * cols);
        std::mt19937                          gen(456);
        std::uniform_real_distribution<float> dist(0.001f, 0.1f);
        for (auto &v : data) {
            v = __float2half(dist(gen));
        }
        return data;
    }

    // Compute relative error
    float computeRelativeError(const std::vector<half> &a, const std::vector<half> &b) {
        float max_diff = 0.0f;
        float max_val = 0.0f;

        for (size_t i = 0; i < a.size(); ++i) {
            float va = __half2float(a[i]);
            float vb = __half2float(b[i]);
            max_diff = std::max(max_diff, std::abs(va - vb));
            max_val = std::max(max_val, std::max(std::abs(va), std::abs(vb)));
        }

        return max_val > 0 ? max_diff / max_val : 0.0f;
    }
};

// Unit tests
TEST_F(W8A16MatMulTest, SmallMatrixCorrectness) {
    int M = 4, N = 8, K = 16;
    int group_size = 8;
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    // Allocate device memory
    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);
    DeviceBuffer<half>   d_weight_fp16(K * N);
    DeviceBuffer<half>   d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    // Run W8A16 kernel
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                 group_size);

    // Dequantize and run FP16 reference
    dequantize_weights(d_weight.data(), d_scales.data(), d_weight_fp16.data(), K, N, group_size);
    fp16_matmul_reference(d_input.data(), d_weight_fp16.data(), d_output_ref.data(), M, N, K);

    cudaDeviceSynchronize();

    // Copy results back
    std::vector<half> output(M * N);
    std::vector<half> output_ref(M * N);
    d_output.copyToHost(output.data(), M * N);
    d_output_ref.copyToHost(output_ref.data(), M * N);
    cudaDeviceSynchronize();

    // Check relative error
    float rel_error = computeRelativeError(output, output_ref);
    EXPECT_LT(rel_error, 0.01f) << "Relative error too high: " << rel_error;
}

TEST_F(W8A16MatMulTest, EdgeCaseM1) {
    int M = 1, N = 64, K = 128;
    int group_size = 32;
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    EXPECT_NO_THROW({
        w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                     group_size);
        cudaDeviceSynchronize();
    });
}

TEST_F(W8A16MatMulTest, EdgeCaseN1) {
    int M = 64, N = 1, K = 128;
    int group_size = 32;
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    EXPECT_NO_THROW({
        w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                     group_size);
        cudaDeviceSynchronize();
    });
}

TEST_F(W8A16MatMulTest, NonAlignedDimensions) {
    int M = 17, N = 33, K = 65;
    int group_size = 32;
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);
    DeviceBuffer<half>   d_weight_fp16(K * N);
    DeviceBuffer<half>   d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                 group_size);

    dequantize_weights(d_weight.data(), d_scales.data(), d_weight_fp16.data(), K, N, group_size);
    fp16_matmul_reference(d_input.data(), d_weight_fp16.data(), d_output_ref.data(), M, N, K);

    cudaDeviceSynchronize();

    std::vector<half> output(M * N);
    std::vector<half> output_ref(M * N);
    d_output.copyToHost(output.data(), M * N);
    d_output_ref.copyToHost(output_ref.data(), M * N);
    cudaDeviceSynchronize();

    float rel_error = computeRelativeError(output, output_ref);
    EXPECT_LT(rel_error, 0.01f);
}

#if 0
// Property-based tests
// Feature: tiny-llm-inference-engine, Property 1: W8A16 MatMul Numerical
// Accuracy Validates: Requirements 2.5, 2.6
// NOTE: Disabled in CUDA translation units due to GCC 11/12 + nvcc
// compatibility issues with rapidcheck's GTest integration.

class W8A16PropertyTest : public W8A16MatMulTest {
  protected:
    void SetUp() override {
        if (hasCudaDevice()) {
            cudaSetDevice(0);
        }
    }

    void TearDown() override {
        if (hasCudaDevice()) {
            cudaDeviceSynchronize();
        }
    }
};

RC_GTEST_FIXTURE_PROP(W8A16PropertyTest, NumericalAccuracyProperty,
                      (int m_raw, int n_raw, int k_raw)) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    // Constrain dimensions to reasonable ranges
    int M = 1 + (std::abs(m_raw) % 128);
    int N = 8 + (std::abs(n_raw) % 256);
    int K = 32 + (std::abs(k_raw) % 512);
    int group_size = 32;
    int num_groups = (K + group_size - 1) / group_size;

    // Generate random data
    auto input = randomFP16(M, K, 0.5f);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    // Allocate device memory
    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);
    DeviceBuffer<half>   d_weight_fp16(K * N);
    DeviceBuffer<half>   d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    // Run W8A16 kernel
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                 group_size);

    // Dequantize and run FP16 reference
    dequantize_weights(d_weight.data(), d_scales.data(), d_weight_fp16.data(), K, N, group_size);
    fp16_matmul_reference(d_input.data(), d_weight_fp16.data(), d_output_ref.data(), M, N, K);

    cudaDeviceSynchronize();

    // Copy results back
    std::vector<half> output(M * N);
    std::vector<half> output_ref(M * N);
    d_output.copyToHost(output.data(), M * N);
    d_output_ref.copyToHost(output_ref.data(), M * N);
    cudaDeviceSynchronize();

    // Property: relative error should be < 1%
    float rel_error = computeRelativeError(output, output_ref);
    RC_ASSERT(rel_error < 0.01f);
}

RC_GTEST_FIXTURE_PROP(W8A16PropertyTest, DifferentGroupSizes,
                      (int m_raw, int n_raw, int k_raw, int gs_raw)) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    int M = 1 + (std::abs(m_raw) % 64);
    int N = 8 + (std::abs(n_raw) % 128);
    int K = 64 + (std::abs(k_raw) % 256);

    // Test different group sizes: 32, 64, 128
    int group_sizes[] = {32, 64, 128};
    int group_size = group_sizes[std::abs(gs_raw) % 3];
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K, 0.5f);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);
    DeviceBuffer<half>   d_weight_fp16(K * N);
    DeviceBuffer<half>   d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                 group_size);

    dequantize_weights(d_weight.data(), d_scales.data(), d_weight_fp16.data(), K, N, group_size);
    fp16_matmul_reference(d_input.data(), d_weight_fp16.data(), d_output_ref.data(), M, N, K);

    cudaDeviceSynchronize();

    std::vector<half> output(M * N);
    std::vector<half> output_ref(M * N);
    d_output.copyToHost(output.data(), M * N);
    d_output_ref.copyToHost(output_ref.data(), M * N);
    cudaDeviceSynchronize();

    float rel_error = computeRelativeError(output, output_ref);
    RC_ASSERT(rel_error < 0.01f);
}
#endif

// 大矩阵（M*N >= 4096）走 tiled kernel 分支；小矩阵测试只覆盖 reference。
// 真实模型（1×896×896、group 128）必须与 reference 差分对齐。
TEST_F(W8A16MatMulTest, LargeMatrixTiledMatchesReference) {
    int M = 1, N = 896, K = 896;
    int group_size = 128;
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_output(M * N);
    DeviceBuffer<half>   d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    // tiled 分支（M*N = 896 >= 4096）
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_output.data(), M, N, K,
                 group_size);
    // reference 分支
    w8a16_matmul_reference(d_input.data(), d_weight.data(), d_scales.data(), d_output_ref.data(), M,
                           N, K, group_size);
    cudaDeviceSynchronize();

    std::vector<half> out(M * N);
    std::vector<half> out_ref(M * N);
    d_output.copyToHost(out.data(), M * N);
    d_output_ref.copyToHost(out_ref.data(), M * N);
    cudaDeviceSynchronize();

    for (int i = 0; i < M * N; ++i) {
        float a = __half2float(out[i]);
        float b = __half2float(out_ref[i]);
        EXPECT_NEAR(a, b, std::max(1e-2f, std::abs(b) * 1e-2f))
            << "mismatch at " << i << ": tiled=" << a << " ref=" << b;
    }
}

// fp16_matmul 的 M==1 decode 快速路径：与 GPU reference 及 CPU float 参考对齐。
// lm_head 形状 [1, hidden] @ [hidden, vocab]，N 可能很大（Qwen2.5 为 151936）。
TEST_F(W8A16MatMulTest, Fp16MatmulM1MatchesReference) {
    int M = 1, K = 128, N = 1024;

    auto input = randomFP16(M, K);
    auto weight = randomFP16(K, N);

    DeviceBuffer<half> d_input(M * K);
    DeviceBuffer<half> d_weight(K * N);
    DeviceBuffer<half> d_output(M * N);
    DeviceBuffer<half> d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);

    // M==1 走 warp-per-column 快速路径
    fp16_matmul(d_input.data(), d_weight.data(), d_output.data(), M, N, K);
    // reference kernel（测试基准）
    fp16_matmul_reference(d_input.data(), d_weight.data(), d_output_ref.data(), M, N, K);
    cudaDeviceSynchronize();

    std::vector<half> out(M * N);
    std::vector<half> out_ref(M * N);
    d_output.copyToHost(out.data(), M * N);
    d_output_ref.copyToHost(out_ref.data(), M * N);
    cudaDeviceSynchronize();

    // CPU float 参考（float 累加后转 half），与 GPU 快速路径逐元素比较
    for (int col = 0; col < N; ++col) {
        float cpu_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            cpu_sum += __half2float(input[k]) * __half2float(weight[k * N + col]);
        }
        EXPECT_NEAR(__half2float(out[col]), cpu_sum, 1e-1f)
            << "fast path mismatch vs CPU at col " << col;
        EXPECT_NEAR(__half2float(out[col]), __half2float(out_ref[col]), 1e-1f)
            << "fast path mismatch vs gpu reference at col " << col;
    }
}

// fp16_matmul 的 M>1 路径必须回退到 reference 并保持正确。
TEST_F(W8A16MatMulTest, Fp16MatmulM4FallsBackToReference) {
    int M = 4, K = 128, N = 256;

    auto input = randomFP16(M, K);
    auto weight = randomFP16(K, N);

    DeviceBuffer<half> d_input(M * K);
    DeviceBuffer<half> d_weight(K * N);
    DeviceBuffer<half> d_output(M * N);
    DeviceBuffer<half> d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);

    fp16_matmul(d_input.data(), d_weight.data(), d_output.data(), M, N, K);
    fp16_matmul_reference(d_input.data(), d_weight.data(), d_output_ref.data(), M, N, K);
    cudaDeviceSynchronize();

    std::vector<half> out(M * N);
    std::vector<half> out_ref(M * N);
    d_output.copyToHost(out.data(), M * N);
    d_output_ref.copyToHost(out_ref.data(), M * N);
    cudaDeviceSynchronize();

    float rel_error = computeRelativeError(out, out_ref);
    EXPECT_LT(rel_error, 0.01f) << "M>1 fp16_matmul diverged from reference";
}

TEST_F(W8A16MatMulTest, Fp16MatmulTransposedM4MatchesReference) {
    int M = 4, K = 128, N = 1024;

    auto              input = randomFP16(M, K);
    auto              weight = randomFP16(K, N);
    std::vector<half> weight_t(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            weight_t[static_cast<size_t>(n) * K + k] = weight[static_cast<size_t>(k) * N + n];
        }
    }

    DeviceBuffer<half> d_input(M * K);
    DeviceBuffer<half> d_weight(K * N);
    DeviceBuffer<half> d_weight_t(N * K);
    DeviceBuffer<half> d_output(M * N);
    DeviceBuffer<half> d_output_ref(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);

    fp16_matmul(d_input.data(), d_weight.data(), d_weight_t.data(), d_output.data(), M, N, K);
    fp16_matmul_reference(d_input.data(), d_weight.data(), d_output_ref.data(), M, N, K);
    cudaDeviceSynchronize();

    std::vector<half> out(M * N);
    std::vector<half> out_ref(M * N);
    d_output.copyToHost(out.data(), M * N);
    d_output_ref.copyToHost(out_ref.data(), M * N);
    cudaDeviceSynchronize();

    float rel_error = computeRelativeError(out, out_ref);
    EXPECT_LT(rel_error, 0.01f) << "transposed M>1 fp16_matmul diverged from reference";
}

// ─────────────────────────────────────────────────────────────────
// 任务 C1：转置权重 M==1 快路径
// ─────────────────────────────────────────────────────────────────

// 对单个 (N, K, group_size) 形状做转置快路径 vs 旧 m1 kernel vs CPU 参考的差分。
static void expectTransposedW8A16Matches(int N, int K, int group_size) {
    int M = 1;
    int num_groups = (K + group_size - 1) / group_size;

    // 本地随机数据（与 fixture 生成逻辑一致，避免依赖 fixture 的 protected 访问）
    std::mt19937                          gen_in(42);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(M * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));

    std::mt19937                       gen_w(123);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
    for (auto &v : weight)
        v = static_cast<int8_t>(dist_w(gen_w));

    std::mt19937                          gen_s(456);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
    std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
    for (auto &v : scales)
        v = __float2half(dist_s(gen_s));

    // 构造转置布局 [N, K] / [N, scale_rows]（host 端转置）
    std::vector<int8_t> weight_t(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            weight_t[static_cast<size_t>(n) * K + k] = weight[static_cast<size_t>(k) * N + n];
    std::vector<half> scales_t(static_cast<size_t>(N) * num_groups);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups; ++g)
            scales_t[static_cast<size_t>(n) * num_groups + g] =
                scales[static_cast<size_t>(g) * N + n];

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<int8_t> d_weight_t(N * K);
    DeviceBuffer<half>   d_scales_t(N * num_groups);
    DeviceBuffer<half>   d_old(M * N); // 旧 m1 kernel
    DeviceBuffer<half>   d_new(M * N); // 转置快路径

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);

    // 旧路径（无转置指针）
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_old.data(), M, N, K,
                 group_size);
    // 新路径（转置指针）
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_weight_t.data(),
                 d_scales_t.data(), d_new.data(), M, N, K, group_size);
    cudaDeviceSynchronize();

    std::vector<half> out_old(M * N);
    std::vector<half> out_new(M * N);
    d_old.copyToHost(out_old.data(), M * N);
    d_new.copyToHost(out_new.data(), M * N);
    cudaDeviceSynchronize();

    // CPU float 参考：output[col] = sum_k input[k] * weight[k*N+col] * scales[(k/gs)*N+col]
    // 容差：绝对值 1e-1（小形状），大 K 归约数值量级放大时退化为 1% 相对容差
    // （与 LargeMatrixTiledMatchesReference 口径一致）。
    for (int col = 0; col < N; ++col) {
        float cpu_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            cpu_sum += __half2float(input[k]) * static_cast<float>(weight[k * N + col]) *
                       __half2float(scales[(k / group_size) * N + col]);
        }
        float tol_cpu = std::max(1e-1f, std::abs(cpu_sum) * 1e-2f);
        EXPECT_NEAR(__half2float(out_new[col]), cpu_sum, tol_cpu)
            << "transposed fast path vs CPU at col " << col << " (N=" << N << ",K=" << K << ")";
        EXPECT_NEAR(__half2float(out_old[col]), cpu_sum, tol_cpu)
            << "old m1 kernel vs CPU at col " << col << " (N=" << N << ",K=" << K << ")";
        EXPECT_NEAR(__half2float(out_new[col]), __half2float(out_old[col]), 1e-2f)
            << "transposed fast path vs old m1 kernel at col " << col << " (N=" << N << ",K=" << K
            << ")";
    }
}

TEST_F(W8A16MatMulTest, TransposedFastPathMatchesCpuReference) {
    // 随机 M=1、K=128、N=1024（以及一个 down-proj 形状 N=896, K=4864）
    expectTransposedW8A16Matches(1024, 128, 128);
    expectTransposedW8A16Matches(896, 4864, 128);
}

// ─────────────────────────────────────────────────────────────────
// DEV-11：小 M 批量转置快路径（M ∈ {2,4,8}）
// ─────────────────────────────────────────────────────────────────

// 对 (M, N, K, group_size) 做新 dispatch（带转置缓冲）vs CPU float 参考的逐行差分。
static void expectSmallMW8A16Matches(int M, int N, int K, int group_size) {
    int num_groups = (K + group_size - 1) / group_size;

    std::mt19937                          gen_in(42 + M);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));

    std::mt19937                       gen_w(123);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
    for (auto &v : weight)
        v = static_cast<int8_t>(dist_w(gen_w));

    std::mt19937                          gen_s(456);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
    std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
    for (auto &v : scales)
        v = __float2half(dist_s(gen_s));

    std::vector<int8_t> weight_t(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            weight_t[static_cast<size_t>(n) * K + k] = weight[static_cast<size_t>(k) * N + n];
    std::vector<half> scales_t(static_cast<size_t>(N) * num_groups);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups; ++g)
            scales_t[static_cast<size_t>(n) * num_groups + g] =
                scales[static_cast<size_t>(g) * N + n];

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<int8_t> d_weight_t(N * K);
    DeviceBuffer<half>   d_scales_t(N * num_groups);
    DeviceBuffer<half>   d_out(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);

    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_weight_t.data(),
                 d_scales_t.data(), d_out.data(), M, N, K, group_size);
    cudaDeviceSynchronize();

    std::vector<half> out(M * N);
    d_out.copyToHost(out.data(), M * N);
    cudaDeviceSynchronize();

    for (int m = 0; m < M; ++m) {
        for (int col = 0; col < N; ++col) {
            float cpu_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                cpu_sum += __half2float(input[static_cast<size_t>(m) * K + k]) *
                           static_cast<float>(weight[k * N + col]) *
                           __half2float(scales[(k / group_size) * N + col]);
            }
            float tol = std::max(1e-1f, std::abs(cpu_sum) * 1e-2f);
            EXPECT_NEAR(__half2float(out[static_cast<size_t>(m) * N + col]), cpu_sum, tol)
                << "small-M path vs CPU at row " << m << " col " << col << " (M=" << M << ",N=" << N
                << ",K=" << K << ",gs=" << group_size << ")";
        }
    }
}

TEST_F(W8A16MatMulTest, SmallMTransposedMatchesCpuReference) {
    // 真实层形状 × B ∈ {2,4,8}：q/o 896→896、k/v 896→128、gate/up 896→4864、down 4864→896
    for (int M : {2, 4, 8}) {
        expectSmallMW8A16Matches(M, 896, 896, 128);
        expectSmallMW8A16Matches(M, 128, 896, 128);
        expectSmallMW8A16Matches(M, 4864, 896, 128);
        expectSmallMW8A16Matches(M, 896, 4864, 128);
    }
}

TEST_F(W8A16MatMulTest, SmallMTransposedTailsAndGroupBoundaries) {
    // N/K 尾与非整除 group：N=130（非 warp 块倍数）、K=100（非 32 倍数）、
    // K=130/gs=64（部分组）、K=128 边界整除
    expectSmallMW8A16Matches(4, 130, 896, 128);
    expectSmallMW8A16Matches(2, 896, 100, 128);
    expectSmallMW8A16Matches(4, 64, 130, 64);
    expectSmallMW8A16Matches(8, 64, 128, 128);
}

TEST_F(W8A16MatMulTest, SmallMNonTemplateMValuesFallBack) {
    // M=3、M=5 非模板实例：交回既有 reference/tiled 路由，结果仍须正确
    expectSmallMW8A16Matches(3, 896, 896, 128);
    expectSmallMW8A16Matches(5, 4864, 896, 128);
    // M=16 超出 kSmallMMax：交回 tiled 路径
    expectSmallMW8A16Matches(16, 512, 896, 128);
}

static void expectFusedSharedInputBitwise(int M) {
    // M=1 融合仅对 cc 12.x 启用（sm_89 证据不稳定/可退化，见
    // 2026-11-29-fused-shared-input-smallm 与
    // 2026-12-22-m1-fused-projections 笔记）；其他架构跳过本用例，
    // 门控行为由 FusedSharedInputM1ArchGate 单独断言。
    if (M == 1) {
        int device = 0, major = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        if (major != 12) {
            GTEST_SKIP() << "M=1 fused projection is gated to cc 12.x";
        }
    }
    constexpr int K = 896;
    constexpr int group_size = 128;
    constexpr int n0 = 896;
    constexpr int n1 = 128;
    constexpr int n2 = 130; // 非 4-warp 对齐尾块
    const int     sr = K / group_size;

    std::vector<half>                     input(static_cast<size_t>(M) * K);
    std::mt19937                          gen(20261129 + M);
    std::uniform_real_distribution<float> id(-0.2f, 0.2f);
    for (auto &v : input)
        v = __float2half(id(gen));
    std::uniform_int_distribution<int>    wd(-127, 127);
    std::uniform_real_distribution<float> sd(0.005f, 0.05f);
    auto                                  make_w = [&](int n) {
        std::vector<int8_t> w(static_cast<size_t>(n) * K);
        for (auto &v : w)
            v = static_cast<int8_t>(wd(gen));
        return w;
    };
    auto make_s = [&](int n) {
        std::vector<half> x(static_cast<size_t>(n) * sr);
        for (auto &v : x)
            v = __float2half(sd(gen));
        return x;
    };
    auto w0 = make_w(n0), w1 = make_w(n1), w2 = make_w(n2);
    auto s0 = make_s(n0), s1 = make_s(n1), s2 = make_s(n2);

    // K%128==0：生产 loader 此时输出列内置换布局，fused 调度走向量化 permuted
    // kernel。w* 视作 [N,K] 标准转置布局（参考路径），p* 为其列内置换版本
    // （fused 路径）——两侧逻辑输入相同，输出应 bitwise 一致。
    auto p0 = permuteTransposedCols(w0, n0, K);
    auto p1 = permuteTransposedCols(w1, n1, K);
    auto p2 = permuteTransposedCols(w2, n2, K);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> dw0(n0 * K), dw1(n1 * K), dw2(n2 * K);
    DeviceBuffer<int8_t> dp0(n0 * K), dp1(n1 * K), dp2(n2 * K);
    DeviceBuffer<half>   ds0(n0 * sr), ds1(n1 * sr), ds2(n2 * sr);
    DeviceBuffer<half>   fo0(M * n0), fo1(M * n1), fo2(M * n2);
    DeviceBuffer<half>   ro0(M * n0), ro1(M * n1), ro2(M * n2);
    d_input.copyFromHost(input.data(), M * K);
    dw0.copyFromHost(w0.data(), n0 * K);
    dw1.copyFromHost(w1.data(), n1 * K);
    dw2.copyFromHost(w2.data(), n2 * K);
    dp0.copyFromHost(p0.data(), n0 * K);
    dp1.copyFromHost(p1.data(), n1 * K);
    dp2.copyFromHost(p2.data(), n2 * K);
    ds0.copyFromHost(s0.data(), n0 * sr);
    ds1.copyFromHost(s1.data(), n1 * sr);
    ds2.copyFromHost(s2.data(), n2 * sr);

    ASSERT_TRUE(w8a16_matmul3_same_input_transposed(
        d_input.data(), dp0.data(), ds0.data(), fo0.data(), n0, dp1.data(), ds1.data(), fo1.data(),
        n1, dp2.data(), ds2.data(), fo2.data(), n2, M, K, group_size));
    // 分开调用的转置 small-M 是参照；非转置指针在本路径不被读取，传入同一转置缓冲即可。
    w8a16_matmul(d_input.data(), dw0.data(), ds0.data(), dw0.data(), ds0.data(), ro0.data(), M, n0,
                 K, group_size);
    w8a16_matmul(d_input.data(), dw1.data(), ds1.data(), dw1.data(), ds1.data(), ro1.data(), M, n1,
                 K, group_size);
    w8a16_matmul(d_input.data(), dw2.data(), ds2.data(), dw2.data(), ds2.data(), ro2.data(), M, n2,
                 K, group_size);
    cudaDeviceSynchronize();

    auto check = [&](DeviceBuffer<half> &a, DeviceBuffer<half> &b, int n, const char *name) {
        std::vector<half> x(M * n), y(M * n);
        a.copyToHost(x.data(), M * n);
        b.copyToHost(y.data(), M * n);
        cudaDeviceSynchronize();
        for (int i = 0; i < M * n; ++i)
            EXPECT_EQ(x[i], y[i]) << name << " diverged at " << i;
    };
    check(fo0, ro0, n0, "fused3 part0");
    check(fo1, ro1, n1, "fused3 part1");
    check(fo2, ro2, n2, "fused3 part2");

    ASSERT_TRUE(w8a16_matmul2_same_input_transposed(d_input.data(), dp0.data(), ds0.data(),
                                                    fo0.data(), n0, dp2.data(), ds2.data(),
                                                    fo2.data(), n2, M, K, group_size));
    cudaDeviceSynchronize();
    check(fo0, ro0, n0, "fused2 part0");
    check(fo2, ro2, n2, "fused2 part1");
}

TEST_F(W8A16MatMulTest, FusedSharedInputSmallMIsBitwiseIdentical) {
    expectFusedSharedInputBitwise(1);
    expectFusedSharedInputBitwise(2);
    expectFusedSharedInputBitwise(4);
    expectFusedSharedInputBitwise(8);
}

TEST_F(W8A16MatMulTest, FusedSharedInputRejectsUnsupportedM) {
    constexpr int        K = 128, N = 64, group_size = 64;
    DeviceBuffer<half>   input(3 * K), scales(N), out(3 * N);
    DeviceBuffer<int8_t> weight(N * K);
    EXPECT_FALSE(w8a16_matmul2_same_input_transposed(input.data(), weight.data(), scales.data(),
                                                     out.data(), N, weight.data(), scales.data(),
                                                     out.data(), N, 3, K, group_size));
}

TEST_F(W8A16MatMulTest, FusedSharedInputM1ArchGate) {
    // M=1 融合是 arch 门控特性：cc 12.x 启用，其余架构拒绝并回退逐投影。
    constexpr int        K = 128, N = 64, group_size = 128;
    DeviceBuffer<half>   input(K), scales(N), out(N);
    DeviceBuffer<int8_t> weight(N * K);
    int                  device = 0, major = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    const bool accepted = w8a16_matmul2_same_input_transposed(
        input.data(), weight.data(), scales.data(), out.data(), N, weight.data(), scales.data(),
        out.data(), N, 1, K, group_size);
    if (major == 12) {
        EXPECT_TRUE(accepted);
    } else {
        EXPECT_FALSE(accepted);
    }
}

static void expectFusedQKVLaneInputBitwise(int M, int K, int n0, int n1, int n2) {
    int device = 0, major = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (major != 12) {
        GTEST_SKIP() << "lane-input fused QKV is gated to cc 12.x";
    }

    constexpr int                         group_size = 128;
    const int                             sr = K / group_size;
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    std::mt19937                          gen(20261224 + M * 17 + K + n0 + n1 + n2);
    std::uniform_real_distribution<float> id(-0.2f, 0.2f);
    for (auto &v : input)
        v = __float2half(id(gen));

    std::uniform_int_distribution<int>    wd(-127, 127);
    std::uniform_real_distribution<float> sd(0.005f, 0.05f);
    auto                                  make_w = [&](int n) {
        std::vector<int8_t> w(static_cast<size_t>(n) * K);
        for (auto &v : w)
            v = static_cast<int8_t>(wd(gen));
        return w;
    };
    auto make_s = [&](int n) {
        std::vector<half> x(static_cast<size_t>(n) * sr);
        for (auto &v : x)
            v = __float2half(sd(gen));
        return x;
    };
    const auto w0 = make_w(n0), w1 = make_w(n1), w2 = make_w(n2);
    const auto s0 = make_s(n0), s1 = make_s(n1), s2 = make_s(n2);
    const auto p0 = permuteTransposedCols(w0, n0, K);
    const auto p1 = permuteTransposedCols(w1, n1, K);
    const auto p2 = permuteTransposedCols(w2, n2, K);
    const auto input_p = permuteInputLaneRows(input, M, K);

    DeviceBuffer<half>   d_input(M * K), d_input_p(M * K);
    DeviceBuffer<int8_t> dp0(n0 * K), dp1(n1 * K), dp2(n2 * K);
    DeviceBuffer<half>   ds0(n0 * sr), ds1(n1 * sr), ds2(n2 * sr);
    DeviceBuffer<half>   ref0(M * n0), ref1(M * n1), ref2(M * n2);
    DeviceBuffer<half>   out0(M * n0), out1(M * n1), out2(M * n2);
    d_input.copyFromHost(input.data(), M * K);
    d_input_p.copyFromHost(input_p.data(), M * K);
    dp0.copyFromHost(p0.data(), n0 * K);
    dp1.copyFromHost(p1.data(), n1 * K);
    dp2.copyFromHost(p2.data(), n2 * K);
    ds0.copyFromHost(s0.data(), n0 * sr);
    ds1.copyFromHost(s1.data(), n1 * sr);
    ds2.copyFromHost(s2.data(), n2 * sr);

    ASSERT_TRUE(w8a16_matmul3_same_input_transposed(
        d_input.data(), dp0.data(), ds0.data(), ref0.data(), n0, dp1.data(), ds1.data(),
        ref1.data(), n1, dp2.data(), ds2.data(), ref2.data(), n2, M, K, group_size));
    ASSERT_TRUE(w8a16_matmul3_same_input_laneinput_permuted(
        d_input_p.data(), dp0.data(), ds0.data(), out0.data(), n0, dp1.data(), ds1.data(),
        out1.data(), n1, dp2.data(), ds2.data(), out2.data(), n2, M, K, group_size));
    cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    auto check = [&](DeviceBuffer<half> &a, DeviceBuffer<half> &b, int n, const char *name) {
        std::vector<half> x(M * n), y(M * n);
        a.copyToHost(x.data(), M * n);
        b.copyToHost(y.data(), M * n);
        cudaDeviceSynchronize();
        for (int i = 0; i < M * n; ++i) {
            ASSERT_EQ(memcmp(&x[i], &y[i], sizeof(half)), 0)
                << name << " diverged at " << i << " M=" << M << " K=" << K;
        }
    };
    check(ref0, out0, n0, "laneinput fused qkv part0");
    check(ref1, out1, n1, "laneinput fused qkv part1");
    check(ref2, out2, n2, "laneinput fused qkv part2");
}

TEST_F(W8A16MatMulTest, FusedQKVLaneInputIsBitwiseIdentical) {
    expectFusedQKVLaneInputBitwise(8, 896, 896, 128, 128);
    expectFusedQKVLaneInputBitwise(4, 896, 896, 128, 128);
    expectFusedQKVLaneInputBitwise(8, 512, 192, 64, 130);
    expectFusedQKVLaneInputBitwise(4, 512, 192, 64, 130);
}

TEST_F(W8A16MatMulTest, FusedQKVLaneInputRejectsNonConforming) {
    constexpr int        K = 256, N = 64, group_size = 128;
    DeviceBuffer<half>   input(4 * K), scales(N * (K / group_size)), out(4 * N);
    DeviceBuffer<int8_t> weight(N * K);

    for (int unsupported_m : {1, 2, 3}) {
        EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
            input.data(), weight.data(), scales.data(), out.data(), N, weight.data(), scales.data(),
            out.data(), N, weight.data(), scales.data(), out.data(), N, unsupported_m, K,
            group_size));
    }
    EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
        input.data(), weight.data(), scales.data(), out.data(), N, weight.data(), scales.data(),
        out.data(), N, weight.data(), scales.data(), out.data(), N, 4, K, 64));
    EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
        input.data(), weight.data(), scales.data(), out.data(), N, weight.data(), scales.data(),
        out.data(), N, weight.data(), scales.data(), out.data(), N, 4, 96, group_size));
    EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
        nullptr, weight.data(), scales.data(), out.data(), N, weight.data(), scales.data(),
        out.data(), N, weight.data(), scales.data(), out.data(), N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
        input.data(), nullptr, scales.data(), out.data(), N, weight.data(), scales.data(),
        out.data(), N, weight.data(), scales.data(), out.data(), N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
        input.data(), weight.data(), nullptr, out.data(), N, weight.data(), scales.data(),
        out.data(), N, weight.data(), scales.data(), out.data(), N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul3_same_input_laneinput_permuted(
        input.data(), weight.data(), scales.data(), input.data(), N, weight.data(), scales.data(),
        out.data(), N, weight.data(), scales.data(), out.data(), N, 4, K, group_size));
}

TEST_F(W8A16MatMulTest, SmallMZeroAndExtremeInputs) {
    // 全零输入 → 全零输出；含 0/正负混合由上方随机分布覆盖
    int                 M = 4, N = 896, K = 896, group_size = 128;
    int                 num_groups = K / group_size;
    std::vector<half>   input(M * K, __float2half(0.0f));
    std::vector<int8_t> weight_t(N * K, 127);
    std::vector<half>   scales_t(N * num_groups, __float2half(0.5f));

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N); // 未使用但须传非空
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<int8_t> d_weight_t(N * K);
    DeviceBuffer<half>   d_scales_t(N * num_groups);
    DeviceBuffer<half>   d_out(M * N);

    std::vector<int8_t> weight(K * N, 127);
    std::vector<half>   scales(num_groups * N, __float2half(0.5f));
    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);

    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_weight_t.data(),
                 d_scales_t.data(), d_out.data(), M, N, K, group_size);
    cudaDeviceSynchronize();
    std::vector<half> out(M * N);
    d_out.copyToHost(out.data(), M * N);
    for (auto v : out)
        EXPECT_EQ(__half2float(v), 0.0f);
}

TEST_F(W8A16MatMulTest, TransposedFastPathFallsBackWithoutBuffers) {
    // 不传 data_t/scales_t 时，新重载必须与旧路径行为一致（bitwise）。
    int M = 1, K = 128, N = 512, group_size = 64;
    int num_groups = (K + group_size - 1) / group_size;

    auto input = randomFP16(M, K);
    auto weight = randomINT8(K, N);
    auto scales = randomScales(num_groups, N);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<half>   d_a(M * N);
    DeviceBuffer<half>   d_b(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);

    // 旧签名
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_a.data(), M, N, K, group_size);
    // 新重载、转置指针为 nullptr
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), nullptr, nullptr, d_b.data(), M,
                 N, K, group_size);
    cudaDeviceSynchronize();

    std::vector<half> a(M * N);
    std::vector<half> b(M * N);
    d_a.copyToHost(a.data(), M * N);
    d_b.copyToHost(b.data(), M * N);
    cudaDeviceSynchronize();

    for (int i = 0; i < M * N; ++i) {
        EXPECT_EQ(a[i], b[i]) << "fallback path diverged at " << i;
    }
}

TEST_F(W8A16MatMulTest, Fp16SmallMRowsAreBitwiseIdenticalToM1Rows) {
    constexpr int      M = 4, K = 896, N = 1024;
    auto               input = randomFP16(M, K);
    auto               weight_t = randomFP16(N, K);        // transposed layout [N,K]
    std::vector<half>  weight(static_cast<size_t>(K) * N); // 非转置路径本测试不读
    DeviceBuffer<half> di(M * K), dwt(N * K), dw(K * N), out(M * N), rows(M * N);
    di.copyFromHost(input.data(), M * K);
    dwt.copyFromHost(weight_t.data(), N * K);
    dw.copyFromHost(weight.data(), K * N);
    fp16_matmul(di.data(), dw.data(), dwt.data(), out.data(), M, N, K);
    for (int r = 0; r < M; ++r)
        fp16_matmul(di.data() + r * K, dw.data(), dwt.data(), rows.data() + r * N, 1, N, K);
    cudaDeviceSynchronize();
    std::vector<half> a(M * N), b(M * N);
    out.copyToHost(a.data(), M * N);
    rows.copyToHost(b.data(), M * N);
    cudaDeviceSynchronize();
    for (int i = 0; i < M * N; ++i)
        EXPECT_EQ(a[i], b[i]) << "fp16 small-M diverged at " << i;
}

static void expectFp16LaneInputMatchesStandardTransposed(int N, int K) {
    constexpr int                         M = 8;
    std::mt19937                          gen(1000 + N + K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    std::vector<half>                     weight_t(static_cast<size_t>(N) * K);
    for (auto &v : input)
        v = __float2half(dist(gen));
    for (auto &v : weight_t)
        v = __float2half(dist(gen));
    std::vector<half> input_p = permuteInputLaneRows(input, M, K);
    std::vector<half> weight(static_cast<size_t>(K) * N, __float2half(0.0f));

    DeviceBuffer<half> d_input(M * K), d_input_p(M * K), d_weight(K * N), d_weight_t(N * K);
    DeviceBuffer<half> d_ref(M * N), d_out(M * N);
    d_input.copyFromHost(input.data(), input.size());
    d_input_p.copyFromHost(input_p.data(), input_p.size());
    d_weight.copyFromHost(weight.data(), weight.size());
    d_weight_t.copyFromHost(weight_t.data(), weight_t.size());

    fp16_matmul(d_input.data(), d_weight.data(), d_weight_t.data(), d_ref.data(), M, N, K);
    ASSERT_TRUE(fp16_matmul_laneinput_transposed(d_input_p.data(), d_weight_t.data(), d_out.data(),
                                                 M, N, K));
    cudaDeviceSynchronize();

    std::vector<half> ref(M * N), out(M * N);
    d_ref.copyToHost(ref.data(), ref.size());
    d_out.copyToHost(out.data(), out.size());
    cudaDeviceSynchronize();
    int mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (memcmp(&ref[i], &out[i], sizeof(half)) != 0) {
            if (mismatches < 4)
                ADD_FAILURE() << "fp16 laneinput mismatch at idx " << i << " (N=" << N << ",K=" << K
                              << "): ref=" << __half2float(ref[i])
                              << " laneinput=" << __half2float(out[i]);
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "N=" << N << " K=" << K;
}

TEST_F(W8A16MatMulTest, Fp16LaneInputSmallMMatchesStandardTransposedBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "fp16 small-M laneinput is gated to cc 12.x";
    }
    expectFp16LaneInputMatchesStandardTransposed(1021, 896);
    expectFp16LaneInputMatchesStandardTransposed(512, 256);
}

TEST_F(W8A16MatMulTest, Fp16LaneInputSmallMRejectsNonConforming) {
    constexpr int      M = 8, K = 256, N = 128;
    DeviceBuffer<half> input_p(M * K), weight_t(N * K), output(M * N);
    EXPECT_FALSE(
        fp16_matmul_laneinput_transposed(nullptr, weight_t.data(), output.data(), M, N, K));
    EXPECT_FALSE(fp16_matmul_laneinput_transposed(input_p.data(), nullptr, output.data(), M, N, K));
    EXPECT_FALSE(
        fp16_matmul_laneinput_transposed(input_p.data(), weight_t.data(), nullptr, M, N, K));
    EXPECT_FALSE(
        fp16_matmul_laneinput_transposed(input_p.data(), weight_t.data(), input_p.data(), M, N, K));
    EXPECT_FALSE(fp16_matmul_laneinput_transposed(input_p.data(), weight_t.data(), output.data(), M,
                                                  N, 320));
    for (int unsupported_m : {1, 2, 4}) {
        EXPECT_FALSE(fp16_matmul_laneinput_transposed(input_p.data(), weight_t.data(),
                                                      output.data(), unsupported_m, N, K));
    }
}

// fp16_matmul 转置快路径：与旧 m1 路径一致（bitwise，同一归约顺序）。
TEST_F(W8A16MatMulTest, Fp16MatmulTransposedMatchesUntransposed) {
    int M = 1, K = 128, N = 1024;

    auto              input = randomFP16(M, K);
    auto              weight = randomFP16(K, N);
    std::vector<half> weight_t(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            weight_t[static_cast<size_t>(n) * K + k] = weight[static_cast<size_t>(k) * N + n];

    DeviceBuffer<half> d_input(M * K);
    DeviceBuffer<half> d_weight(K * N);
    DeviceBuffer<half> d_weight_t(N * K);
    DeviceBuffer<half> d_a(M * N);
    DeviceBuffer<half> d_b(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);

    fp16_matmul(d_input.data(), d_weight.data(), d_a.data(), M, N, K);
    fp16_matmul(d_input.data(), d_weight.data(), d_weight_t.data(), d_b.data(), M, N, K);
    cudaDeviceSynchronize();

    std::vector<half> a(M * N);
    std::vector<half> b(M * N);
    d_a.copyToHost(a.data(), M * N);
    d_b.copyToHost(b.data(), M * N);
    cudaDeviceSynchronize();

    for (int i = 0; i < M * N; ++i) {
        EXPECT_EQ(a[i], b[i]) << "fp16 transposed vs untransposed diverged at " << i;
    }
}

// ─────────────────────────────────────────────────────────────────
// 列内置换布局（w8a16_matmul_permuted，wo/w2 专用）：
// 与标量 transposed 路径 bitwise 相同 + 非 conforming 回退正确性
// ─────────────────────────────────────────────────────────────────

// permuted 入口（置换布局）vs 现行标量 transposed dispatch（标准布局）bitwise 对比。
static void expectPermutedBitwiseMatches(int M, int N, int K, int group_size) {
    int num_groups = (K + group_size - 1) / group_size;

    std::mt19937                          gen_in(42 + M);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));

    std::mt19937                       gen_w(123);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
    for (auto &v : weight)
        v = static_cast<int8_t>(dist_w(gen_w));

    std::mt19937                          gen_s(456);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
    std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
    for (auto &v : scales)
        v = __float2half(dist_s(gen_s));

    // 标准转置布局（标量路径）与置换布局（向量化路径）
    std::vector<int8_t> weight_t(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            weight_t[static_cast<size_t>(n) * K + k] = weight[static_cast<size_t>(k) * N + n];
    std::vector<int8_t> weight_p = permuteWeightT(weight, N, K);
    std::vector<half>   scales_t(static_cast<size_t>(N) * num_groups);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups; ++g)
            scales_t[static_cast<size_t>(n) * num_groups + g] =
                scales[static_cast<size_t>(g) * N + n];

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<int8_t> d_weight_t(N * K);
    DeviceBuffer<int8_t> d_weight_p(N * K);
    DeviceBuffer<half>   d_scales_t(N * num_groups);
    DeviceBuffer<half>   d_ref(M * N);
    DeviceBuffer<half>   d_perm(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);
    d_weight_p.copyFromHost(weight_p.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);

    // 参考：现行标量 transposed dispatch（标准布局）
    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_weight_t.data(),
                 d_scales_t.data(), d_ref.data(), M, N, K, group_size);
    // 被测：permuted 入口（置换布局）
    w8a16_matmul_permuted(d_input.data(), d_weight.data(), d_scales.data(), d_weight_p.data(),
                          d_scales_t.data(), d_perm.data(), M, N, K, group_size);
    cudaDeviceSynchronize();

    std::vector<half> out_ref(M * N), out_perm(M * N);
    d_ref.copyToHost(out_ref.data(), M * N);
    d_perm.copyToHost(out_perm.data(), M * N);
    cudaDeviceSynchronize();

    int mismatches = 0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        if (memcmp(&out_ref[i], &out_perm[i], sizeof(half)) != 0) {
            if (mismatches < 4)
                ADD_FAILURE() << "bitwise mismatch at idx " << i << " (M=" << M << ",N=" << N
                              << ",K=" << K << "): ref=" << __half2float(out_ref[i])
                              << " perm=" << __half2float(out_perm[i]);
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "M=" << M << " N=" << N << " K=" << K
                             << " total=" << out_ref.size();
}

TEST_F(W8A16MatMulTest, PermutedFastPathBitwiseMatchesScalarDispatch) {
    // oproj 形状 N=896,K=896 与 down 形状 N=896,K=4864，覆盖全部 fast M
    for (int M : {1, 2, 4, 8}) {
        expectPermutedBitwiseMatches(M, 896, 896, 128);
        expectPermutedBitwiseMatches(M, 896, 4864, 128);
    }
    // 非典型形状：K%128==0 但非生产形状（如 K=256）也必须 bitwise
    expectPermutedBitwiseMatches(8, 512, 256, 128);
    // gs%128==0 的大组（gs=256）：向量路径的 scale 同组论证边界
    expectPermutedBitwiseMatches(4, 896, 896, 256);
}

// residual epilogue（生产 down projection 形状）：语义必须与
// w8a16_matmul_permuted(... -> tmp) + add_inplace(hidden,tmp) 逐位一致。
static void expectPermutedResidualBitwiseMatches(int M, int N, int K, int group_size,
                                                 bool lane_input = false, bool pair_input = false) {
    ASSERT_FALSE(lane_input && pair_input);
    int num_groups = (K + group_size - 1) / group_size;

    std::mt19937                          gen_in(42 + M);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));

    std::mt19937                       gen_w(123 + M);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
    for (auto &v : weight)
        v = static_cast<int8_t>(dist_w(gen_w));

    std::mt19937                          gen_s(456 + M);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
    std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
    for (auto &v : scales)
        v = __float2half(dist_s(gen_s));

    std::mt19937                          gen_h(789 + M);
    std::uniform_real_distribution<float> dist_h(-0.5f, 0.5f);
    std::vector<half>                     hidden0(static_cast<size_t>(M) * N);
    for (auto &v : hidden0)
        v = __float2half(dist_h(gen_h));

    std::vector<int8_t> weight_p = permuteWeightT(weight, N, K);
    std::vector<half>   scales_t(static_cast<size_t>(N) * num_groups);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups; ++g)
            scales_t[static_cast<size_t>(n) * num_groups + g] =
                scales[static_cast<size_t>(g) * N + n];

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<half>   d_input_p(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<int8_t> d_weight_p(N * K);
    DeviceBuffer<half>   d_scales_t(N * num_groups);
    DeviceBuffer<half>   d_tmp(M * N);
    DeviceBuffer<half>   d_hidden_ref(M * N);
    DeviceBuffer<half>   d_hidden_fused(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_p.copyFromHost(weight_p.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);
    d_hidden_ref.copyFromHost(hidden0.data(), M * N);
    d_hidden_fused.copyFromHost(hidden0.data(), M * N);

    w8a16_matmul_permuted(d_input.data(), d_weight.data(), d_scales.data(), d_weight_p.data(),
                          d_scales_t.data(), d_tmp.data(), M, N, K, group_size);
    add_inplace(d_hidden_ref.data(), d_tmp.data(), M * N);
    if (lane_input || pair_input) {
        if (pair_input) {
            ASSERT_TRUE(w8a16_pack_input_pairwide(d_input.data(), d_input_p.data(), M, K));
        } else {
            ASSERT_TRUE(w8a16_pack_input_lane_permuted(d_input.data(), d_input_p.data(), M, K));
        }
        cudaDeviceSynchronize();
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);

        // pack kernel 本身必须只是布局复制；先和 host 置换逐位对照，再测 residual。
        const std::vector<half> expected_p =
            pair_input ? permuteInputPairRows(input, M, K) : permuteInputLaneRows(input, M, K);
        std::vector<half> packed(M * K);
        d_input_p.copyToHost(packed.data(), M * K);
        cudaDeviceSynchronize();
        for (size_t i = 0; i < packed.size(); ++i)
            ASSERT_EQ(memcmp(&packed[i], &expected_p[i], sizeof(half)), 0)
                << "pack mismatch at flat idx " << i;

        if (pair_input) {
            ASSERT_TRUE(w8a16_matmul_pairinput_permuted_residual(
                d_input_p.data(), d_weight.data(), d_scales.data(), d_weight_p.data(),
                d_scales_t.data(), d_hidden_fused.data(), M, N, K, group_size));
        } else {
            ASSERT_TRUE(w8a16_matmul_laneinput_permuted_residual(
                d_input_p.data(), d_weight.data(), d_scales.data(), d_weight_p.data(),
                d_scales_t.data(), d_hidden_fused.data(), M, N, K, group_size));
        }
    } else {
        ASSERT_TRUE(w8a16_matmul_permuted_residual(d_input.data(), d_weight.data(), d_scales.data(),
                                                   d_weight_p.data(), d_scales_t.data(),
                                                   d_hidden_fused.data(), M, N, K, group_size));
    }
    cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<half> ref(M * N), fused(M * N);
    d_hidden_ref.copyToHost(ref.data(), M * N);
    d_hidden_fused.copyToHost(fused.data(), M * N);
    cudaDeviceSynchronize();

    int mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (memcmp(&ref[i], &fused[i], sizeof(half)) != 0) {
            if (mismatches < 4)
                ADD_FAILURE() << "residual bitwise mismatch at idx " << i << " (M=" << M
                              << ",N=" << N << ",K=" << K << "): ref=" << __half2float(ref[i])
                              << " fused=" << __half2float(fused[i]);
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "M=" << M << " N=" << N << " K=" << K;
}

TEST_F(W8A16MatMulTest, PermutedResidualEpilogueMatchesMatmulAddBitwise) {
    for (int M : {1, 2, 4, 8}) {
        expectPermutedResidualBitwiseMatches(M, 896, 4864, 128);
    }
    expectPermutedResidualBitwiseMatches(8, 512, 256, 128);
    expectPermutedResidualBitwiseMatches(4, 896, 896, 256);
}

// lane-permuted non-residual GEMV：输出必须与普通 standard-input small-M
// matmul 逐位一致。该路径服务 o projection 等仍需要独立 projection output 的消费者。
static void expectLaneInputNonResidualBitwiseMatches(int M, int N, int K, int group_size) {
    int num_groups = (K + group_size - 1) / group_size;

    std::mt19937                          gen_in(142 + M);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));

    std::mt19937                       gen_w(223 + M);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
    for (auto &v : weight)
        v = static_cast<int8_t>(dist_w(gen_w));

    std::mt19937                          gen_s(556 + M);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
    std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
    for (auto &v : scales)
        v = __float2half(dist_s(gen_s));

    std::vector<int8_t> weight_p = permuteWeightT(weight, N, K);
    std::vector<half>   input_p = permuteInputLaneRows(input, M, K);
    std::vector<half>   scales_t(static_cast<size_t>(N) * num_groups);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups; ++g)
            scales_t[static_cast<size_t>(n) * num_groups + g] =
                scales[static_cast<size_t>(g) * N + n];

    DeviceBuffer<half>   d_input(M * K), d_input_p(M * K), d_scales(num_groups * N);
    DeviceBuffer<half>   d_scales_t(N * num_groups), d_ref(M * N), d_fused(M * N);
    DeviceBuffer<int8_t> d_weight(K * N), d_weight_p(N * K);

    d_input.copyFromHost(input.data(), M * K);
    d_input_p.copyFromHost(input_p.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_p.copyFromHost(weight_p.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);
    cudaMemset(d_ref.data(), 0, M * N * sizeof(half));
    cudaMemset(d_fused.data(), 0, M * N * sizeof(half));

    w8a16_matmul_permuted(d_input.data(), d_weight.data(), d_scales.data(), d_weight_p.data(),
                          d_scales_t.data(), d_ref.data(), M, N, K, group_size);
    ASSERT_TRUE(w8a16_matmul_laneinput_permuted(d_input_p.data(), d_weight.data(), d_scales.data(),
                                                d_weight_p.data(), d_scales_t.data(),
                                                d_fused.data(), M, N, K, group_size));
    cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<half> ref(M * N), fused(M * N);
    d_ref.copyToHost(ref.data(), M * N);
    d_fused.copyToHost(fused.data(), M * N);
    cudaDeviceSynchronize();

    int mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (memcmp(&ref[i], &fused[i], sizeof(half)) != 0) {
            if (mismatches < 4)
                ADD_FAILURE() << "laneinput non-residual bitwise mismatch at idx " << i
                              << " (M=" << M << ",N=" << N << ",K=" << K
                              << "): ref=" << __half2float(ref[i])
                              << " fused=" << __half2float(fused[i]);
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "M=" << M << " N=" << N << " K=" << K;
}

TEST_F(W8A16MatMulTest, LaneInputPermutedNonResidualMatchesStandardChainBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "lane-input permuted non-residual is gated to cc 12.x";
    }
    for (int M : {4, 8}) {
        expectLaneInputNonResidualBitwiseMatches(M, 896, 896, 128);
    }
    expectLaneInputNonResidualBitwiseMatches(8, 512, 256, 128);
    expectLaneInputNonResidualBitwiseMatches(4, 896, 896, 256);
    // split-M2 grid=ceil(N/2) 的奇数 N 尾部列保护；N>1024 走原一 warp 一列 fallback。
    expectLaneInputNonResidualBitwiseMatches(8, 513, 896, 128);
    expectLaneInputNonResidualBitwiseMatches(4, 513, 896, 128);
    expectLaneInputNonResidualBitwiseMatches(8, 2049, 896, 128);
}

TEST_F(W8A16MatMulTest, LaneInputPermutedResidualMatchesStandardChainBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "lane-input permuted residual is gated to cc 12.x";
    }
    for (int M : {4, 8}) {
        expectPermutedResidualBitwiseMatches(M, 896, 4864, 128, /*lane_input=*/true);
    }
    expectPermutedResidualBitwiseMatches(8, 512, 256, 128, /*lane_input=*/true);
    expectPermutedResidualBitwiseMatches(4, 896, 896, 256, /*lane_input=*/true);
}

TEST_F(W8A16MatMulTest, PairInputPermutedResidualMatchesStandardChainBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "pair-input permuted residual is gated to cc 12.x";
    }
    for (int M : {4, 8}) {
        expectPermutedResidualBitwiseMatches(M, 896, 4864, 128, /*lane_input=*/false,
                                             /*pair_input=*/true);
    }
    expectPermutedResidualBitwiseMatches(8, 512, 512, 128, /*lane_input=*/false,
                                         /*pair_input=*/true);
    expectPermutedResidualBitwiseMatches(4, 896, 1024, 256, /*lane_input=*/false,
                                         /*pair_input=*/true);
    // split-M2 grid=ceil(N/2) 的奇数 N 尾部列保护；N>1024 走原一 warp 一列 fallback。
    expectPermutedResidualBitwiseMatches(8, 513, 512, 128, /*lane_input=*/false,
                                         /*pair_input=*/true);
    expectPermutedResidualBitwiseMatches(4, 513, 512, 128, /*lane_input=*/false,
                                         /*pair_input=*/true);
    expectPermutedResidualBitwiseMatches(8, 2049, 512, 128, /*lane_input=*/false,
                                         /*pair_input=*/true);
    expectPermutedResidualBitwiseMatches(4, 2049, 512, 128, /*lane_input=*/false,
                                         /*pair_input=*/true);
}

TEST_F(W8A16MatMulTest, PairInputPermutedResidualRejectsNonConforming) {
    constexpr int        K = 512, N = 64, group_size = 128;
    DeviceBuffer<half>   input(4 * K), input_p(4 * K), scales(N * (K / group_size)), hidden(4 * N);
    DeviceBuffer<int8_t> weight(K * N), weight_p(N * K);

    EXPECT_FALSE(w8a16_pack_input_pairwide(input.data(), input_p.data(), 3, 384));
    EXPECT_FALSE(w8a16_pack_input_pairwide(nullptr, input_p.data(), 1, K));
    for (int unsupported_m : {1, 2, 3}) {
        EXPECT_FALSE(w8a16_matmul_pairinput_permuted_residual(
            input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(),
            hidden.data(), unsupported_m, N, K, group_size));
    }
    EXPECT_FALSE(w8a16_matmul_pairinput_permuted_residual(
        input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(), hidden.data(),
        4, N, K, 64));
    // K=384 满足 K%128==0 但不能完整平铺 256-k pair，必须回退 laneinput/standard。
    EXPECT_FALSE(w8a16_matmul_pairinput_permuted_residual(
        input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(), hidden.data(),
        4, N, 384, group_size));
    EXPECT_FALSE(w8a16_matmul_pairinput_permuted_residual(nullptr, weight.data(), scales.data(),
                                                          weight_p.data(), scales.data(),
                                                          hidden.data(), 4, N, K, group_size));
    EXPECT_FALSE(w8a16_matmul_pairinput_permuted_residual(
        input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(),
        input_p.data(), 4, N, K, group_size));
}

TEST_F(W8A16MatMulTest, PermutedResidualEpilogueRejectsNonConforming) {
    constexpr int        K = 256, N = 64, group_size = 128;
    DeviceBuffer<half>   input(3 * K), scales(N * (K / group_size)), hidden(3 * N);
    DeviceBuffer<int8_t> weight(K * N), weight_p(N * K);

    EXPECT_FALSE(w8a16_matmul_permuted_residual(input.data(), weight.data(), scales.data(),
                                                weight_p.data(), scales.data(), hidden.data(), 3, N,
                                                K, group_size));
    EXPECT_FALSE(w8a16_matmul_permuted_residual(input.data(), weight.data(), scales.data(),
                                                weight_p.data(), scales.data(), hidden.data(), 1, N,
                                                K, 64));
    EXPECT_FALSE(w8a16_matmul_permuted_residual(input.data(), weight.data(), scales.data(),
                                                weight_p.data(), scales.data(), hidden.data(), 1, N,
                                                96, group_size));
}

TEST_F(W8A16MatMulTest, LaneInputPermutedResidualRejectsNonConforming) {
    constexpr int        K = 256, N = 64, group_size = 128;
    DeviceBuffer<half>   input(3 * K), input_p(3 * K), scales(N * (K / group_size)), hidden(3 * N);
    DeviceBuffer<int8_t> weight(K * N), weight_p(N * K);

    EXPECT_FALSE(w8a16_pack_input_lane_permuted(input.data(), input_p.data(), 3, 96));
    EXPECT_FALSE(w8a16_pack_input_lane_permuted(nullptr, input_p.data(), 1, K));
    for (int unsupported_m : {1, 2, 3}) {
        EXPECT_FALSE(w8a16_matmul_laneinput_permuted_residual(
            input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(),
            hidden.data(), unsupported_m, N, K, group_size));
    }
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted_residual(
        input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(), hidden.data(),
        4, N, K, 64));
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted_residual(
        input_p.data(), weight.data(), scales.data(), weight_p.data(), scales.data(), hidden.data(),
        4, N, 96, group_size));
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted_residual(nullptr, weight.data(), scales.data(),
                                                          weight_p.data(), scales.data(),
                                                          hidden.data(), 4, N, K, group_size));

    DeviceBuffer<half> output(4 * N);
    for (int unsupported_m : {1, 2, 3}) {
        EXPECT_FALSE(w8a16_matmul_laneinput_permuted(input_p.data(), weight.data(), scales.data(),
                                                     weight_p.data(), scales.data(), output.data(),
                                                     unsupported_m, N, K, group_size));
    }
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted(input_p.data(), weight.data(), scales.data(),
                                                 weight_p.data(), scales.data(), output.data(), 4,
                                                 N, K, 64));
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted(input_p.data(), weight.data(), scales.data(),
                                                 weight_p.data(), scales.data(), output.data(), 4,
                                                 N, 96, group_size));
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted(nullptr, weight.data(), scales.data(),
                                                 weight_p.data(), scales.data(), output.data(), 4,
                                                 N, K, group_size));
    EXPECT_FALSE(w8a16_matmul_laneinput_permuted(input_p.data(), weight.data(), scales.data(),
                                                 weight_p.data(), scales.data(), input_p.data(), 4,
                                                 N, K, group_size));
}

TEST_F(W8A16MatMulTest, PermutedEntryNonConformingFallsBack) {
    // K%128!=0：loader 按同一规则不置换（weight_t 为标准布局），permuted 入口
    // 应走标准 transposed 调度，输出与 w8a16_matmul 相同。
    const int M = 1, N = 128, K = 96, group_size = 32;
    int       num_groups = (K + group_size - 1) / group_size;

    std::mt19937                          gen_in(7);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));
    std::mt19937                       gen_w(8);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
    for (auto &v : weight)
        v = static_cast<int8_t>(dist_w(gen_w));
    std::mt19937                          gen_s(9);
    std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
    std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
    for (auto &v : scales)
        v = __float2half(dist_s(gen_s));

    std::vector<int8_t> weight_t(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            weight_t[static_cast<size_t>(n) * K + k] = weight[static_cast<size_t>(k) * N + n];
    std::vector<half> scales_t(static_cast<size_t>(N) * num_groups);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups; ++g)
            scales_t[static_cast<size_t>(n) * num_groups + g] =
                scales[static_cast<size_t>(g) * N + n];

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<int8_t> d_weight(K * N);
    DeviceBuffer<half>   d_scales(num_groups * N);
    DeviceBuffer<int8_t> d_weight_t(N * K);
    DeviceBuffer<half>   d_scales_t(N * num_groups);
    DeviceBuffer<half>   d_ref(M * N);
    DeviceBuffer<half>   d_out(M * N);

    d_input.copyFromHost(input.data(), M * K);
    d_weight.copyFromHost(weight.data(), K * N);
    d_scales.copyFromHost(scales.data(), num_groups * N);
    d_weight_t.copyFromHost(weight_t.data(), N * K);
    d_scales_t.copyFromHost(scales_t.data(), N * num_groups);

    w8a16_matmul(d_input.data(), d_weight.data(), d_scales.data(), d_weight_t.data(),
                 d_scales_t.data(), d_ref.data(), M, N, K, group_size);
    w8a16_matmul_permuted(d_input.data(), d_weight.data(), d_scales.data(), d_weight_t.data(),
                          d_scales_t.data(), d_out.data(), M, N, K, group_size);
    cudaDeviceSynchronize();

    std::vector<half> out_ref(M * N), out(M * N);
    d_ref.copyToHost(out_ref.data(), M * N);
    d_out.copyToHost(out.data(), M * N);
    cudaDeviceSynchronize();
    for (size_t i = 0; i < out.size(); ++i)
        EXPECT_EQ(memcmp(&out_ref[i], &out[i], sizeof(half)), 0) << "idx " << i;
}

TEST_F(W8A16MatMulTest, FusedSharedInputRejectsNon128GroupSizeWhenPermuted) {
    // K%128==0 且 gs%128!=0：布局已置换而向量化路径不支持，fused 必须返回 false
    // （调用方回退逐投影 permuted 入口，后者强制非转置路径保证正确性）。
    constexpr int        K = 256, N = 64, group_size = 64;
    DeviceBuffer<half>   input(2 * K), scales(N * (K / group_size)), out(2 * N);
    DeviceBuffer<int8_t> weight(N * K);
    EXPECT_FALSE(w8a16_matmul2_same_input_transposed(input.data(), weight.data(), scales.data(),
                                                     out.data(), N, weight.data(), scales.data(),
                                                     out.data(), N, 2, K, group_size));
}

// gate/up + SiLU-mul epilogue：必须与现行 fused projection（含 half 写回）后再执行
// silu_mul_inplace 的两阶段链逐位一致。
static void expectGateUpSiluEpilogueBitwiseMatches(int M, int N, int K, int group_size,
                                                   bool dualwrite = false, bool laneinput = false,
                                                   bool pair_output = false) {
    ASSERT_TRUE(!pair_output || dualwrite);
    const int num_groups = (K + group_size - 1) / group_size;

    std::mt19937                          gen_in(1042 + M + N);
    std::uniform_real_distribution<float> dist_in(-1.0f, 1.0f);
    std::vector<half>                     input(static_cast<size_t>(M) * K);
    for (auto &v : input)
        v = __float2half(dist_in(gen_in));

    auto random_weight = [&](int seed) {
        std::mt19937                       gen_w(seed);
        std::uniform_int_distribution<int> dist_w(-127, 127);
        std::vector<int8_t>                weight(static_cast<size_t>(K) * N);
        for (auto &v : weight)
            v = static_cast<int8_t>(dist_w(gen_w));
        return weight;
    };
    auto random_scales = [&](int seed) {
        std::mt19937                          gen_s(seed);
        std::uniform_real_distribution<float> dist_s(0.001f, 0.1f);
        std::vector<half>                     scales(static_cast<size_t>(num_groups) * N);
        for (auto &v : scales)
            v = __float2half(dist_s(gen_s));
        return scales;
    };

    const std::vector<int8_t> gate_weight = random_weight(1123 + M);
    const std::vector<int8_t> up_weight = random_weight(1457 + M);
    const std::vector<half>   gate_scales = random_scales(1789 + M);
    const std::vector<half>   up_scales = random_scales(2011 + M);

    const std::vector<int8_t> gate_weight_p = permuteWeightT(gate_weight, N, K);
    const std::vector<int8_t> up_weight_p = permuteWeightT(up_weight, N, K);
    auto                      transpose_scales = [&](const std::vector<half> &scales) {
        std::vector<half> scales_t(static_cast<size_t>(N) * num_groups);
        for (int n = 0; n < N; ++n)
            for (int g = 0; g < num_groups; ++g)
                scales_t[static_cast<size_t>(n) * num_groups + g] =
                    scales[static_cast<size_t>(g) * N + n];
        return scales_t;
    };
    const std::vector<half> gate_scales_t = transpose_scales(gate_scales);
    const std::vector<half> up_scales_t = transpose_scales(up_scales);

    DeviceBuffer<half>   d_input(M * K);
    DeviceBuffer<half>   d_input_p(M * K);
    DeviceBuffer<int8_t> d_gate_weight_p(N * K);
    DeviceBuffer<int8_t> d_up_weight_p(N * K);
    DeviceBuffer<half>   d_gate_scales_t(N * num_groups);
    DeviceBuffer<half>   d_up_scales_t(N * num_groups);
    DeviceBuffer<half>   d_gate_ref(M * N);
    DeviceBuffer<half>   d_up_ref(M * N);
    DeviceBuffer<half>   d_gate_fused(M * N);
    DeviceBuffer<half>   d_gate_perm(M * N);

    d_input.copyFromHost(input.data(), M * K);
    if (laneinput) {
        const std::vector<half> input_p = permuteInputLaneRows(input, M, K);
        d_input_p.copyFromHost(input_p.data(), M * K);
    }
    d_gate_weight_p.copyFromHost(gate_weight_p.data(), N * K);
    d_up_weight_p.copyFromHost(up_weight_p.data(), N * K);
    d_gate_scales_t.copyFromHost(gate_scales_t.data(), N * num_groups);
    d_up_scales_t.copyFromHost(up_scales_t.data(), N * num_groups);

    ASSERT_TRUE(w8a16_matmul2_same_input_transposed(
        d_input.data(), d_gate_weight_p.data(), d_gate_scales_t.data(), d_gate_ref.data(), N,
        d_up_weight_p.data(), d_up_scales_t.data(), d_up_ref.data(), N, M, K, group_size));
    silu_mul_inplace(d_gate_ref.data(), d_up_ref.data(), M * N);

    if (dualwrite) {
        if (laneinput) {
            if (pair_output) {
                ASSERT_TRUE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
                    d_input_p.data(), d_gate_weight_p.data(), d_gate_scales_t.data(),
                    d_up_weight_p.data(), d_up_scales_t.data(), d_gate_fused.data(),
                    d_gate_perm.data(), N, M, K, group_size));
            } else {
                ASSERT_TRUE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
                    d_input_p.data(), d_gate_weight_p.data(), d_gate_scales_t.data(),
                    d_up_weight_p.data(), d_up_scales_t.data(), d_gate_fused.data(),
                    d_gate_perm.data(), N, M, K, group_size));
            }
        } else {
            if (pair_output) {
                ASSERT_TRUE(w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
                    d_input.data(), d_gate_weight_p.data(), d_gate_scales_t.data(),
                    d_up_weight_p.data(), d_up_scales_t.data(), d_gate_fused.data(),
                    d_gate_perm.data(), N, M, K, group_size));
            } else {
                ASSERT_TRUE(w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
                    d_input.data(), d_gate_weight_p.data(), d_gate_scales_t.data(),
                    d_up_weight_p.data(), d_up_scales_t.data(), d_gate_fused.data(),
                    d_gate_perm.data(), N, M, K, group_size));
            }
        }
    } else {
        if (laneinput) {
            ASSERT_TRUE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
                d_input_p.data(), d_gate_weight_p.data(), d_gate_scales_t.data(),
                d_up_weight_p.data(), d_up_scales_t.data(), d_gate_fused.data(), N, M, K,
                group_size));
        } else {
            ASSERT_TRUE(w8a16_matmul2_silu_mul_same_input_permuted(
                d_input.data(), d_gate_weight_p.data(), d_gate_scales_t.data(),
                d_up_weight_p.data(), d_up_scales_t.data(), d_gate_fused.data(), N, M, K,
                group_size));
        }
    }
    cudaDeviceSynchronize();
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<half> ref(M * N), fused(M * N);
    d_gate_ref.copyToHost(ref.data(), M * N);
    d_gate_fused.copyToHost(fused.data(), M * N);
    cudaDeviceSynchronize();

    int mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (memcmp(&ref[i], &fused[i], sizeof(half)) != 0) {
            if (mismatches < 4)
                ADD_FAILURE() << "gate/up silu bitwise mismatch at idx " << i << " (M=" << M
                              << ",N=" << N << ",K=" << K << "): ref=" << __half2float(ref[i])
                              << " fused=" << __half2float(fused[i]);
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "M=" << M << " N=" << N << " K=" << K;

    if (dualwrite) {
        const std::vector<half> expected_perm =
            pair_output ? permuteInputPairRows(ref, M, N) : permuteInputLaneRows(ref, M, N);
        std::vector<half> perm(M * N);
        d_gate_perm.copyToHost(perm.data(), M * N);
        cudaDeviceSynchronize();
        for (size_t i = 0; i < perm.size(); ++i)
            ASSERT_EQ(memcmp(&perm[i], &expected_perm[i], sizeof(half)), 0)
                << "dualwrite permuted mismatch at flat idx " << i;
    }
}

TEST_F(W8A16MatMulTest, GateUpSiluEpilogueMatchesProjectionSiluBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "gate/up SiLU epilogue is gated to cc 12.x";
    }
    for (int M : {1, 2, 4, 8}) {
        expectGateUpSiluEpilogueBitwiseMatches(M, 4864, 896, 128);
    }
    // 奇数 N 覆盖 warp/block 尾；非生产 K/gs 覆盖同一向量布局门控边界。
    expectGateUpSiluEpilogueBitwiseMatches(4, 513, 256, 128);
    expectGateUpSiluEpilogueBitwiseMatches(2, 896, 896, 256);
}

TEST_F(W8A16MatMulTest, GateUpSiluEpilogueDualWriteMatchesStandardAndPermutedBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "gate/up SiLU epilogue is gated to cc 12.x";
    }
    for (int M : {1, 2, 4, 8}) {
        expectGateUpSiluEpilogueBitwiseMatches(M, 4864, 896, 128, /*dualwrite=*/true);
    }
    expectGateUpSiluEpilogueBitwiseMatches(8, 512, 256, 128, /*dualwrite=*/true);
    expectGateUpSiluEpilogueBitwiseMatches(4, 896, 896, 256, /*dualwrite=*/true);
}

TEST_F(W8A16MatMulTest, GateUpSiluEpiloguePairWriteMatchesStandardAndPermutedBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "gate/up SiLU pair-write epilogue is gated to cc 12.x";
    }
    for (int M : {4, 8}) {
        expectGateUpSiluEpilogueBitwiseMatches(M, 4864, 896, 128, /*dualwrite=*/true,
                                               /*laneinput=*/false, /*pair_output=*/true);
        expectGateUpSiluEpilogueBitwiseMatches(M, 4864, 896, 128, /*dualwrite=*/true,
                                               /*laneinput=*/true, /*pair_output=*/true);
    }
    expectGateUpSiluEpilogueBitwiseMatches(8, 512, 256, 128, /*dualwrite=*/true,
                                           /*laneinput=*/false, /*pair_output=*/true);
    expectGateUpSiluEpilogueBitwiseMatches(8, 512, 256, 128, /*dualwrite=*/true,
                                           /*laneinput=*/true, /*pair_output=*/true);
}

TEST_F(W8A16MatMulTest, GateUpSiluLaneInputEpilogueMatchesStandardChainBitwise) {
    int device = 0, cc_major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) !=
            cudaSuccess ||
        cc_major != 12) {
        GTEST_SKIP() << "laneinput gate/up SiLU epilogue is gated to cc 12.x";
    }
    for (int M : {4, 8}) {
        expectGateUpSiluEpilogueBitwiseMatches(M, 4864, 896, 128, /*dualwrite=*/true,
                                               /*laneinput=*/true);
    }
    expectGateUpSiluEpilogueBitwiseMatches(8, 512, 256, 128, /*dualwrite=*/true,
                                           /*laneinput=*/true);
    expectGateUpSiluEpilogueBitwiseMatches(4, 896, 896, 256, /*dualwrite=*/true,
                                           /*laneinput=*/true);
    // 单写 laneinput 也必须与同一投影+SiLU 参考链一致；奇数 N 覆盖 warp/block 尾。
    expectGateUpSiluEpilogueBitwiseMatches(4, 513, 256, 128, /*dualwrite=*/false,
                                           /*laneinput=*/true);
}

TEST_F(W8A16MatMulTest, GateUpSiluLaneInputRejectsNonConforming) {
    constexpr int        K = 256, N = 128, group_size = 128;
    DeviceBuffer<half>   input(8 * K), scales(N * (K / group_size)), out(8 * N), out_p(8 * N);
    DeviceBuffer<int8_t> weight(N * K);

    for (int M : {1, 2, 3}) {
        EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
            input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N,
            M, K, group_size));
    }
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N, 4,
        K, 64));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N, 4,
        96, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
        nullptr, weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N, 4, K,
        group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), input.data(), N,
        4, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        nullptr, N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        input.data(), N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        out.data(), N, 4, K, group_size));

    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        nullptr, N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        input.data(), N, 4, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        out.data(), N, 4, K, group_size));
    // N=128 只允许 128-k lane dualwrite；pair-write 第二布局必须完整平铺 256。
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        out_p.data(), N, 4, K, group_size));
}

TEST_F(W8A16MatMulTest, GateUpSiluEpilogueRejectsNonConforming) {
    constexpr int        K = 256, N = 64, group_size = 128;
    DeviceBuffer<half>   input(3 * K), scales(N * (K / group_size)), out(3 * N);
    DeviceBuffer<int8_t> weight(N * K);

    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N, 3,
        K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N, 1,
        K, 64));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(), N, 1,
        96, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted(input.data(), nullptr, scales.data(),
                                                            weight.data(), scales.data(),
                                                            out.data(), N, 1, K, group_size));

    DeviceBuffer<half> out_perm(3 * N);
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        nullptr, N, 1, K, group_size));
    // dualwrite 的第二输出按 128-k lane 组布局，N=64 不满足；M=3 也不是 small-M fast path。
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        out_perm.data(), N, 1, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
        input.data(), weight.data(), scales.data(), weight.data(), scales.data(), out.data(),
        out_perm.data(), N, 3, K, group_size));

    constexpr int      N128 = 128;
    DeviceBuffer<half> scales128(N128 * (K / group_size)), out128(3 * N128), out_perm128(3 * N128);
    DeviceBuffer<int8_t> weight128(N128 * K);
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
        input.data(), weight128.data(), scales128.data(), weight128.data(), scales128.data(),
        out128.data(), out128.data(), N128, 1, K, group_size));

    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
        input.data(), weight128.data(), scales128.data(), weight128.data(), scales128.data(),
        out128.data(), nullptr, N128, 1, K, group_size));
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
        input.data(), weight128.data(), scales128.data(), weight128.data(), scales128.data(),
        out128.data(), out128.data(), N128, 1, K, group_size));
    // N128=128 不满足 pair-write N%256==0。
    EXPECT_FALSE(w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
        input.data(), weight128.data(), scales128.data(), weight128.data(), scales128.data(),
        out128.data(), out_perm128.data(), N128, 1, K, group_size));
}
