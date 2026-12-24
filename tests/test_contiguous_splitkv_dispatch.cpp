// 连续 KV decode 的 split-KV runtime dispatch 门禁。
//
// 与 tests/test_paged_dispatch.cpp 分工：
//   - 这里只覆盖连续 KV `TransformerLayer::forward` 的开关解析与路由；
//   - kernel 数值正确性（num_splits=1 逐位锚点、oracle、graph 变长 replay）
//     由 tests/test_attention_splitkv.cpp 覆盖。
//
// 可观测路由证据是 LayerWorkspace::attn_partial：split>1 的 partial kernel
// 必须覆写已用槽位；单遍路径完全不该碰这块工作区。

#include "rope.cuh"
#include "tiny_llm/cuda_utils.h"
#include "tiny_llm/kv_cache.h"
#include "tiny_llm/transformer.h"
#include "transpose_weights.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace tiny_llm;
using namespace tiny_llm::kernels;

namespace {

bool hasCudaDevice() {
    static bool checked = false;
    static bool has_device = false;
    if (!checked) {
        int         n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        has_device = (e == cudaSuccess && n > 0);
        checked = true;
    }
    return has_device;
}

std::vector<half> randomFp16(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937                          gen(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<half>                     v(n);
    for (auto &x : v)
        x = __float2half(dist(gen));
    return v;
}

std::vector<float> toFloat(const std::vector<half> &h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i)
        f[i] = __half2float(h[i]);
    return f;
}

float maxAbsDiff(const std::vector<half> &a, const std::vector<half> &b) {
    const auto   fa = toFloat(a), fb = toFloat(b);
    const size_t n = std::min(fa.size(), fb.size());
    float        m = 0.0f;
    for (size_t i = 0; i < n; ++i)
        m = std::max(m, std::fabs(fa[i] - fb[i]));
    return m;
}

bool bitwiseEqual(const std::vector<half> &a, const std::vector<half> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(half)) == 0;
}

class ScopedEnv {
  public:
    ScopedEnv(const char *name, const char *value) : name_(name) {
        if (value == nullptr) {
            unsetenv(name);
        } else {
            setenv(name, value, 1);
        }
    }
    ~ScopedEnv() { unsetenv(name_.c_str()); }
    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv &operator=(const ScopedEnv &) = delete;

  private:
    std::string name_;
};

QuantizedWeight makeSyntheticWeight(int rows, int cols, int group_size, unsigned seed) {
    QuantizedWeight qw;
    qw.rows = rows;
    qw.cols = cols;
    qw.group_size = group_size;
    const int srows = (rows + group_size - 1) / group_size;

    std::mt19937                          gen(seed);
    std::uniform_int_distribution<int>    idist(-20, 20);
    std::uniform_real_distribution<float> sdist(0.0005f, 0.002f);

    std::vector<int8_t> h_data(static_cast<size_t>(rows) * cols);
    for (auto &v : h_data)
        v = static_cast<int8_t>(idist(gen));
    std::vector<half> h_scales(static_cast<size_t>(srows) * cols);
    for (auto &s : h_scales)
        s = __float2half(sdist(gen));

    CUDA_CHECK(cudaMalloc(&qw.data, h_data.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&qw.scales, h_scales.size() * sizeof(half)));
    CUDA_CHECK(
        cudaMemcpy(qw.data, h_data.data(), h_data.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(qw.scales, h_scales.data(), h_scales.size() * sizeof(half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&qw.data_t, h_data.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&qw.scales_t, h_scales.size() * sizeof(half)));
    transpose_int8(qw.data, qw.data_t, rows, cols, 0);
    transpose_scales(qw.scales, qw.scales_t, srows, cols, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return qw;
}

void freeQuantizedWeight(QuantizedWeight &qw) {
    if (qw.data) cudaFree(qw.data);
    if (qw.scales) cudaFree(qw.scales);
    if (qw.data_t) cudaFree(qw.data_t);
    if (qw.scales_t) cudaFree(qw.scales_t);
    qw.data = nullptr;
    qw.data_t = nullptr;
    qw.scales = nullptr;
    qw.scales_t = nullptr;
}

constexpr float kPartialSentinel = -12345.25f;

} // namespace

class ContiguousSplitKvDispatchTest : public ::testing::Test {
  protected:
    void SetUp() override {
        if (!hasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
        cudaSetDevice(0);
    }
    void TearDown() override { cudaDeviceSynchronize(); }

    static constexpr int kPrompt = 20;

    struct Fixture {
        ModelConfig                       config;
        LayerWorkspace                    ws;
        TransformerWeights                weights;
        std::unique_ptr<TransformerLayer> layer;
        std::unique_ptr<KVCacheManager>   cache;
        DeviceBuffer<float>               d_cos;
        DeviceBuffer<float>               d_sin;
        DeviceBuffer<half>                hidden;
        DeviceBuffer<int>                 decode_len;
        DeviceBuffer<int>                 rope_pos;
        int                               seq_id = -1;
        int                               hidden_dim = 0;
    };

    static void buildModel(Fixture &f, int max_seq_len = 64) {
        f.config.vocab_size = 64;
        f.config.hidden_dim = 64;
        f.config.num_layers = 1;
        f.config.num_heads = 2;
        f.config.num_kv_heads = 1;
        f.config.head_dim = 32;
        f.config.intermediate_dim = 32;
        f.config.max_seq_len = max_seq_len;
        f.config.rope_theta = 10000.0f;
        f.config.rms_norm_eps = 1e-5f;

        const int     q_dim = f.config.num_heads * f.config.head_dim;
        const int     kvdim = f.config.num_kv_heads * f.config.head_dim;
        constexpr int kGroup = 32;
        f.weights.wq = makeSyntheticWeight(f.config.hidden_dim, q_dim, kGroup, 11);
        f.weights.wk = makeSyntheticWeight(f.config.hidden_dim, kvdim, kGroup, 12);
        f.weights.wv = makeSyntheticWeight(f.config.hidden_dim, kvdim, kGroup, 13);
        f.weights.wo = makeSyntheticWeight(q_dim, f.config.hidden_dim, kGroup, 14);
        f.weights.w1 =
            makeSyntheticWeight(f.config.hidden_dim, f.config.intermediate_dim, kGroup, 15);
        f.weights.w2 =
            makeSyntheticWeight(f.config.intermediate_dim, f.config.hidden_dim, kGroup, 16);
        f.weights.w3 =
            makeSyntheticWeight(f.config.hidden_dim, f.config.intermediate_dim, kGroup, 17);

        std::vector<half> ones(static_cast<size_t>(f.config.hidden_dim), __float2half(1.0f));
        CUDA_CHECK(cudaMalloc(&f.weights.rms_att_weight, ones.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&f.weights.rms_ffn_weight, ones.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(f.weights.rms_att_weight, ones.data(), ones.size() * sizeof(half),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(f.weights.rms_ffn_weight, ones.data(), ones.size() * sizeof(half),
                              cudaMemcpyHostToDevice));

        f.ws.allocate(f.config);
        f.layer = std::make_unique<TransformerLayer>(0, f.weights, f.config, &f.ws);

        const int half_d = f.config.head_dim / 2;
        f.d_cos = DeviceBuffer<float>(static_cast<size_t>(f.config.max_seq_len) * half_d);
        f.d_sin = DeviceBuffer<float>(static_cast<size_t>(f.config.max_seq_len) * half_d);
        rope_precompute_cache(f.d_cos.data(), f.d_sin.data(), f.config.max_seq_len,
                              f.config.head_dim, f.config.rope_theta, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    static void freeModel(Fixture &f) {
        f.layer.reset();
        f.cache.reset();
        freeQuantizedWeight(f.weights.wq);
        freeQuantizedWeight(f.weights.wk);
        freeQuantizedWeight(f.weights.wv);
        freeQuantizedWeight(f.weights.wo);
        freeQuantizedWeight(f.weights.w1);
        freeQuantizedWeight(f.weights.w2);
        freeQuantizedWeight(f.weights.w3);
        if (f.weights.rms_att_weight) cudaFree(f.weights.rms_att_weight);
        if (f.weights.rms_ffn_weight) cudaFree(f.weights.rms_ffn_weight);
        f.weights.rms_att_weight = nullptr;
        f.weights.rms_ffn_weight = nullptr;
    }

    static void buildFixture(Fixture &f, int prompt_len = kPrompt, int max_seq_len = 64) {
        buildModel(f, max_seq_len);
        f.hidden_dim = f.config.hidden_dim;

        KVCacheConfig kvc;
        kvc.num_layers = 1;
        kvc.num_kv_heads = f.config.num_kv_heads;
        kvc.head_dim = f.config.head_dim;
        kvc.max_seq_len = f.config.max_seq_len;
        kvc.max_batch_size = 1;
        auto cache_r = KVCacheManager::create(kvc);
        ASSERT_TRUE(cache_r.isOk()) << cache_r.error();
        f.cache = std::move(cache_r.value());
        auto seq_r = f.cache->allocateSequence(f.config.max_seq_len);
        ASSERT_TRUE(seq_r.isOk()) << seq_r.error();
        f.seq_id = seq_r.value();

        f.hidden = DeviceBuffer<half>(static_cast<size_t>(f.config.max_seq_len) * f.hidden_dim);
        f.decode_len = DeviceBuffer<int>(1);
        f.rope_pos = DeviceBuffer<int>(1);
        const auto input = randomFp16(f.hidden.size(), 4242);
        f.hidden.copyFromHost(input.data(), input.size());

        const int zero = 0;
        f.rope_pos.copyFromHost(&zero, 1);
        auto r = f.layer->forwardPrefill(f.hidden.data(), *f.cache, f.seq_id, prompt_len,
                                         f.rope_pos.data(), f.d_cos.data(), f.d_sin.data(), 0);
        ASSERT_TRUE(r.isOk()) << r.error();
        ASSERT_TRUE(f.cache->advanceSeqLen(f.seq_id, prompt_len).isOk());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    static void poisonPartial(Fixture &f) {
        const size_t n_partial =
            static_cast<size_t>(f.config.num_heads) * kAttnMaxSplits * (2 + f.config.head_dim);
        std::vector<float> sp(n_partial, kPartialSentinel);
        ASSERT_NE(f.ws.attn_partial, nullptr) << "LayerWorkspace 必须分配 attn_partial";
        CUDA_CHECK(cudaMemcpy(f.ws.attn_partial, sp.data(), n_partial * sizeof(float),
                              cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    static bool partialSlotsWritten(Fixture &f, int num_splits) {
        const int          stride = 2 + f.config.head_dim;
        const size_t       used = static_cast<size_t>(f.config.num_heads) * num_splits * stride;
        std::vector<float> p(used);
        CUDA_CHECK(
            cudaMemcpy(p.data(), f.ws.attn_partial, used * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : p)
            if (v == kPartialSentinel) return false;
        return true;
    }

    static bool partialAllSentinel(Fixture &f) {
        const size_t n_partial =
            static_cast<size_t>(f.config.num_heads) * kAttnMaxSplits * (2 + f.config.head_dim);
        std::vector<float> p(n_partial);
        CUDA_CHECK(cudaMemcpy(p.data(), f.ws.attn_partial, n_partial * sizeof(float),
                              cudaMemcpyDeviceToHost));
        for (float v : p)
            if (v != kPartialSentinel) return false;
        return true;
    }

    static Result<void> runDecodeAt(Fixture &f, int pos) {
        const int vis = pos + 1;
        f.decode_len.copyFromHost(&vis, 1);
        f.rope_pos.copyFromHost(&pos, 1);
        f.cache->setAppendPos(f.cache->getSeqLen(f.seq_id), 0);
        auto r = f.layer->forward(f.hidden.data() + static_cast<size_t>(pos) * f.hidden_dim,
                                  *f.cache, f.seq_id, pos, f.decode_len.data(), f.rope_pos.data(),
                                  f.d_cos.data(), f.d_sin.data(), 0);
        if (r.isOk()) {
            auto adv = f.cache->advanceSeqLen(f.seq_id, 1);
            if (adv.isErr()) return Result<void>::err(adv.error());
        }
        return r;
    }

    static Result<void> runDecodeResult(Fixture &f, int step) {
        return runDecodeAt(f, kPrompt + step);
    }

    static std::vector<half> runDecode(Fixture &f, int step) {
        const int pos = kPrompt + step;
        auto      r = runDecodeResult(f, step);
        EXPECT_TRUE(r.isOk()) << r.error();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<half> out(static_cast<size_t>(f.hidden_dim));
        CUDA_CHECK(cudaMemcpy(out.data(), f.hidden.data() + static_cast<size_t>(pos) * f.hidden_dim,
                              static_cast<size_t>(f.hidden_dim) * sizeof(half),
                              cudaMemcpyDeviceToHost));
        return out;
    }

    static std::vector<half> decodeWithFreshFixture(const char *split, int step = 0) {
        ScopedEnv split_env("TLLM_ATTN_SPLITKV", split);
        Fixture   f;
        buildFixture(f);
        auto out = runDecode(f, step);
        freeModel(f);
        return out;
    }
};

// 未设置默认必须与显式 split=8 逐位相同，且 partial 工作区确实被覆写。
TEST_F(ContiguousSplitKvDispatchTest, DefaultUsesSplitKv8AndWritesPartials) {
    const auto unset = decodeWithFreshFixture(nullptr);
    const auto split8 = decodeWithFreshFixture("8");
    EXPECT_TRUE(bitwiseEqual(unset, split8))
        << "连续 KV decode 默认 split 应与显式 8 一致，max|diff|=" << maxAbsDiff(unset, split8);

    ScopedEnv split_env("TLLM_ATTN_SPLITKV", nullptr);
    Fixture   f;
    buildFixture(f);
    poisonPartial(f);
    runDecode(f, 0);
    EXPECT_TRUE(partialSlotsWritten(f, 8)) << "默认 split=8 未执行 partial kernel";
    freeModel(f);
}

// 长 visible（>=384）默认必须等价显式 split16 并写满 16 槽 partial。
TEST_F(ContiguousSplitKvDispatchTest, LongVisibleDefaultUsesSplitKv16AndWritesPartials) {
    auto run_long = [](const char *split) {
        ScopedEnv split_env("TLLM_ATTN_SPLITKV", split);
        Fixture   f;
        buildFixture(f, /*prompt_len=*/384, /*max_seq_len=*/512);
        const int pos = 384;
        auto      r = runDecodeAt(f, pos);
        EXPECT_TRUE(r.isOk()) << r.error();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<half> out(static_cast<size_t>(f.hidden_dim));
        CUDA_CHECK(cudaMemcpy(out.data(), f.hidden.data() + static_cast<size_t>(pos) * f.hidden_dim,
                              static_cast<size_t>(f.hidden_dim) * sizeof(half),
                              cudaMemcpyDeviceToHost));
        freeModel(f);
        return out;
    };

    const auto unset = run_long(nullptr);
    const auto split16 = run_long("16");
    EXPECT_TRUE(bitwiseEqual(unset, split16))
        << "visible=385 默认 split 应与显式 16 一致，max|diff|=" << maxAbsDiff(unset, split16);

    ScopedEnv split_env("TLLM_ATTN_SPLITKV", nullptr);
    Fixture   f;
    buildFixture(f, /*prompt_len=*/384, /*max_seq_len=*/512);
    poisonPartial(f);
    ASSERT_TRUE(runDecodeAt(f, 384).isOk());
    EXPECT_TRUE(partialSlotsWritten(f, 16)) << "长 visible 默认未执行 split16 partial kernel";
    freeModel(f);
}

// 0/1 都必须回退单遍：partial 工作区保持哨兵；两条路径层输出逐位相同。
TEST_F(ContiguousSplitKvDispatchTest, ZeroAndOneUseSinglePassAndDoNotTouchPartial) {
    const auto zero = decodeWithFreshFixture("0");
    const auto one = decodeWithFreshFixture("1");
    EXPECT_TRUE(bitwiseEqual(zero, one)) << maxAbsDiff(zero, one);

    for (const char *split : {"0", "1"}) {
        SCOPED_TRACE(std::string("TLLM_ATTN_SPLITKV=") + split);
        ScopedEnv split_env("TLLM_ATTN_SPLITKV", split);
        Fixture   f;
        buildFixture(f);
        poisonPartial(f);
        runDecode(f, 0);
        EXPECT_TRUE(partialAllSentinel(f)) << "单遍路径不得写 split-KV partial 工作区";
        freeModel(f);
    }
}

// 非法取值显式失败，不静默回退。
TEST_F(ContiguousSplitKvDispatchTest, InvalidSplitKvValueFailsLoudly) {
    for (const char *bad : {"abc", "8x", "99", "+4"}) {
        SCOPED_TRACE(std::string("TLLM_ATTN_SPLITKV=") + bad);
        ScopedEnv split_env("TLLM_ATTN_SPLITKV", bad);
        Fixture   f;
        buildFixture(f);
        auto r = runDecodeResult(f, 0);

        ASSERT_TRUE(r.isErr()) << "非法 TLLM_ATTN_SPLITKV 取值必须返回错误，不得静默回退";
        EXPECT_NE(r.error().find("TLLM_ATTN_SPLITKV"), std::string::npos) << r.error();
        freeModel(f);
    }
}

// split 与单遍不是逐位关系，但层输出差异应处在 kernel 级归约序噪声量级。
TEST_F(ContiguousSplitKvDispatchTest, SplitKvChangesNumericsOnlySlightlyVersusSinglePass) {
    const auto  single = decodeWithFreshFixture("1");
    const auto  split4 = decodeWithFreshFixture("4");
    const float diff = maxAbsDiff(single, split4);
    EXPECT_LT(diff, 2e-3f) << "split 与单遍的差异超出归约序噪声范围，疑似路由接错";
}

// prefill 不受开关影响：num_tokens>1 必须仍走原 prefill attention。
TEST_F(ContiguousSplitKvDispatchTest, SplitKvDoesNotAffectPrefill) {
    auto run_prefill = [](const char *split) {
        ScopedEnv split_env("TLLM_ATTN_SPLITKV", split);
        Fixture   f;
        buildFixture(f);
        std::vector<half> out(static_cast<size_t>(kPrompt) * f.hidden_dim);
        CUDA_CHECK(cudaMemcpy(out.data(), f.hidden.data(), out.size() * sizeof(half),
                              cudaMemcpyDeviceToHost));
        freeModel(f);
        return out;
    };

    const auto off = run_prefill("1");
    const auto on = run_prefill("4");
    EXPECT_TRUE(bitwiseEqual(off, on))
        << "prefill 不得受 split-KV 开关影响，max|diff|=" << maxAbsDiff(off, on);
}
