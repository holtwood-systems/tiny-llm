#include "tiny_llm/ffi.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

// ABI v3: 逐序列状态出参（本文件测试统一用共享缓冲）
static int seq_status[256];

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

// ── 合成 GGUF 构造 ─────────────────────────────────────────────
// 几何：hidden=128, layers=2, heads=4(GQA kv=2), head_dim=32,
// ffn=128, vocab=64, ctx=256。全部通过 validateModelConfig 与
// attention kernel 的 head_dim ∈ {32,64,128} 约束。
constexpr int kHidden = 896;
constexpr int kLayers = 24;
constexpr int kHeads = 14;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kKvDim = kKvHeads * kHeadDim; // 64
constexpr int kInter = 4864;
constexpr int kVocab = 32768;
constexpr int kCtxLen = 256;

constexpr uint32_t U32_TYPE = 4;
constexpr uint32_t F32_TYPE = 6;
constexpr uint32_t STR_TYPE = 8;
constexpr uint32_t ARR_TYPE = 9;
constexpr uint32_t F16_GGML = 1;

void pushU32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void pushU64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void pushStr(std::vector<uint8_t> &b, const std::string &s) {
    pushU64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void pushU32Kv(std::vector<uint8_t> &b, const std::string &key, uint32_t value) {
    pushStr(b, key);
    pushU32(b, U32_TYPE);
    pushU32(b, value);
}
void pushF32Kv(std::vector<uint8_t> &b, const std::string &key, float value) {
    pushStr(b, key);
    pushU32(b, F32_TYPE);
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    pushU32(b, bits);
}
void pushStrKv(std::vector<uint8_t> &b, const std::string &key, const std::string &value) {
    pushStr(b, key);
    pushU32(b, STR_TYPE);
    pushStr(b, value);
}

// 确定性伪随机权重：splitmix32 哈希 -> [-0.08, 0.08]。
uint16_t f16Bits(uint64_t i) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    const float     v = ((x & 0xFFFF) / 65535.0f - 0.5f) * 0.16f;
    const __half    h = __float2half(v);
    const uint16_t *p = reinterpret_cast<const uint16_t *>(&h);
    return *p;
}

std::vector<uint8_t> f16TensorData(size_t n, uint64_t seed_salt, float constant = 0.0f) {
    std::vector<uint8_t> d(n * 2);
    for (size_t i = 0; i < n; ++i) {
        uint16_t bits;
        if (constant != 0.0f) {
            const __half h = __float2half(constant);
            bits = *reinterpret_cast<const uint16_t *>(&h);
        } else {
            bits = f16Bits(seed_salt + i);
        }
        d[2 * i] = static_cast<uint8_t>(bits & 0xFF);
        d[2 * i + 1] = static_cast<uint8_t>(bits >> 8);
    }
    return d;
}

struct Tensor {
    std::string           name;
    std::vector<uint64_t> dims; // GGUF 序：dims[0] = 最内层（= 矩阵输入维）
    std::vector<uint8_t>  data;
};

Tensor mkTensor(std::string name, std::vector<uint64_t> dims, size_t n, uint64_t salt,
                float constant = 0.0f) {
    return {std::move(name), std::move(dims), f16TensorData(n, salt, constant)};
}

// 组装完整 GGUF v3 二进制：header → kv → tensor infos → 32B 对齐 data 区。
std::vector<uint8_t> buildGguf(const std::vector<Tensor> &tensors) {
    constexpr uint64_t   kAlign = 32;
    std::vector<uint8_t> b;
    pushU32(b, 0x46554747u); // "GGUF"
    pushU32(b, 3);           // version
    pushU64(b, tensors.size());
    constexpr uint64_t kKvCount = 10;
    pushU64(b, kKvCount);

    pushStrKv(b, "general.architecture", "qwen2");
    pushU32Kv(b, "qwen2.embedding_length", kHidden);
    pushU32Kv(b, "qwen2.block_count", kLayers);
    pushU32Kv(b, "qwen2.attention.head_count", kHeads);
    pushU32Kv(b, "qwen2.attention.head_count_kv", kKvHeads);
    pushU32Kv(b, "qwen2.context_length", kCtxLen);
    pushU32Kv(b, "qwen2.feed_forward_length", kInter);
    pushF32Kv(b, "qwen2.attention.layer_norm_rms_epsilon", 1e-5f);
    pushF32Kv(b, "qwen2.rope.freq_base", 10000.0f);
    // vocab_size 由 tokens 数组长度派生，必须 == kVocab
    pushStr(b, "tokenizer.ggml.tokens");
    pushU32(b, ARR_TYPE);
    pushU32(b, STR_TYPE);
    pushU64(b, kVocab);
    for (uint64_t i = 0; i < kVocab; ++i)
        pushStr(b, "t" + std::to_string(i));

    // tensor infos：offset 相对 data 区起点，逐个 32B 对齐
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        pushStr(b, t.name);
        pushU32(b, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims)
            pushU64(b, d);
        pushU32(b, F16_GGML);
        pushU64(b, offset);
        offset += t.data.size();
        offset = (offset + kAlign - 1) & ~(kAlign - 1);
    }

    // data 区起点按 32 对齐，再顺序写入 tensor 数据（保持声明的 offset）
    const size_t data_start = (b.size() + kAlign - 1) & ~(kAlign - 1);
    b.resize(data_start, 0);
    uint64_t cursor = 0;
    for (const auto &t : tensors) {
        b.insert(b.end(), t.data.begin(), t.data.end());
        cursor += t.data.size();
        const uint64_t next = (cursor + kAlign - 1) & ~(kAlign - 1);
        b.resize(b.size() + (next - cursor), 0);
        cursor = next;
    }
    return b;
}

// 2 层 qwen2 最小模型：每层 9 个必需 tensor + 全局 2 个。
// 无 output.weight → lm_head 走 tied token_embd 路径。
std::vector<uint8_t> syntheticModelGguf() {
    std::vector<Tensor> ts;
    uint64_t            salt = 1;
    auto                rnd = [&](std::string name, std::vector<uint64_t> dims, size_t n) {
        ts.push_back(mkTensor(std::move(name), std::move(dims), n, salt++ * 7919));
    };
    auto ones = [&](std::string name, uint64_t n) {
        ts.push_back(mkTensor(std::move(name), {n}, n, 0, 1.0f));
    };

    rnd("token_embd.weight", {kHidden, kVocab}, kHidden * kVocab);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ones(p + "attn_norm.weight", kHidden);
        rnd(p + "attn_q.weight", {kHidden, kHidden}, kHidden * kHidden);
        rnd(p + "attn_k.weight", {kHidden, kKvDim}, kHidden * kKvDim);
        rnd(p + "attn_v.weight", {kHidden, kKvDim}, kHidden * kKvDim);
        rnd(p + "attn_output.weight", {kHidden, kHidden}, kHidden * kHidden);
        ones(p + "ffn_norm.weight", kHidden);
        rnd(p + "ffn_gate.weight", {kHidden, kInter}, kHidden * kInter);
        rnd(p + "ffn_down.weight", {kInter, kHidden}, kInter * kHidden);
        rnd(p + "ffn_up.weight", {kHidden, kInter}, kHidden * kInter);
    }
    ones("output_norm.weight", kHidden);
    return buildGguf(ts);
}

std::string writeTempFile(const std::vector<uint8_t> &buf, const char *tag) {
    const std::string path =
        std::string("/tmp/tiny_llm_ffidisp_") + tag + "_" + std::to_string(::getpid()) + ".gguf";
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return "";
    }
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    f.close();
    return path;
}

// ── env 守护（dispatch 每次调用解析 env，不缓存，见 PR-3 设计）──
class EnvGuard {
  public:
    explicit EnvGuard(const char *name) : name_(name) {
        const char *v = std::getenv(name);
        if (v) {
            had_ = true;
            old_ = v;
        }
    }
    ~EnvGuard() { restore(); }
    void set(const char *v) { ::setenv(name_.c_str(), v, 1); }
    void unset() { ::unsetenv(name_.c_str()); }
    void restore() {
        if (had_) {
            ::setenv(name_.c_str(), old_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

  private:
    std::string name_, old_;
    bool        had_ = false;
};

// ── 固定输入：prefill 48 token（3 块）+ 20 步 decode ──
// decode 第 17 步（visible 65）跨进第 5 块：块表在 decode 期间增长，
// 正是生产路径的常态事件。
constexpr int kPromptLen = 48;
constexpr int kDecodeSteps = 20;
constexpr int kBlockSize = 16;
constexpr int kMaxBlocks = 32;
constexpr int kFeedToken = 7; // decode 步固定喂入（轨迹与 env 解耦）

std::vector<int> promptTokens() {
    std::vector<int> t(kPromptLen);
    for (int i = 0; i < kPromptLen; ++i)
        t[i] = static_cast<int>((i * 7 + 3) % kVocab);
    return t;
}
std::vector<int> promptPositions() {
    std::vector<int> p(kPromptLen);
    for (int i = 0; i < kPromptLen; ++i)
        p[i] = i;
    return p;
}

// 非连续物理块表：暴露"逻辑窗口 ≠ 物理布局"的取址差异
const std::vector<int> kBlocks = {7, 2, 11, 5, 9};

struct HandleDeleter {
    void operator()(TinyLlmHandle *h) const {
        if (h) tinyllm_free(h);
    }
};
using HandlePtr = std::unique_ptr<TinyLlmHandle, HandleDeleter>;

HandlePtr loadPaged(const char *path) {
    char           err[512] = {0};
    TinyLlmConfig  cfg = {0, 0, 0, 0, 0, 0, kBlockSize, 2, kMaxBlocks};
    TinyLlmHandle *h = tinyllm_load(path, &cfg, err, sizeof(err));
    if (h == nullptr) fprintf(stderr, "tinyllm_load failed: %s\n", err);
    return HandlePtr(h);
}


} // namespace


int main() {
    const std::string path = writeTempFile(syntheticModelGguf(), "bench");
    if (path.empty()) return 2;
    char err[512] = {0};
    TinyLlmConfig cfg = {0, 0, 0, 0, 0, 0, kBlockSize, 2, 512};
    TinyLlmHandle *raw = tinyllm_load(path.c_str(), &cfg, err, sizeof(err));
    if (!raw) { fprintf(stderr, "load failed: %s\n", err); return 2; }
    HandlePtr h(raw);
    setenv("TLLM_BATCH_DECODE", "1", 1);
    unsetenv("TLLM_FFI_CUDA_GRAPHS");

    constexpr int B = 8;
    constexpr int prompt_len = 448;
    constexpr int warmup = 4;
    constexpr int measured = 100;
    int seq_blocks[B][35];
    for (int s = 0; s < B; ++s)
        for (int b = 0; b < 35; ++b) seq_blocks[s][b] = s * 35 + b;

    auto prefill_all = [&]() {
        for (int s = 0; s < B; ++s) {
            if (tinyllm_allocate_sequence(h.get(), s, 256) != 0) return false;
            int sid[] = {s}, sl[] = {prompt_len}, nx = -1;
            unsigned char pre[] = {1};
            std::vector<int> prompt(prompt_len), pos(prompt_len);
            for (int i = 0; i < prompt_len; ++i) { prompt[i] = (i * 7 + s) % 1024; pos[i] = i; }
            int nb = prompt_len / kBlockSize;
            if (tinyllm_step(h.get(), sid, prompt.data(), pos.data(), sl, seq_blocks[s], &nb, pre,
                             1, &nx, nullptr, 0, seq_status) != 0) return false;
        }
        return true;
    };
    auto free_all = [&]() { for (int s = 0; s < B; ++s) tinyllm_free_sequence(h.get(), s); };
    auto batch_step = [&](int step) {
        int sids[B], toks[B], pos[B], lens[B], nbs[B], next[B];
        unsigned char dec[B];
        std::vector<int> flat;
        for (int s = 0; s < B; ++s) {
            sids[s] = s; toks[s] = 7; pos[s] = prompt_len + step; lens[s] = 1; dec[s] = 0;
            nbs[s] = (pos[s] + 1 + kBlockSize - 1) / kBlockSize;
            for (int b = 0; b < nbs[s]; ++b) flat.push_back(seq_blocks[s][b]);
            next[s] = -1;
        }
        return tinyllm_step(h.get(), sids, toks, pos, lens, flat.data(), nbs, dec, B, next,
                            nullptr, 0, seq_status);
    };

    if (!prefill_all()) { fprintf(stderr, "prefill failed\n"); return 3; }
    for (int i = 0; i < warmup; ++i) {
        if (batch_step(i) != 0) { fprintf(stderr, "warmup step %d failed\n", i); return 4; }
    }
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = warmup; i < warmup + measured; ++i) {
        if (batch_step(i) != 0) { fprintf(stderr, "measured step %d failed\n", i); return 5; }
    }
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("ffi_batch8_vocab32768_steps,total_ms,ms_per_step\n%d,%.6f,%.6f\n", measured, ms, ms / measured);
    free_all();
    std::remove(path.c_str());
    return 0;
}
