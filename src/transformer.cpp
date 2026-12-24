#include "tiny_llm/transformer.h"
#include "attention.cuh"
#include "elementwise.cuh"
#include "paged_kv.cuh"
#include "qkv_epilogue.cuh"
#include "qkv_fused_append.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"
#include "tiny_llm/cuda_utils.h"
#include "tiny_llm/logger.h"
#include "tiny_llm/validator.h"
#include "w8a16_matmul.cuh"
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace tiny_llm {

namespace {

// ── 分页 decode 的 runtime dispatch 开关（TLLM-P0-004 PR-3）──────────────────
//
// TLLM_PAGED_ATTENTION = auto | legacy | direct（大小写不敏感）：
//   legacy —— decode 走 gather + 连续 attention（历史路径）
//   direct —— decode 直接按 pool + block table 寻址（attention_decode_paged）
//   auto   —— 当前等价于 direct。设计包 §7（Q8）已取消"按几何自动回落"那条分支：
//             它不可达也不可测（smem 上限需要 head_dim > 7800 才触发）。保留该取值
//             是为了将来出现真实可达的支持边界时不必改调用方。
//
// 默认（未设置）= direct（auto 当前等价 direct）：RTX 4090/5070 Ti sweep 后，
// direct+splitkv=8 相对 legacy 单遍在全测量 shape 更快。显式 legacy 仍是回退路径。
//
// 不做进程级缓存：每次调用解析（约 20 ns，无堆分配），使 setenv 在测试中即时生效，
// 无需为测试暴露 reset seam。该解析只在 paged 路径上执行。
enum class PagedAttentionMode { Legacy, Direct };

bool asciiIEquals(const char *a, const char *b) {
    while (*a != '\0' && *b != '\0') {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
        const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

// 显式选择 legacy 时提示一次，使 benchmark / 结果包能区分"到底跑了哪条路"。
void warnLegacyOnce() {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        TLLM_WARN("TLLM_PAGED_ATTENTION=legacy: decode 走 legacy gather 路径（direct 被显式关闭）");
    }
}

// 未识别取值显式失败，不静默回退（G5：不得吞掉配置错误）。
Result<PagedAttentionMode> resolvePagedAttentionMode() {
    const char *raw = std::getenv("TLLM_PAGED_ATTENTION");
    if (raw == nullptr || *raw == '\0') {
        return Result<PagedAttentionMode>::ok(PagedAttentionMode::Direct);
    }
    if (asciiIEquals(raw, "legacy")) {
        warnLegacyOnce();
        return Result<PagedAttentionMode>::ok(PagedAttentionMode::Legacy);
    }
    if (asciiIEquals(raw, "direct") || asciiIEquals(raw, "auto")) {
        return Result<PagedAttentionMode>::ok(PagedAttentionMode::Direct);
    }
    return Result<PagedAttentionMode>::err("TLLM_PAGED_ATTENTION: unrecognized value \"" +
                                           std::string(raw) +
                                           "\" (expected auto | legacy | direct)");
}

// ── split-KV decode 的开关（TLLM-ATTN-SPLITKV）──────────────────────────────
//
// TLLM_ATTN_SPLITKV = <num_splits>：
//   未设置 / 空 → 使用调用方给定默认；0 / 1 → 走**单遍入口**，与今天逐位相同，且不额外多一次
//   combine launch； 2 .. kAttnMaxSplits  → 走 split-KV 入口（partial 写 ws_->attn_partial）。
// 其它取值（非数字、超过上界）显式报错，不静默回退（G5）。
//
// 只接受纯十进制数字：strtol 的宽松解析（"8abc"、" 8"、"+8"）会把拼写错误当成合法值吞掉。
// 每次调用解析（约 20 ns、无堆分配），使 setenv 在测试中即时生效、无需为测试暴露 reset
// seam；partial 缓冲按 kAttnMaxSplits 预分配，因此运行中改值不会越界。
Result<int> resolveAttnSplitKv(int default_splits) {
    const char *raw = std::getenv("TLLM_ATTN_SPLITKV");
    if (raw == nullptr || *raw == '\0') {
        return Result<int>::ok(default_splits);
    }
    for (const char *p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return Result<int>::err(std::string("TLLM_ATTN_SPLITKV: unrecognized value \"") + raw +
                                    "\" (expected an integer in [0, " +
                                    std::to_string(kAttnMaxSplits) + "])");
        }
    }
    const long value = std::strtol(raw, nullptr, 10);
    if (value < 0 || value > kAttnMaxSplits) {
        return Result<int>::err("TLLM_ATTN_SPLITKV: value " + std::string(raw) +
                                " out of range [0, " + std::to_string(kAttnMaxSplits) + "]");
    }
    return Result<int>::ok(value < 2 ? 1 : static_cast<int>(value));
}

bool tryFusedQKVProjection(const TransformerWeights &weights, const half *x, half *q, half *k,
                           half *v, int rows, int q_dim, int kv_dim, int hidden_dim,
                           cudaStream_t stream) {
    if (weights.wq.group_size != weights.wk.group_size ||
        weights.wq.group_size != weights.wv.group_size) {
        return false;
    }
    return kernels::w8a16_matmul3_same_input_transposed(
        x, weights.wq.data_t, weights.wq.scales_t, q, q_dim, weights.wk.data_t, weights.wk.scales_t,
        k, kv_dim, weights.wv.data_t, weights.wv.scales_t, v, kv_dim, rows, hidden_dim,
        weights.wq.group_size, stream);
}

bool tryFusedQKVLaneInputProjection(const TransformerWeights &weights, const half *x_p, half *q,
                                    half *k, half *v, int rows, int q_dim, int kv_dim,
                                    int hidden_dim, cudaStream_t stream) {
    if (weights.wq.group_size != weights.wk.group_size ||
        weights.wq.group_size != weights.wv.group_size) {
        return false;
    }
    return kernels::w8a16_matmul3_same_input_laneinput_permuted(
        x_p, weights.wq.data_t, weights.wq.scales_t, q, q_dim, weights.wk.data_t,
        weights.wk.scales_t, k, kv_dim, weights.wv.data_t, weights.wv.scales_t, v, kv_dim, rows,
        hidden_dim, weights.wq.group_size, stream);
}

bool tryFusedGateUpProjection(const TransformerWeights &weights, const half *x, half *gate,
                              half *up, int rows, int intermediate_dim, int hidden_dim,
                              cudaStream_t stream) {
    if (weights.w1.group_size != weights.w3.group_size) return false;
    return kernels::w8a16_matmul2_same_input_transposed(
        x, weights.w1.data_t, weights.w1.scales_t, gate, intermediate_dim, weights.w3.data_t,
        weights.w3.scales_t, up, intermediate_dim, rows, hidden_dim, weights.w1.group_size, stream);
}

bool tryFusedGateUpSiluProjection(const TransformerWeights &weights, const half *x, half *gate,
                                  half *gate_permuted, int rows, int intermediate_dim,
                                  int hidden_dim, bool pair_output, cudaStream_t stream) {
    if (weights.w1.group_size != weights.w3.group_size) return false;
    if (gate_permuted != nullptr) {
        if (pair_output) {
            return kernels::w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
                x, weights.w1.data_t, weights.w1.scales_t, weights.w3.data_t, weights.w3.scales_t,
                gate, gate_permuted, intermediate_dim, rows, hidden_dim, weights.w1.group_size,
                stream);
        }
        return kernels::w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
            x, weights.w1.data_t, weights.w1.scales_t, weights.w3.data_t, weights.w3.scales_t, gate,
            gate_permuted, intermediate_dim, rows, hidden_dim, weights.w1.group_size, stream);
    }
    return kernels::w8a16_matmul2_silu_mul_same_input_permuted(
        x, weights.w1.data_t, weights.w1.scales_t, weights.w3.data_t, weights.w3.scales_t, gate,
        intermediate_dim, rows, hidden_dim, weights.w1.group_size, stream);
}

bool tryFusedGateUpSiluLaneInputProjection(const TransformerWeights &weights, const half *x_p,
                                           half *gate, half *gate_permuted, int rows,
                                           int intermediate_dim, int hidden_dim, bool pair_output,
                                           cudaStream_t stream) {
    if (weights.w1.group_size != weights.w3.group_size) return false;
    if (gate_permuted != nullptr) {
        if (pair_output) {
            return kernels::w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
                x_p, weights.w1.data_t, weights.w1.scales_t, weights.w3.data_t, weights.w3.scales_t,
                gate, gate_permuted, intermediate_dim, rows, hidden_dim, weights.w1.group_size,
                stream);
        }
        return kernels::w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
            x_p, weights.w1.data_t, weights.w1.scales_t, weights.w3.data_t, weights.w3.scales_t,
            gate, gate_permuted, intermediate_dim, rows, hidden_dim, weights.w1.group_size, stream);
    }
    return kernels::w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
        x_p, weights.w1.data_t, weights.w1.scales_t, weights.w3.data_t, weights.w3.scales_t, gate,
        intermediate_dim, rows, hidden_dim, weights.w1.group_size, stream);
}

bool isCc12() {
    static const int cc_major = [] {
        int device = 0;
        int major = 0;
        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) ==
                cudaSuccess) {
            return major;
        }
        return 0;
    }();
    return cc_major == 12;
}

bool isSupportedLaneInputSmallM(int rows) {
    // 生产实测 M=1/2 的 pack+GEMV 净收益为负；只有 M=4/8 的 input 向量读取
    // 收益足以覆盖 pack 成本（见 down-input lane-permutation 证据报告）。
    return rows == 4 || rows == 8;
}

bool isLaneInputDownCandidate(const TransformerWeights &weights, int rows, int intermediate_dim) {
    return isCc12() && isSupportedLaneInputSmallM(rows) && (intermediate_dim % 128) == 0 &&
           (weights.w2.group_size % 128) == 0 && weights.w2.data != nullptr &&
           weights.w2.scales != nullptr && weights.w2.data_t != nullptr &&
           weights.w2.scales_t != nullptr;
}

bool isPairInputDownCandidate(const TransformerWeights &weights, int rows, int intermediate_dim) {
    return isLaneInputDownCandidate(weights, rows, intermediate_dim) &&
           (intermediate_dim % 256) == 0;
}

bool isLaneInputOProjectionCandidate(const TransformerWeights &weights, int rows, int q_dim) {
    return isCc12() && isSupportedLaneInputSmallM(rows) && (q_dim % 128) == 0 &&
           (weights.wo.group_size % 128) == 0 && weights.wo.data != nullptr &&
           weights.wo.scales != nullptr && weights.wo.data_t != nullptr &&
           weights.wo.scales_t != nullptr;
}

bool isLaneInputGateUpCandidate(const TransformerWeights &weights, int rows, int hidden_dim) {
    return isCc12() && isSupportedLaneInputSmallM(rows) && (hidden_dim % 128) == 0 &&
           weights.w1.group_size == weights.w3.group_size && (weights.w1.group_size % 128) == 0 &&
           weights.w1.data != nullptr && weights.w1.scales != nullptr &&
           weights.w1.data_t != nullptr && weights.w1.scales_t != nullptr &&
           weights.w3.data != nullptr && weights.w3.scales != nullptr &&
           weights.w3.data_t != nullptr && weights.w3.scales_t != nullptr;
}

bool isLaneInputQKVCandidate(const TransformerWeights &weights, int rows, int hidden_dim) {
    return isCc12() && isSupportedLaneInputSmallM(rows) && (hidden_dim % 128) == 0 &&
           weights.wq.group_size == weights.wk.group_size &&
           weights.wq.group_size == weights.wv.group_size && (weights.wq.group_size % 128) == 0 &&
           weights.wq.data != nullptr && weights.wq.scales != nullptr &&
           weights.wq.data_t != nullptr && weights.wq.scales_t != nullptr &&
           weights.wk.data != nullptr && weights.wk.scales != nullptr &&
           weights.wk.data_t != nullptr && weights.wk.scales_t != nullptr &&
           weights.wv.data != nullptr && weights.wv.scales != nullptr &&
           weights.wv.data_t != nullptr && weights.wv.scales_t != nullptr;
}

void addQKVBiases(const TransformerWeights &weights, half *q, half *k, half *v, int rows, int q_dim,
                  int kv_dim, cudaStream_t stream) {
    if (weights.wq_bias != nullptr && weights.wk_bias != nullptr && weights.wv_bias != nullptr) {
        kernels::add_bias_qkv_inplace(q, weights.wq_bias, k, weights.wk_bias, v, weights.wv_bias,
                                      rows, q_dim, kv_dim, stream);
        return;
    }
    if (weights.wq_bias != nullptr) {
        kernels::add_bias_inplace(q, weights.wq_bias, rows, q_dim, stream);
    }
    if (weights.wk_bias != nullptr) {
        kernels::add_bias_inplace(k, weights.wk_bias, rows, kv_dim, stream);
    }
    if (weights.wv_bias != nullptr) {
        kernels::add_bias_inplace(v, weights.wv_bias, rows, kv_dim, stream);
    }
}

} // namespace

void LayerWorkspace::allocate(const ModelConfig &config) {
    if (allocated) return;

    int    max_tokens = config.max_seq_len; // Support full sequence in prefill
    size_t hidden_size = static_cast<size_t>(max_tokens) * config.hidden_dim;
    size_t qkv_size = static_cast<size_t>(max_tokens) * config.num_heads * config.head_dim;
    size_t kv_size = static_cast<size_t>(max_tokens) * config.num_kv_heads * config.head_dim;
    size_t ffn_size = static_cast<size_t>(max_tokens) * config.intermediate_dim;

    try {
        CUDA_CHECK(cudaMalloc(&norm_output, hidden_size * sizeof(half)));
        // norm laneinput scratch 只服务 small-M batch decode fast path；不按
        // prefill 全序列分配。standard norm_output 仍是所有 fallback 的权威输入。
        CUDA_CHECK(cudaMalloc(&norm_output_perm,
                              static_cast<size_t>(8) * config.hidden_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&q_buf, qkv_size * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&k_buf, kv_size * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&v_buf, kv_size * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&attn_output, hidden_size * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&attn_buf, hidden_size * sizeof(half)));
        // attention output lane-permuted scratch 只服务 small-M batch decode fast path，
        // 与 ffn_gate_perm 一样不按 prefill 全序列分配。
        CUDA_CHECK(cudaMalloc(&attn_buf_perm, static_cast<size_t>(8) * config.num_heads *
                                                  config.head_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&ffn_gate, ffn_size * sizeof(half)));
        // lane/pair-permuted input 只服务 small-M decode fast path（M<=8），不给 prefill
        // 全序列复制一份大 scratch。
        CUDA_CHECK(cudaMalloc(&ffn_gate_perm,
                              static_cast<size_t>(8) * config.intermediate_dim * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&ffn_up, ffn_size * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&ffn_output, hidden_size * sizeof(half)));

        // split-KV partial：按 kAttnMaxSplits 上界一次性分配（运行时改值不越界），
        // kernel 内部零分配。缺失此分配时 splitkv 入口的 nullptr 防御检查会静默
        // 返回，attn_buf 残留陈旧数据——FFI 级差分测试会暴露为 logit 漂移。
        attn_partial_rows = 8; // FFI batch decode 固定上行数；非连续/超限仍走逐行 fallback
        CUDA_CHECK(cudaMalloc(&attn_partial, static_cast<size_t>(attn_partial_rows) *
                                                 config.num_heads * kAttnMaxSplits *
                                                 (2 + config.head_dim) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&attn_combine_counters, static_cast<size_t>(attn_partial_rows) *
                                                          config.num_heads * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(attn_combine_counters, 0,
                              static_cast<size_t>(attn_partial_rows) * config.num_heads *
                                  sizeof(unsigned int)));
        // cudaMemset 对 device memory 并不保证 host-side 同步；counter 是 fused fan-in 的
        // 跨 block 协议状态，必须确认初始化完成后再把 workspace 交给任意 stream 使用。
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (...) {
        // 修复：中途任一 cudaMalloc 失败时释放已分配指针再重抛。allocated
        // 尚未置位，析构路径的 free() 会因早退检查跳过，必须在此手动清理，
        // 否则已分配的 GPU 内存随异常永久泄漏。
        auto cleanup = [](half *&ptr) {
            if (ptr) {
                cudaFree(ptr);
                ptr = nullptr;
            }
        };
        cleanup(norm_output);
        cleanup(norm_output_perm);
        cleanup(q_buf);
        cleanup(k_buf);
        cleanup(v_buf);
        cleanup(attn_output);
        cleanup(attn_buf);
        cleanup(attn_buf_perm);
        cleanup(ffn_gate);
        cleanup(ffn_gate_perm);
        cleanup(ffn_up);
        cleanup(ffn_output);
        if (attn_partial) {
            cudaFree(attn_partial);
            attn_partial = nullptr;
        }
        if (attn_combine_counters) {
            cudaFree(attn_combine_counters);
            attn_combine_counters = nullptr;
        }
        throw;
    }

    if (std::getenv("TLLM_DEBUG_ZERO")) {
        cudaMemset(norm_output, 0, hidden_size * sizeof(half));
        cudaMemset(norm_output_perm, 0, static_cast<size_t>(8) * config.hidden_dim * sizeof(half));
        cudaMemset(q_buf, 0, qkv_size * sizeof(half));
        cudaMemset(k_buf, 0, kv_size * sizeof(half));
        cudaMemset(v_buf, 0, kv_size * sizeof(half));
        cudaMemset(attn_output, 0, hidden_size * sizeof(half));
        cudaMemset(attn_buf, 0, hidden_size * sizeof(half));
        cudaMemset(attn_buf_perm, 0,
                   static_cast<size_t>(8) * config.num_heads * config.head_dim * sizeof(half));
        cudaMemset(ffn_gate, 0, ffn_size * sizeof(half));
        cudaMemset(ffn_gate_perm, 0,
                   static_cast<size_t>(8) * config.intermediate_dim * sizeof(half));
        cudaMemset(ffn_up, 0, ffn_size * sizeof(half));
        cudaMemset(ffn_output, 0, hidden_size * sizeof(half));
    }

    max_batch_tokens = max_tokens;
    allocated = true;
}

void LayerWorkspace::free() {
    if (!allocated) return;

    auto safe_free = [](half *&ptr) {
        if (ptr) {
            cudaError_t err = cudaFree(ptr);
            if (err != cudaSuccess) {
                fprintf(stderr, "CUDA error in LayerWorkspace::free: %s\n",
                        cudaGetErrorString(err));
            }
            ptr = nullptr;
        }
    };
    safe_free(norm_output);
    safe_free(norm_output_perm);
    safe_free(q_buf);
    safe_free(k_buf);
    safe_free(v_buf);
    safe_free(attn_output);
    safe_free(attn_buf);
    safe_free(attn_buf_perm);
    safe_free(ffn_gate);
    safe_free(ffn_gate_perm);
    safe_free(ffn_up);
    safe_free(ffn_output);
    if (attn_partial) {
        cudaError_t err = cudaFree(attn_partial);
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA error in LayerWorkspace::free: %s\n", cudaGetErrorString(err));
        }
        attn_partial = nullptr;
    }
    if (attn_combine_counters) {
        cudaError_t err = cudaFree(attn_combine_counters);
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA error in LayerWorkspace::free: %s\n", cudaGetErrorString(err));
        }
        attn_combine_counters = nullptr;
    }

    attn_partial_rows = 0;
    max_batch_tokens = 0;
    allocated = false;
}

TransformerLayer::TransformerLayer(int layer_idx, const TransformerWeights &weights,
                                   const ModelConfig &config, LayerWorkspace *workspace)
    : layer_idx_(layer_idx), weights_(weights), config_(config), ws_(workspace) {}

TransformerLayer::~TransformerLayer() {} // workspace 由引擎统一管理

// 注意：本类不可复制也不可移动——weights_/config_ 是 const 引用成员，移动语义
// 无法重绑定它们（旧版移动赋值只更新 layer_idx_/ws_，会静默产生指向错误权重
// 的对象）。所有调用方均以 unique_ptr 持有（make_unique 原地构造），无需移动。

Result<void> TransformerLayer::forward(half *hidden_states, KVCacheManager &kv_cache, int seq_id,
                                       int position, const int *decode_len, const int *rope_pos,
                                       const float *rope_cos, const float *rope_sin,
                                       cudaStream_t stream) {
    // Input validation
    auto ptr_result = Validator::validateNotNull(hidden_states, "hidden_states");
    if (ptr_result.isErr()) {
        TLLM_ERROR("forward: {}", ptr_result.error());
        return ptr_result;
    }

    if (position < 0 || position >= config_.max_seq_len) {
        TLLM_ERROR("forward: invalid position {} for layer {}, max_seq_len={}", position,
                   layer_idx_, config_.max_seq_len);
        return Result<void>::err("forward: invalid position " + std::to_string(position) +
                                 " for layer " + std::to_string(layer_idx_));
    }

    if (!kv_cache.hasSequence(seq_id)) {
        TLLM_ERROR("forward: invalid seq_id {} for layer {}", seq_id, layer_idx_);
        return Result<void>::err("forward: invalid seq_id " + std::to_string(seq_id) +
                                 " for layer " + std::to_string(layer_idx_));
    }

    // Single token decode
    return runLayer(hidden_states, kv_cache, seq_id, position, 1, decode_len, rope_pos, rope_cos,
                    rope_sin, stream);
}

Result<void> TransformerLayer::forwardPrefill(half *hidden_states, KVCacheManager &kv_cache,
                                              int seq_id, int seq_len, const int *rope_pos,
                                              const float *rope_cos, const float *rope_sin,
                                              cudaStream_t stream) {
    // Input validation
    auto ptr_result = Validator::validateNotNull(hidden_states, "hidden_states");
    if (ptr_result.isErr()) {
        TLLM_ERROR("forwardPrefill: {}", ptr_result.error());
        return ptr_result;
    }

    if (seq_len <= 0) {
        TLLM_ERROR("forwardPrefill: invalid seq_len {}", seq_len);
        return Result<void>::err("forwardPrefill: invalid seq_len " + std::to_string(seq_len));
    }

    if (seq_len > config_.max_seq_len) {
        TLLM_ERROR("forwardPrefill: seq_len {} exceeds max_seq_len {}", seq_len,
                   config_.max_seq_len);
        return Result<void>::err("forwardPrefill: seq_len " + std::to_string(seq_len) +
                                 " exceeds max_seq_len " + std::to_string(config_.max_seq_len));
    }

    if (!kv_cache.hasSequence(seq_id)) {
        TLLM_ERROR("forwardPrefill: invalid seq_id {}", seq_id);
        return Result<void>::err("forwardPrefill: invalid seq_id " + std::to_string(seq_id));
    }

    // Multiple tokens prefill
    return runLayer(hidden_states, kv_cache, seq_id, 0, seq_len, nullptr, rope_pos, rope_cos,
                    rope_sin, stream);
}

Result<void> TransformerLayer::forwardPaged(half *hidden_states, const PagedKVCacheView &kv,
                                            int num_tokens, const int *rope_pos,
                                            const float *rope_cos, const float *rope_sin,
                                            cudaStream_t stream) {
    // Input validation
    auto ptr_result = Validator::validateNotNull(hidden_states, "hidden_states");
    if (ptr_result.isErr()) {
        TLLM_ERROR("forwardPaged: {}", ptr_result.error());
        return ptr_result;
    }
    if (num_tokens <= 0) {
        TLLM_ERROR("forwardPaged: invalid num_tokens {}", num_tokens);
        return Result<void>::err("forwardPaged: invalid num_tokens " + std::to_string(num_tokens));
    }
    // Paged KV 视图校验：指针非空、几何合法、位置不越界
    if (kv.k_pool == nullptr || kv.v_pool == nullptr || kv.block_table == nullptr ||
        kv.k_scratch == nullptr || kv.v_scratch == nullptr) {
        TLLM_ERROR("forwardPaged: null paged KV pointer for layer {}", layer_idx_);
        return Result<void>::err("forwardPaged: null paged KV pointer for layer " +
                                 std::to_string(layer_idx_));
    }
    if (kv.visible_blocks <= 0 || kv.block_size <= 0 || kv.max_num_blocks <= 0 ||
        kv.max_visible_tokens <= 0) {
        TLLM_ERROR("forwardPaged: invalid paged KV geometry for layer {}", layer_idx_);
        return Result<void>::err("forwardPaged: invalid paged KV geometry for layer " +
                                 std::to_string(layer_idx_));
    }
    if (kv.position < 0 || kv.position + num_tokens > kv.max_visible_tokens) {
        TLLM_ERROR("forwardPaged: position {} + num_tokens {} exceeds max_visible_tokens {}",
                   kv.position, num_tokens, kv.max_visible_tokens);
        return Result<void>::err("forwardPaged: position exceeds max_visible_tokens");
    }
    // 块表长度 contract（TLLM-P0-002）：可见 token 数由 decode/prefill 分支决定，
    // visible_blocks 必须足以寻址全部可见 token，否则 paged_gather_blocks 会越界
    // 读 block_table（未定义行为）。与 src/ffi.cpp 的 need_blocks 检查同源。
    const int visible_tokens =
        (num_tokens == 1 && kv.decode_len != nullptr) ? (kv.position + 1) : num_tokens;
    const int required_blocks = (visible_tokens + kv.block_size - 1) / kv.block_size;
    if (kv.visible_blocks < required_blocks) {
        TLLM_ERROR("forwardPaged: visible_blocks {} < required {} (visible {} / block_size {})",
                   kv.visible_blocks, required_blocks, visible_tokens, kv.block_size);
        return Result<void>::err("forwardPaged: block table too short");
    }

    // Attention sublayer with residual: x = x + attention(rms_norm(x))
    rmsNorm(hidden_states, weights_.rms_att_weight, ws_->norm_output, num_tokens, stream);
    auto attn_result = attentionPaged(ws_->norm_output, ws_->attn_output, kv, num_tokens, rope_pos,
                                      rope_cos, rope_sin, stream);
    if (attn_result.isErr()) {
        return attn_result;
    }
    kernels::add_rmsnorm_inplace(hidden_states, ws_->attn_output, weights_.rms_ffn_weight,
                                 ws_->norm_output, num_tokens, config_.hidden_dim,
                                 config_.rms_norm_eps, stream);

    // FFN sublayer with residual: x = x + ffn(rms_norm(x))
    feedForwardResidual(ws_->norm_output, hidden_states, num_tokens, stream);

    return Result<void>::ok();
}

Result<void> TransformerLayer::forwardPagedBatch(half *hidden_states, const PagedKVCacheView *views,
                                                 int batch, const int *d_rope_positions,
                                                 const float *rope_cos, const float *rope_sin,
                                                 cudaStream_t stream) {
    auto ptr_result = Validator::validateNotNull(hidden_states, "hidden_states");
    if (ptr_result.isErr()) {
        TLLM_ERROR("forwardPagedBatch: {}", ptr_result.error());
        return ptr_result;
    }
    if (views == nullptr || batch <= 0 || batch > ws_->max_batch_tokens ||
        d_rope_positions == nullptr) {
        return Result<void>::err("forwardPagedBatch: invalid batch args");
    }
    const int hidden_dim = config_.hidden_dim;
    const int q_dim = config_.num_heads * config_.head_dim;
    const int kv_dim = config_.num_kv_heads * config_.head_dim;

    // 行校验：host 预校验可在进入层计算前按行归因；batch 内任何行非法即
    // 整体失败（调用方据此把本批各行标记失败，不株连其它序列）。
    for (int r = 0; r < batch; ++r) {
        const PagedKVCacheView &kv = views[r];
        if (kv.k_pool == nullptr || kv.v_pool == nullptr || kv.block_table == nullptr ||
            kv.k_scratch == nullptr || kv.v_scratch == nullptr || kv.decode_len == nullptr) {
            return Result<void>::err("forwardPagedBatch: null paged pointer at row " +
                                     std::to_string(r));
        }
        if (kv.visible_blocks <= 0 || kv.block_size <= 0 || kv.max_num_blocks <= 0 ||
            kv.max_visible_tokens <= 0) {
            return Result<void>::err("forwardPagedBatch: invalid geometry at row " +
                                     std::to_string(r));
        }
        if (kv.position < 0 || kv.position + 1 > kv.max_visible_tokens) {
            return Result<void>::err("forwardPagedBatch: position at row " + std::to_string(r));
        }
        const int required_blocks = (kv.position + 1 + kv.block_size - 1) / kv.block_size;
        if (kv.visible_blocks < required_blocks) {
            return Result<void>::err("forwardPagedBatch: block table too short at row " +
                                     std::to_string(r));
        }
        if (r > 0 &&
            (kv.k_pool != views[0].k_pool || kv.v_pool != views[0].v_pool ||
             kv.k_scratch != views[0].k_scratch || kv.v_scratch != views[0].v_scratch ||
             kv.block_size != views[0].block_size || kv.max_num_blocks != views[0].max_num_blocks ||
             kv.max_visible_tokens != views[0].max_visible_tokens)) {
            return Result<void>::err("forwardPagedBatch: inconsistent shared fields at row " +
                                     std::to_string(r));
        }
    }
    const PagedKVCacheView &kv0 = views[0];

    bool         contiguous_block_tables = true;
    bool         contiguous_decode_len = true;
    bool         same_visible_blocks = true;
    const auto   base_bt = reinterpret_cast<std::uintptr_t>(kv0.block_table);
    const auto   base_len = reinterpret_cast<std::uintptr_t>(kv0.decode_len);
    const size_t bt_stride_bytes = static_cast<size_t>(kv0.max_num_blocks) * sizeof(int);
    for (int r = 1; r < batch; ++r) {
        if (reinterpret_cast<std::uintptr_t>(views[r].block_table) !=
            base_bt + static_cast<size_t>(r) * bt_stride_bytes) {
            contiguous_block_tables = false;
        }
        if (reinterpret_cast<std::uintptr_t>(views[r].decode_len) !=
            base_len + static_cast<size_t>(r) * sizeof(int)) {
            contiguous_decode_len = false;
        }
        if (views[r].visible_blocks != kv0.visible_blocks) {
            same_visible_blocks = false;
        }
        if (!contiguous_block_tables && !contiguous_decode_len) break;
    }

    // decode 取址与 split 开关与 forwardPaged 同一来源；非法取值显式失败。
    const auto mode_result = resolvePagedAttentionMode();
    if (mode_result.isErr()) {
        return Result<void>::err(mode_result.error());
    }
    const bool use_direct = mode_result.value() == PagedAttentionMode::Direct;
    // B=8 有14个 qhead；RTX 5070 Ti 为70 SM，split5 的 14×5=70 blocks 正好一波，
    // 比 split4 的56 blocks（14 SM 空闲）更快；split6 的84 blocks 会形成第二波。
    // 只在 env 未设置且确实走 batched fused split-KV 的 B=8 路径默认5；B=2/4、
    // 非 contiguous fallback、scalar/continuous/legacy 保持原默认。显式 env 始终覆盖。
    const bool batch_attention_layout = use_direct && contiguous_block_tables &&
                                        contiguous_decode_len && same_visible_blocks &&
                                        batch <= ws_->attn_partial_rows;
    const int  default_splits = !use_direct ? 1 : ((batch_attention_layout && batch == 8) ? 5 : 8);
    const auto split_result = resolveAttnSplitKv(default_splits);
    if (split_result.isErr()) {
        return Result<void>::err(split_result.error());
    }
    const bool   use_split = split_result.value() > 1;
    const int    num_splits = split_result.value();
    const float  scale = 1.0f / std::sqrt(static_cast<float>(config_.head_dim));
    const size_t layer_stride = static_cast<size_t>(kv0.max_num_blocks) *
                                static_cast<size_t>(kv0.block_size) * static_cast<size_t>(kv_dim);
    half *k_pool_layer = kv0.k_pool + layer_idx_ * layer_stride;
    half *v_pool_layer = kv0.v_pool + layer_idx_ * layer_stride;

    // Attention sublayer：x = x + attention(rms_norm(x))，投影/FFN 按
    // [batch, *] 批量；RoPE/scatter/attention 逐行保持序列隔离。
    const bool use_qkv_laneinput = isLaneInputQKVCandidate(weights_, batch, hidden_dim);
    bool       qkv_norm_perm_ready = false;
    if (use_qkv_laneinput) {
        qkv_norm_perm_ready = kernels::rmsnorm_dualwrite(
            hidden_states, weights_.rms_att_weight, ws_->norm_output, ws_->norm_output_perm, batch,
            hidden_dim, config_.rms_norm_eps, stream);
    }
    if (!qkv_norm_perm_ready) {
        rmsNorm(hidden_states, weights_.rms_att_weight, ws_->norm_output, batch, stream);
    }
    const half *x = ws_->norm_output;
    // Batch decode 的 epilogue 融合要求全量 Qwen2 attention bias 且块表行连续；
    // 否则保留 bias -> RoPE -> scatter 的原串行链（含逐行回退）。
    const bool use_fused_epilogue = weights_.wq_bias != nullptr && weights_.wk_bias != nullptr &&
                                    weights_.wv_bias != nullptr && contiguous_block_tables &&
                                    (config_.head_dim % 2) == 0;
    bool fused_qkv_epilogue_done = false;
    if (qkv_norm_perm_ready && use_fused_epilogue &&
        weights_.wq.group_size == weights_.wk.group_size &&
        weights_.wq.group_size == weights_.wv.group_size) {
        fused_qkv_epilogue_done = kernels::fused_qkv_projection_rope_scatter_batch(
            ws_->norm_output_perm, weights_.wq.data_t, weights_.wq.scales_t, weights_.wk.data_t,
            weights_.wk.scales_t, weights_.wv.data_t, weights_.wv.scales_t, weights_.wq_bias,
            weights_.wk_bias, weights_.wv_bias, rope_cos, rope_sin, d_rope_positions, ws_->q_buf,
            k_pool_layer, v_pool_layer, kv0.block_table, kv0.max_num_blocks, config_.num_heads,
            config_.num_kv_heads, config_.head_dim, kv0.block_size, kv0.max_num_blocks, batch,
            hidden_dim, weights_.wq.group_size, stream);
    }
    if (!fused_qkv_epilogue_done) {
        bool fused_qkv_done = false;
        if (qkv_norm_perm_ready) {
            fused_qkv_done = tryFusedQKVLaneInputProjection(
                weights_, ws_->norm_output_perm, ws_->q_buf, ws_->k_buf, ws_->v_buf, batch, q_dim,
                kv_dim, hidden_dim, stream);
        }
        if (!fused_qkv_done &&
            !tryFusedQKVProjection(weights_, x, ws_->q_buf, ws_->k_buf, ws_->v_buf, batch, q_dim,
                                   kv_dim, hidden_dim, stream)) {
            kernels::w8a16_matmul_permuted(
                x, weights_.wq.data, weights_.wq.scales, weights_.wq.data_t, weights_.wq.scales_t,
                ws_->q_buf, batch, q_dim, hidden_dim, weights_.wq.group_size, stream);
            kernels::w8a16_matmul_permuted(
                x, weights_.wk.data, weights_.wk.scales, weights_.wk.data_t, weights_.wk.scales_t,
                ws_->k_buf, batch, kv_dim, hidden_dim, weights_.wk.group_size, stream);
            kernels::w8a16_matmul_permuted(
                x, weights_.wv.data, weights_.wv.scales, weights_.wv.data_t, weights_.wv.scales_t,
                ws_->v_buf, batch, kv_dim, hidden_dim, weights_.wv.group_size, stream);
        }
        if (use_fused_epilogue) {
            kernels::qkv_bias_rope_scatter_batch(
                ws_->q_buf, weights_.wq_bias, ws_->k_buf, weights_.wk_bias, ws_->v_buf,
                weights_.wv_bias, rope_cos, rope_sin, batch, d_rope_positions, k_pool_layer,
                v_pool_layer, kv0.block_table, kv0.max_num_blocks, config_.num_heads,
                config_.num_kv_heads, config_.head_dim, kv0.block_size, kv0.max_num_blocks, stream);
        } else {
            addQKVBiases(weights_, ws_->q_buf, ws_->k_buf, ws_->v_buf, batch, q_dim, kv_dim,
                         stream);
            // RoPE：逐 token 绝对位置（device int[batch]），一次调用覆盖全部行。
            kernels::apply_rope_inplace_per_token_positions(
                ws_->q_buf, ws_->k_buf, rope_cos, rope_sin, batch, d_rope_positions,
                config_.num_heads, config_.num_kv_heads, config_.head_dim, stream);

            if (contiguous_block_tables) {
                kernels::paged_scatter_blocks_kv_batch_dev(
                    ws_->k_buf, k_pool_layer, ws_->v_buf, v_pool_layer, kv0.block_table, batch,
                    kv0.max_num_blocks, d_rope_positions, kv0.block_size, kv_dim,
                    kv0.max_num_blocks, stream);
            }
        }
    }

    const bool use_batch_attention = batch_attention_layout && use_split;
    // attn_buf_perm 只在本步 batch fused attention 实际执行时由 combine epilogue 刷新；
    // 逐行 fallback/prefill/非 conforming shape 均不得消费它。
    const bool use_oproj_laneinput =
        use_batch_attention && isLaneInputOProjectionCandidate(weights_, batch, q_dim);
    if (use_batch_attention) {
        if (use_oproj_laneinput) {
            kernels::attention_decode_paged_splitkv_batch_fused_dualwrite(
                ws_->q_buf, k_pool_layer, v_pool_layer, kv0.block_table, ws_->attn_buf,
                ws_->attn_buf_perm, scale, batch, config_.num_heads, config_.num_kv_heads,
                config_.head_dim, kv0.decode_len, kv0.block_size, kv0.max_num_blocks,
                kv0.visible_blocks, kv0.max_num_blocks, ws_->attn_partial,
                ws_->attn_combine_counters, num_splits, stream);
        } else {
            kernels::attention_decode_paged_splitkv_batch_fused(
                ws_->q_buf, k_pool_layer, v_pool_layer, kv0.block_table, ws_->attn_buf, scale,
                batch, config_.num_heads, config_.num_kv_heads, config_.head_dim, kv0.decode_len,
                kv0.block_size, kv0.max_num_blocks, kv0.visible_blocks, kv0.max_num_blocks,
                ws_->attn_partial, ws_->attn_combine_counters, num_splits, stream);
        }
    }

    for (int r = 0; r < batch; ++r) {
        const PagedKVCacheView &kv = views[r];
        const half             *q_row = ws_->q_buf + static_cast<size_t>(r) * q_dim;
        half                   *k_row = ws_->k_buf + static_cast<size_t>(r) * kv_dim;
        half                   *v_row = ws_->v_buf + static_cast<size_t>(r) * kv_dim;
        half                   *attn_row = ws_->attn_buf + static_cast<size_t>(r) * hidden_dim;

        if (!contiguous_block_tables) {
            kernels::paged_scatter_blocks_kv_dev(k_row, k_pool_layer, v_row, v_pool_layer,
                                                 kv.block_table, 1, d_rope_positions + r,
                                                 kv.block_size, kv_dim, kv.max_num_blocks, stream);
        }
        if (use_direct) {
            if (use_split) {
                if (!use_batch_attention) {
                    kernels::attention_decode_paged_splitkv_fused(
                        q_row, k_pool_layer, v_pool_layer, kv.block_table, attn_row, scale,
                        config_.num_heads, config_.num_kv_heads, config_.head_dim, kv.decode_len,
                        kv.block_size, kv.max_num_blocks, kv.visible_blocks, ws_->attn_partial,
                        ws_->attn_combine_counters, num_splits, stream);
                }
            } else {
                kernels::attention_decode_paged(
                    q_row, k_pool_layer, v_pool_layer, kv.block_table, attn_row, scale,
                    config_.num_heads, config_.num_kv_heads, config_.head_dim, kv.decode_len,
                    kv.block_size, kv.max_num_blocks, kv.visible_blocks, stream);
            }
        } else {
            kernels::paged_gather_blocks_kv_dev(kv.k_scratch, k_pool_layer, kv.v_scratch,
                                                v_pool_layer, kv.block_table, kv.decode_len,
                                                kv.block_size, kv_dim, kv.max_num_blocks,
                                                kv.max_visible_tokens, stream);
            if (use_split) {
                kernels::attention_decode_splitkv_fused(
                    q_row, kv.k_scratch, kv.v_scratch, attn_row, scale, config_.num_heads,
                    config_.num_kv_heads, kv.decode_len, config_.head_dim, ws_->attn_partial,
                    ws_->attn_combine_counters, num_splits, stream);
            } else {
                kernels::attention_decode(q_row, kv.k_scratch, kv.v_scratch, attn_row, scale,
                                          config_.num_heads, config_.num_kv_heads, kv.decode_len,
                                          config_.head_dim, stream);
            }
        }
    }
    bool oproj_done = false;
    if (use_oproj_laneinput) {
        oproj_done = kernels::w8a16_matmul_laneinput_permuted(
            ws_->attn_buf_perm, weights_.wo.data, weights_.wo.scales, weights_.wo.data_t,
            weights_.wo.scales_t, ws_->attn_output, batch, hidden_dim, q_dim,
            weights_.wo.group_size, stream);
    }
    if (!oproj_done) {
        kernels::w8a16_matmul_permuted(ws_->attn_buf, weights_.wo.data, weights_.wo.scales,
                                       weights_.wo.data_t, weights_.wo.scales_t, ws_->attn_output,
                                       batch, hidden_dim, q_dim, weights_.wo.group_size, stream);
    }
    const bool use_gateup_laneinput = isLaneInputGateUpCandidate(weights_, batch, hidden_dim);
    bool       norm_perm_ready = false;
    if (use_gateup_laneinput) {
        norm_perm_ready = kernels::add_rmsnorm_inplace_dualwrite(
            hidden_states, ws_->attn_output, weights_.rms_ffn_weight, ws_->norm_output,
            ws_->norm_output_perm, batch, hidden_dim, config_.rms_norm_eps, stream);
    }
    if (!norm_perm_ready) {
        kernels::add_rmsnorm_inplace(hidden_states, ws_->attn_output, weights_.rms_ffn_weight,
                                     ws_->norm_output, batch, hidden_dim, config_.rms_norm_eps,
                                     stream);
    }

    // FFN sublayer：x = x + ffn(rms_norm(x))
    feedForwardResidual(ws_->norm_output, hidden_states, batch, stream,
                        norm_perm_ready ? ws_->norm_output_perm : nullptr);

    return Result<void>::ok();
}

Result<void> TransformerLayer::runLayer(half *hidden_states, KVCacheManager &kv_cache, int seq_id,
                                        int position, int num_tokens, const int *decode_len,
                                        const int *rope_pos, const float *rope_cos,
                                        const float *rope_sin, cudaStream_t stream) {
    const int hidden_dim = config_.hidden_dim;

    // Attention sublayer with residual: x = x + attention(rms_norm(x))
    rmsNorm(hidden_states, weights_.rms_att_weight, ws_->norm_output, num_tokens, stream);
    auto attn_result = attention(ws_->norm_output, ws_->attn_output, kv_cache, seq_id, position,
                                 num_tokens, decode_len, rope_pos, rope_cos, rope_sin, stream);
    if (attn_result.isErr()) {
        return attn_result;
    }
    kernels::add_rmsnorm_inplace(hidden_states, ws_->attn_output, weights_.rms_ffn_weight,
                                 ws_->norm_output, num_tokens, hidden_dim, config_.rms_norm_eps,
                                 stream);

    // FFN sublayer with residual: x = x + ffn(rms_norm(x))
    feedForwardResidual(ws_->norm_output, hidden_states, num_tokens, stream);

    return Result<void>::ok();
}

Result<void> TransformerLayer::attention(const half *x, half *output, KVCacheManager &kv_cache,
                                         int seq_id, int position, int num_tokens,
                                         const int *decode_len, const int *rope_pos,
                                         const float *rope_cos, const float *rope_sin,
                                         cudaStream_t stream) {
    int hidden_dim = config_.hidden_dim;
    int num_heads = config_.num_heads;
    int num_kv_heads = config_.num_kv_heads;
    int head_dim = config_.head_dim;
    // 修复：每个投影必须用自己的 group_size 反量化 scale 索引。此前 wk/wv/wo
    // 复用 wq 的值，一旦各张量 group_size 不同（重量化/异构量化），scale 行号
    // (k/group) 整体错位，K/V/输出静默错误。
    // position 仅用于 continuous decode 的 host 侧默认 split 选择；实际 RoPE/可见长度
    // 仍由 device rope_pos/decode_len 提供（graph 重放前置）。

    // 连续 KV 的单 token decode 与 paged 版本同型：全量 Qwen2 bias + device 位置齐全时，
    // 可融合 projection+epilogue 直接写 q_buf 与 KV pool；否则保留 projection +
    // qkv_bias_rope_append_decode / 串行链 fallback。
    const bool use_fused_epilogue = weights_.wq_bias != nullptr && weights_.wk_bias != nullptr &&
                                    weights_.wv_bias != nullptr && rope_pos != nullptr &&
                                    kv_cache.appendPosDevicePtr() != nullptr && num_tokens == 1 &&
                                    decode_len != nullptr && (head_dim % 2) == 0;

    half *k_cache = nullptr;
    half *v_cache = nullptr;
    if (use_fused_epilogue) {
        auto space_result = kv_cache.validateAppendSpace(seq_id, num_tokens);
        if (space_result.isErr()) {
            TLLM_ERROR("attention: append space validation failed for layer {}: {}", layer_idx_,
                       space_result.error());
            return space_result;
        }
        auto cache_result = kv_cache.getCacheChecked(seq_id, layer_idx_);
        if (cache_result.isErr()) {
            TLLM_ERROR("attention: failed to get cache pointers for layer {}: {}", layer_idx_,
                       cache_result.error());
            return Result<void>::err(cache_result.error());
        }
        auto cache_pair = cache_result.value();
        k_cache = cache_pair.first;
        v_cache = cache_pair.second;
    }

    bool fused_qkv_epilogue_done = false;
    if (use_fused_epilogue && weights_.wq.group_size == weights_.wk.group_size &&
        weights_.wq.group_size == weights_.wv.group_size) {
        fused_qkv_epilogue_done = kernels::fused_qkv_projection_rope_append(
            x, weights_.wq.data_t, weights_.wq.scales_t, weights_.wk.data_t, weights_.wk.scales_t,
            weights_.wv.data_t, weights_.wv.scales_t, weights_.wq_bias, weights_.wk_bias,
            weights_.wv_bias, rope_cos, rope_sin, rope_pos, ws_->q_buf, k_cache, v_cache,
            kv_cache.appendPosDevicePtr(), num_heads, num_kv_heads, head_dim, hidden_dim,
            weights_.wq.group_size, stream);
    }

    if (!fused_qkv_epilogue_done) {
        // Q projection: [num_tokens, hidden_dim] @ [hidden_dim, num_heads * head_dim]
        // 任务 C1：传转置布局（data_t/scales_t），M==1 decode 时走 coalesced 快路径。
        if (!tryFusedQKVProjection(weights_, x, ws_->q_buf, ws_->k_buf, ws_->v_buf, num_tokens,
                                   num_heads * head_dim, num_kv_heads * head_dim, hidden_dim,
                                   stream)) {
            kernels::w8a16_matmul_permuted(x, weights_.wq.data, weights_.wq.scales,
                                           weights_.wq.data_t, weights_.wq.scales_t, ws_->q_buf,
                                           num_tokens, num_heads * head_dim, hidden_dim,
                                           weights_.wq.group_size, stream);

            // K projection: [num_tokens, hidden_dim] @ [hidden_dim, num_kv_heads *
            // head_dim]
            kernels::w8a16_matmul_permuted(x, weights_.wk.data, weights_.wk.scales,
                                           weights_.wk.data_t, weights_.wk.scales_t, ws_->k_buf,
                                           num_tokens, num_kv_heads * head_dim, hidden_dim,
                                           weights_.wk.group_size, stream);

            // V projection: [num_tokens, hidden_dim] @ [hidden_dim, num_kv_heads *
            // head_dim]
            kernels::w8a16_matmul_permuted(x, weights_.wv.data, weights_.wv.scales,
                                           weights_.wv.data_t, weights_.wv.scales_t, ws_->v_buf,
                                           num_tokens, num_kv_heads * head_dim, hidden_dim,
                                           weights_.wv.group_size, stream);
        }

        if (use_fused_epilogue) {
            kernels::qkv_bias_rope_append_decode(
                ws_->q_buf, weights_.wq_bias, ws_->k_buf, weights_.wk_bias, ws_->v_buf,
                weights_.wv_bias, rope_cos, rope_sin, rope_pos, k_cache, v_cache,
                kv_cache.appendPosDevicePtr(), num_heads, num_kv_heads, head_dim, stream);
        } else {
            // Qwen2 系 attention bias：q = x@Wq^T + bq（bias 在 RoPE 之前加）
            addQKVBiases(weights_, ws_->q_buf, ws_->k_buf, ws_->v_buf, num_tokens,
                         num_heads * head_dim, num_kv_heads * head_dim, stream);

            // TLLM-003: Apply RoPE to Q and K after projection, before KV append.
            // Q: [num_tokens, Hq, D], K: [num_tokens, Hkv, D]
            // 起始位置由 device int 提供（graph 重放前置）；decode 为当前 token 绝对
            // 位置，prefill 为 0。
            kernels::apply_rope_inplace(ws_->q_buf, ws_->k_buf, rope_cos, rope_sin, num_tokens,
                                        rope_pos, num_heads, num_kv_heads, head_dim, stream);

            // Get KV cache pointers
            auto fallback_cache = kv_cache.getCache(seq_id, layer_idx_);
            k_cache = fallback_cache.first;
            v_cache = fallback_cache.second;

            // Append new K, V to cache（device 写位置版本，CUDA Graph 重放前置）
            auto append_result =
                kv_cache.appendKV(seq_id, layer_idx_, ws_->k_buf, ws_->v_buf, num_tokens,
                                  kv_cache.appendPosDevicePtr(), stream);
            if (append_result.isErr()) {
                TLLM_ERROR("attention: appendKV failed for layer {}: {}", layer_idx_,
                           append_result.error());
                return append_result;
            }
        }
    }

    // Compute attention
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (num_tokens == 1 && decode_len != nullptr) {
        // Decode：appendKV() writes the current token into cache but does not make it
        // visible via getSeqLen() until the caller advances once after all layers.
        // visible_len 由 device 端 int 提供（CUDA Graph 重放前置条件），
        // 其值在 decodeStep 中设为 current_seq_len + 1。
        // continuous decode：env 未设置时按 host position+1（visible_len）选择默认；
        // visible>=384 时 split16 在 RTX 5070 Ti 长窗口更快，短窗口保留 split8。
        // 显式 TLLM_ATTN_SPLITKV 始终覆盖；0/1 回退单遍。
        const int  default_splits = (position + 1 >= 384) ? 16 : 8;
        const auto split_result = resolveAttnSplitKv(default_splits);
        if (split_result.isErr()) {
            TLLM_ERROR("attention: {}", split_result.error());
            return Result<void>::err(split_result.error());
        }
        if (split_result.value() > 1) {
            kernels::attention_decode_splitkv_fused(
                ws_->q_buf, k_cache, v_cache, ws_->attn_buf, scale, num_heads, num_kv_heads,
                decode_len, head_dim, ws_->attn_partial, ws_->attn_combine_counters,
                split_result.value(), stream);
        } else {
            kernels::attention_decode(ws_->q_buf, k_cache, v_cache, ws_->attn_buf, scale, num_heads,
                                      num_kv_heads, decode_len, head_dim, stream);
        }
    } else {
        // Prefill: full attention with causal mask over the current token batch.
        // 注意：单 token prefill（seq_len==1）也会走到这里（decode_len 为
        // nullptr），此时 attention_prefill(seq_len=1) 与 attention_decode(1)
        // 数值等价（softmax 只有一个位置）。
        kernels::attention_prefill(ws_->q_buf, ws_->k_buf, ws_->v_buf, ws_->attn_buf, scale,
                                   num_heads, num_kv_heads, num_tokens, head_dim, stream);
    }

    // Output projection: 注意力输出在 attn_buf（独立缓冲，避免就地 matmul 覆盖输入）
    kernels::w8a16_matmul_permuted(ws_->attn_buf, weights_.wo.data, weights_.wo.scales,
                                   weights_.wo.data_t, weights_.wo.scales_t, output, num_tokens,
                                   hidden_dim, num_heads * head_dim, weights_.wo.group_size,
                                   stream);

    return Result<void>::ok();
}

Result<void> TransformerLayer::attentionPaged(const half *x, half *output,
                                              const PagedKVCacheView &kv, int num_tokens,
                                              const int *rope_pos, const float *rope_cos,
                                              const float *rope_sin, cudaStream_t stream) {
    int hidden_dim = config_.hidden_dim;
    int num_heads = config_.num_heads;
    int num_kv_heads = config_.num_kv_heads;
    int head_dim = config_.head_dim;
    int kv_dim = num_kv_heads * head_dim;

    // Q/K/V projection（与 attention() 完全一致，含 w8a16 transposed 快路径；
    // group_size 各用各的，见 attention() 内说明）
    if (!tryFusedQKVProjection(weights_, x, ws_->q_buf, ws_->k_buf, ws_->v_buf, num_tokens,
                               num_heads * head_dim, kv_dim, hidden_dim, stream)) {
        kernels::w8a16_matmul_permuted(x, weights_.wq.data, weights_.wq.scales, weights_.wq.data_t,
                                       weights_.wq.scales_t, ws_->q_buf, num_tokens,
                                       num_heads * head_dim, hidden_dim, weights_.wq.group_size,
                                       stream);
        kernels::w8a16_matmul_permuted(x, weights_.wk.data, weights_.wk.scales, weights_.wk.data_t,
                                       weights_.wk.scales_t, ws_->k_buf, num_tokens, kv_dim,
                                       hidden_dim, weights_.wk.group_size, stream);
        kernels::w8a16_matmul_permuted(x, weights_.wv.data, weights_.wv.scales, weights_.wv.data_t,
                                       weights_.wv.scales_t, ws_->v_buf, num_tokens, kv_dim,
                                       hidden_dim, weights_.wv.group_size, stream);
    }

    // 本层 pool 偏移：layer_idx_ * max_num_blocks * block_size * kv_dim
    const size_t layer_stride = static_cast<size_t>(kv.max_num_blocks) *
                                static_cast<size_t>(kv.block_size) * static_cast<size_t>(kv_dim);
    half *k_pool_layer = kv.k_pool + layer_idx_ * layer_stride;
    half *v_pool_layer = kv.v_pool + layer_idx_ * layer_stride;

    // Qwen2 全量 attention bias + device scatter/decode 长度齐全时，decode epilogue 用
    // 单 kernel 完成 bias/RoPE/scatter；缺任一 bias、prefill 或走 host 标量位置时保留
    // 原串行链（prefill attention 仍直接消费连续 k/v scratch）。
    const bool use_fused_epilogue = weights_.wq_bias != nullptr && weights_.wk_bias != nullptr &&
                                    weights_.wv_bias != nullptr && rope_pos != nullptr &&
                                    kv.position_dev != nullptr && kv.decode_len != nullptr &&
                                    num_tokens == 1 && (head_dim % 2) == 0;
    if (use_fused_epilogue) {
        kernels::qkv_bias_rope_scatter(ws_->q_buf, weights_.wq_bias, ws_->k_buf, weights_.wk_bias,
                                       ws_->v_buf, weights_.wv_bias, rope_cos, rope_sin, num_tokens,
                                       rope_pos, kv.position_dev, k_pool_layer, v_pool_layer,
                                       kv.block_table, num_heads, num_kv_heads, head_dim,
                                       kv.block_size, kv.max_num_blocks, stream);
    } else {
        // Qwen2 系 attention bias（RoPE 之前加）
        addQKVBiases(weights_, ws_->q_buf, ws_->k_buf, ws_->v_buf, num_tokens,
                     num_heads * head_dim, kv_dim, stream);

        // RoPE（起始位置由 device int 提供；decode 为绝对位置，prefill 为 0）
        kernels::apply_rope_inplace(ws_->q_buf, ws_->k_buf, rope_cos, rope_sin, num_tokens,
                                    rope_pos, num_heads, num_kv_heads, head_dim, stream);

        // 把本步 K/V scatter 进 pool。position_dev 非空（decode graph 可重放路径）时
        // 位置从 device int 读取；host 标量路径保留给 prefill 与非 graph 调用方。
        if (kv.position_dev != nullptr) {
            kernels::paged_scatter_blocks_kv_dev(ws_->k_buf, k_pool_layer, ws_->v_buf, v_pool_layer,
                                                 kv.block_table, num_tokens, kv.position_dev,
                                                 kv.block_size, kv_dim, kv.max_num_blocks, stream);
        } else {
            kernels::paged_scatter_blocks_kv(ws_->k_buf, k_pool_layer, ws_->v_buf, v_pool_layer,
                                             kv.block_table, num_tokens, kv.position, kv.block_size,
                                             kv_dim, kv.max_num_blocks, stream);
        }
    }

    // 可见长度：prefill = num_tokens；decode（num_tokens==1 && decode_len）=
    // kv.position + 1（与 *kv.decode_len 一致）。
    const bool is_decode = (num_tokens == 1 && kv.decode_len != nullptr);
    const int  visible = is_decode ? (kv.position + 1) : num_tokens;

    // decode 的取址策略由 TLLM_PAGED_ATTENTION 决定；非法取值在入口显式失败，
    // 不静默回退。prefill 一律保留 legacy 路径（设计包 §1 non-goals）。
    const auto mode_result = resolvePagedAttentionMode();
    if (mode_result.isErr()) {
        TLLM_ERROR("attentionPaged: {}", mode_result.error());
        return Result<void>::err(mode_result.error());
    }
    const bool use_direct = is_decode && mode_result.value() == PagedAttentionMode::Direct;

    // split-KV 开关（TLLM-ATTN-SPLITKV）；非法取值同样在入口显式失败。
    // 只作用于 decode：prefill 的并行轴是 query 位置，不在本设计范围。
    const auto split_result = resolveAttnSplitKv(use_direct ? 8 : 1);
    if (split_result.isErr()) {
        TLLM_ERROR("attentionPaged: {}", split_result.error());
        return Result<void>::err(split_result.error());
    }
    const bool use_split = is_decode && split_result.value() > 1;

    // Attention
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (use_direct) {
        // direct：直接从物理 pool + block table 寻址，跳过 gather。可见长度走 device
        // int（CUDA Graph 可捕获）；块表长度用 visible_blocks，forwardPaged 已校验其
        // 足以覆盖可见 token。
        if (use_split) {
            kernels::attention_decode_paged_splitkv_fused(
                ws_->q_buf, k_pool_layer, v_pool_layer, kv.block_table, ws_->attn_buf, scale,
                num_heads, num_kv_heads, head_dim, kv.decode_len, kv.block_size, kv.max_num_blocks,
                kv.visible_blocks, ws_->attn_partial, ws_->attn_combine_counters,
                split_result.value(), stream);
        } else {
            kernels::attention_decode_paged(ws_->q_buf, k_pool_layer, v_pool_layer, kv.block_table,
                                            ws_->attn_buf, scale, num_heads, num_kv_heads, head_dim,
                                            kv.decode_len, kv.block_size, kv.max_num_blocks,
                                            kv.visible_blocks, stream);
        }
    } else {
        // legacy：把可见区间 gather 到 scratch（连续布局），供连续 attention 使用。
        // decode graph 路径（position_dev 非空）可见长度从 device int 读，
        // grid 按 max_visible_tokens 满配发射；prefill / 非 graph 走 host 路径。
        if (kv.position_dev != nullptr && kv.decode_len != nullptr) {
            kernels::paged_gather_blocks_kv_dev(kv.k_scratch, k_pool_layer, kv.v_scratch,
                                                v_pool_layer, kv.block_table, kv.decode_len,
                                                kv.block_size, kv_dim, kv.max_num_blocks,
                                                kv.max_visible_tokens, stream);
        } else {
            kernels::paged_gather_blocks_kv(kv.k_scratch, k_pool_layer, kv.v_scratch, v_pool_layer,
                                            kv.block_table, visible, kv.block_size, kv_dim,
                                            kv.max_num_blocks, stream);
        }
        if (is_decode) {
            // decode：单 query 对已 gather 的可见 K/V；可见长度由 device int 提供
            if (use_split) {
                kernels::attention_decode_splitkv_fused(
                    ws_->q_buf, kv.k_scratch, kv.v_scratch, ws_->attn_buf, scale, num_heads,
                    num_kv_heads, kv.decode_len, head_dim, ws_->attn_partial,
                    ws_->attn_combine_counters, split_result.value(), stream);
            } else {
                kernels::attention_decode(ws_->q_buf, kv.k_scratch, kv.v_scratch, ws_->attn_buf,
                                          scale, num_heads, num_kv_heads, kv.decode_len, head_dim,
                                          stream);
            }
        } else {
            // prefill：因果掩码全量注意力（gather 回读与 scatter 内容一致）
            kernels::attention_prefill(ws_->q_buf, kv.k_scratch, kv.v_scratch, ws_->attn_buf, scale,
                                       num_heads, num_kv_heads, num_tokens, head_dim, stream);
        }
    }

    // Output projection
    kernels::w8a16_matmul_permuted(ws_->attn_buf, weights_.wo.data, weights_.wo.scales,
                                   weights_.wo.data_t, weights_.wo.scales_t, output, num_tokens,
                                   hidden_dim, num_heads * head_dim, weights_.wo.group_size,
                                   stream);

    return Result<void>::ok();
}

void TransformerLayer::feedForward(const half *x, half *output, int num_tokens,
                                   cudaStream_t stream) {
    feedForwardPreDown(x, num_tokens, stream, false);
    feedForwardDown(output, num_tokens, stream);
}

void TransformerLayer::feedForwardResidual(const half *x, half *hidden_states, int num_tokens,
                                           cudaStream_t stream, const half *x_lane_permuted) {
    const bool gate_perm_ready = feedForwardPreDown(x, num_tokens, stream, true, x_lane_permuted);

    const int hidden_dim = config_.hidden_dim;
    const int intermediate_dim = config_.intermediate_dim;
    // small-M batch decode：优先直接消费 gate/up+SiLU producer 双写的 permuted
    // scratch；K%256==0 时该 scratch 是 pair-wide 布局，否则保留 128-group lane 布局。
    // producer 未走双写 fast path 时保留对应独立 pack fallback。原 ffn_gate standard
    // 布局始终存在，任一分流不支持时仍可无损回退原 matmul+add 链。
    const bool pairinput_candidate =
        isPairInputDownCandidate(weights_, num_tokens, intermediate_dim);
    const bool laneinput_candidate =
        !pairinput_candidate && isLaneInputDownCandidate(weights_, num_tokens, intermediate_dim);
    if (pairinput_candidate) {
        const bool perm_input_ready = gate_perm_ready || kernels::w8a16_pack_input_pairwide(
                                                             ws_->ffn_gate, ws_->ffn_gate_perm,
                                                             num_tokens, intermediate_dim, stream);
        if (perm_input_ready &&
            kernels::w8a16_matmul_pairinput_permuted_residual(
                ws_->ffn_gate_perm, weights_.w2.data, weights_.w2.scales, weights_.w2.data_t,
                weights_.w2.scales_t, hidden_states, num_tokens, hidden_dim, intermediate_dim,
                weights_.w2.group_size, stream)) {
            return;
        }
    } else if (laneinput_candidate) {
        const bool perm_input_ready =
            gate_perm_ready ||
            kernels::w8a16_pack_input_lane_permuted(ws_->ffn_gate, ws_->ffn_gate_perm, num_tokens,
                                                    intermediate_dim, stream);
        if (perm_input_ready &&
            kernels::w8a16_matmul_laneinput_permuted_residual(
                ws_->ffn_gate_perm, weights_.w2.data, weights_.w2.scales, weights_.w2.data_t,
                weights_.w2.scales_t, hidden_states, num_tokens, hidden_dim, intermediate_dim,
                weights_.w2.group_size, stream)) {
            return;
        }
    }
    if (kernels::w8a16_matmul_permuted_residual(ws_->ffn_gate, weights_.w2.data, weights_.w2.scales,
                                                weights_.w2.data_t, weights_.w2.scales_t,
                                                hidden_states, num_tokens, hidden_dim,
                                                intermediate_dim, weights_.w2.group_size, stream)) {
        return;
    }

    feedForwardDown(ws_->ffn_output, num_tokens, stream);
    kernels::add_inplace(hidden_states, ws_->ffn_output, num_tokens * hidden_dim, stream);
}

bool TransformerLayer::feedForwardPreDown(const half *x, int num_tokens, cudaStream_t stream,
                                          bool allow_permuted, const half *x_lane_permuted) {
    int hidden_dim = config_.hidden_dim;
    int intermediate_dim = config_.intermediate_dim;
    // 修复：group_size 各用各的（同 attention() 内说明）

    // SwiGLU FFN:
    // gate = silu(x @ w1)
    // up = x @ w3
    // output = (gate * up) @ w2

    // Gate/up projection + SiLU-mul。fast small-M permuted 路径可把 elementwise
    // epilogue 并入同一个 kernel；不支持时保留原 fused/separate projection + silu 链。
    const bool write_pair_permuted =
        allow_permuted && isPairInputDownCandidate(weights_, num_tokens, intermediate_dim);
    const bool write_lane_permuted =
        allow_permuted && !write_pair_permuted &&
        isLaneInputDownCandidate(weights_, num_tokens, intermediate_dim);
    const bool write_permuted = write_pair_permuted || write_lane_permuted;
    half      *gate_permuted = write_permuted ? ws_->ffn_gate_perm : nullptr;
    if (x_lane_permuted != nullptr &&
        tryFusedGateUpSiluLaneInputProjection(weights_, x_lane_permuted, ws_->ffn_gate,
                                              gate_permuted, num_tokens, intermediate_dim,
                                              hidden_dim, write_pair_permuted, stream)) {
        return write_permuted;
    }
    if (tryFusedGateUpSiluProjection(weights_, x, ws_->ffn_gate, gate_permuted, num_tokens,
                                     intermediate_dim, hidden_dim, write_pair_permuted, stream)) {
        return write_permuted;
    }

    // Gate projection: [num_tokens, hidden_dim] @ [hidden_dim, intermediate_dim]
    if (!tryFusedGateUpProjection(weights_, x, ws_->ffn_gate, ws_->ffn_up, num_tokens,
                                  intermediate_dim, hidden_dim, stream)) {
        kernels::w8a16_matmul_permuted(x, weights_.w1.data, weights_.w1.scales, weights_.w1.data_t,
                                       weights_.w1.scales_t, ws_->ffn_gate, num_tokens,
                                       intermediate_dim, hidden_dim, weights_.w1.group_size,
                                       stream);

        // Up projection: [num_tokens, hidden_dim] @ [hidden_dim, intermediate_dim]
        kernels::w8a16_matmul_permuted(x, weights_.w3.data, weights_.w3.scales, weights_.w3.data_t,
                                       weights_.w3.scales_t, ws_->ffn_up, num_tokens,
                                       intermediate_dim, hidden_dim, weights_.w3.group_size,
                                       stream);
    }

    // SiLU activation and element-wise multiply
    kernels::silu_mul_inplace(ws_->ffn_gate, ws_->ffn_up, num_tokens * intermediate_dim, stream);
    return false;
}

void TransformerLayer::feedForwardDown(half *output, int num_tokens, cudaStream_t stream) {
    const int hidden_dim = config_.hidden_dim;
    const int intermediate_dim = config_.intermediate_dim;

    // Down projection: [num_tokens, intermediate_dim] @ [intermediate_dim,
    // hidden_dim]
    kernels::w8a16_matmul_permuted(ws_->ffn_gate, weights_.w2.data, weights_.w2.scales,
                                   weights_.w2.data_t, weights_.w2.scales_t, output, num_tokens,
                                   hidden_dim, intermediate_dim, weights_.w2.group_size, stream);
}

void TransformerLayer::rmsNorm(const half *x, const half *weight, half *output, int num_tokens,
                               cudaStream_t stream) {
    kernels::rmsnorm(x, weight, output, num_tokens, config_.hidden_dim, config_.rms_norm_eps,
                     stream);
}

} // namespace tiny_llm
