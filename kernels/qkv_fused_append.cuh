#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tiny_llm {
namespace kernels {

// M=1 continuous decode：融合 permuted QKV 投影、bias、RoPE 与连续 KV append。
// 输入/权重/数值契约与 w8a16_matmul3_same_input_transposed(M=1) +
// qkv_bias_rope_append_decode 完全相同；仅对 cc12、K%128==0、group_size%128==0、
// 指针齐全且 head_dim 偶数启用，返回 false 表示调用方应走原 fallback 链。
bool fused_qkv_projection_rope_append(const half *input, const int8_t *q_weight_p,
                                      const half *q_scales_t, const int8_t *k_weight_p,
                                      const half *k_scales_t, const int8_t *v_weight_p,
                                      const half *v_scales_t, const half *q_bias,
                                      const half *k_bias, const half *v_bias, const float *rope_cos,
                                      const float *rope_sin, const int *rope_position, half *q_out,
                                      half *dst_k, half *dst_v, const int *append_position,
                                      int num_q_heads, int num_kv_heads, int head_dim, int K,
                                      int group_size, cudaStream_t stream = 0);

} // namespace kernels
} // namespace tiny_llm
