#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tiny_llm {
namespace kernels {

// QKV epilogue 融合：bias 加法（含原始链路的 half 舍入）、RoPE、paged K/V scatter
// 合并为一个 kernel。输入/输出布局与 add_bias_qkv_inplace + apply_rope_inplace +
// paged_scatter_blocks_kv 的串行链完全一致，但 K/V bias 与 RoPE 结果只写 pool，
// 不回写连续 k/v scratch；Q 的 bias+RoPE 结果仍写回 q。
//
// 仅支持 head_dim 为偶数。block id 越界时跳过该行 K/V 写入，与既有 scatter 一致。
// rope_positions/scatter_positions 在非 per-token 形式中均按 "起始位置 + token 行"
// 解释；这保留了两个 device 缓冲在实现上分离的可能。调用方负责保证位置与块表已在
// 同一 stream 写入，因而可被 CUDA Graph 捕获。
void qkv_bias_rope_scatter(half *q, const half *q_bias, const half *k, const half *k_bias,
                           const half *v, const half *v_bias, const float *rope_cos,
                           const float *rope_sin, int num_tokens, const int *rope_positions,
                           const int *scatter_positions, half *pool_k, half *pool_v,
                           const int *block_table, int num_q_heads, int num_kv_heads, int head_dim,
                           int block_size, int max_num_blocks, cudaStream_t stream = 0);

// Batch decode 变体：一行一个 token，positions[row] 同时驱动 RoPE 与 scatter；
// block_tables 为连续行，行距 block_table_stride。语义等价于
// add_bias_qkv_inplace + apply_rope_inplace_per_token_positions +
// paged_scatter_blocks_kv_batch_dev。
void qkv_bias_rope_scatter_batch(half *q, const half *q_bias, const half *k, const half *k_bias,
                                 const half *v, const half *v_bias, const float *rope_cos,
                                 const float *rope_sin, int batch, const int *positions,
                                 half *pool_k, half *pool_v, const int *block_tables,
                                 int block_table_stride, int num_q_heads, int num_kv_heads,
                                 int head_dim, int block_size, int max_num_blocks,
                                 cudaStream_t stream = 0);

} // namespace kernels
} // namespace tiny_llm
