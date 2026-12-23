#include "qkv_epilogue.cuh"

#include "rope.cuh"

namespace tiny_llm {
namespace kernels {

namespace {

__device__ __forceinline__ float add_bias_rounded_to_half(half value, half bias) {
    const float sum = __fadd_rn(__half2float(value), __half2float(bias));
    return __half2float(__float2half(sum));
}

__device__ __forceinline__ half add_bias_to_half(half value, half bias) {
    const float sum = __fadd_rn(__half2float(value), __half2float(bias));
    return __float2half(sum);
}

template <bool PerTokenPositions>
__global__ void qkv_bias_rope_scatter_kernel(
    half *__restrict__ q, const half *__restrict__ q_bias, const half *__restrict__ k,
    const half *__restrict__ k_bias, const half *__restrict__ v, const half *__restrict__ v_bias,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin, int num_tokens,
    const int *__restrict__ rope_positions, const int *__restrict__ scatter_positions,
    half *__restrict__ pool_k, half *__restrict__ pool_v, const int *__restrict__ block_tables,
    int block_table_stride, int num_q_heads, int num_kv_heads, int head_dim, int block_size,
    int max_num_blocks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_d = head_dim / 2;
    const int q_pairs_per_token = num_q_heads * half_d;
    const int k_pairs_per_token = num_kv_heads * half_d;
    const int kv_cols = num_kv_heads * head_dim;
    const int q_pairs_total = num_tokens * q_pairs_per_token;

    if (idx < q_pairs_total) {
        const int d = idx % half_d;
        const int remaining = idx / half_d;
        const int h = remaining % num_q_heads;
        const int row = remaining / num_q_heads;
        const int pos = PerTokenPositions ? rope_positions[row] : rope_positions[0] + row;
        const int qoff = (row * num_q_heads + h) * head_dim;
        const int qcol = h * head_dim + d;

        float       x1 = add_bias_rounded_to_half(q[qoff + d], q_bias[qcol]);
        float       x2 = add_bias_rounded_to_half(q[qoff + d + half_d], q_bias[qcol + half_d]);
        const float cv = rope_cos[pos * half_d + d];
        const float sv = rope_sin[pos * half_d + d];
        q[qoff + d] = __float2half(detail::rope_rotate_first(x1, x2, cv, sv));
        q[qoff + d + half_d] = __float2half(detail::rope_rotate_second(x1, x2, cv, sv));
        return;
    }

    const int total_threads = q_pairs_total + num_tokens * k_pairs_per_token + num_tokens * kv_cols;
    if (idx >= total_threads) return;

    const int kv_idx = idx - q_pairs_total;
    const int k_pairs_total = num_tokens * k_pairs_per_token;
    int       linear_row = 0;
    int       local_idx = kv_idx;
    bool      is_k_pair = kv_idx < k_pairs_total;
    if (is_k_pair) {
        linear_row = kv_idx / k_pairs_per_token;
        local_idx = kv_idx % k_pairs_per_token;
    } else {
        const int v_idx = kv_idx - k_pairs_total;
        linear_row = v_idx / kv_cols;
        local_idx = v_idx % kv_cols;
    }

    const int scatter_pos =
        PerTokenPositions ? scatter_positions[linear_row] : scatter_positions[0] + linear_row;
    const int block_index = scatter_pos / block_size;
    const int within_block = scatter_pos - block_index * block_size;
    const int block_id =
        block_tables[static_cast<size_t>(linear_row) * block_table_stride + block_index];
    if (block_id < 0 || block_id >= max_num_blocks) return;

    if (is_k_pair) {
        const int d = local_idx % half_d;
        const int kh = local_idx / half_d;
        const int rope_pos =
            PerTokenPositions ? rope_positions[linear_row] : rope_positions[0] + linear_row;
        const int    koff = (linear_row * num_kv_heads + kh) * head_dim;
        const int    kcol = kh * head_dim + d;
        float        x1 = add_bias_rounded_to_half(k[koff + d], k_bias[kcol]);
        float        x2 = add_bias_rounded_to_half(k[koff + d + half_d], k_bias[kcol + half_d]);
        const float  cv = rope_cos[rope_pos * half_d + d];
        const float  sv = rope_sin[rope_pos * half_d + d];
        const half   out1 = __float2half(detail::rope_rotate_first(x1, x2, cv, sv));
        const half   out2 = __float2half(detail::rope_rotate_second(x1, x2, cv, sv));
        const size_t base = (static_cast<size_t>(block_id) * block_size + within_block) * kv_cols +
                            static_cast<size_t>(kh) * head_dim;
        pool_k[base + d] = out1;
        pool_k[base + d + half_d] = out2;
        return;
    }

    const int    vi = (linear_row * kv_cols) + local_idx;
    const half   out = add_bias_to_half(v[vi], v_bias[local_idx]);
    const size_t base = (static_cast<size_t>(block_id) * block_size + within_block) * kv_cols;
    pool_v[base + local_idx] = out;
}

template <bool PerTokenPositions>
void launch_qkv_bias_rope_scatter(half *q, const half *q_bias, const half *k, const half *k_bias,
                                  const half *v, const half *v_bias, const float *rope_cos,
                                  const float *rope_sin, int num_tokens, const int *rope_positions,
                                  const int *scatter_positions, half *pool_k, half *pool_v,
                                  const int *block_tables, int block_table_stride, int num_q_heads,
                                  int num_kv_heads, int head_dim, int block_size,
                                  int max_num_blocks, cudaStream_t stream) {
    if (q == nullptr || q_bias == nullptr || k == nullptr || k_bias == nullptr || v == nullptr ||
        v_bias == nullptr || rope_cos == nullptr || rope_sin == nullptr ||
        rope_positions == nullptr || scatter_positions == nullptr || pool_k == nullptr ||
        pool_v == nullptr || block_tables == nullptr || num_tokens <= 0 || num_q_heads <= 0 ||
        num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || block_size <= 0 ||
        max_num_blocks <= 0 || block_table_stride < 0) {
        return;
    }

    const int half_d = head_dim / 2;
    const int per_token = num_q_heads * half_d + num_kv_heads * half_d + num_kv_heads * head_dim;
    const int total = num_tokens * per_token;
    constexpr int block = 256;
    const int     grid = (total + block - 1) / block;
    qkv_bias_rope_scatter_kernel<PerTokenPositions><<<grid, block, 0, stream>>>(
        q, q_bias, k, k_bias, v, v_bias, rope_cos, rope_sin, num_tokens, rope_positions,
        scatter_positions, pool_k, pool_v, block_tables, block_table_stride, num_q_heads,
        num_kv_heads, head_dim, block_size, max_num_blocks);
}

} // namespace

void qkv_bias_rope_scatter(half *q, const half *q_bias, const half *k, const half *k_bias,
                           const half *v, const half *v_bias, const float *rope_cos,
                           const float *rope_sin, int num_tokens, const int *rope_positions,
                           const int *scatter_positions, half *pool_k, half *pool_v,
                           const int *block_table, int num_q_heads, int num_kv_heads, int head_dim,
                           int block_size, int max_num_blocks, cudaStream_t stream) {
    launch_qkv_bias_rope_scatter<false>(q, q_bias, k, k_bias, v, v_bias, rope_cos, rope_sin,
                                        num_tokens, rope_positions, scatter_positions, pool_k,
                                        pool_v, block_table, 0, num_q_heads, num_kv_heads, head_dim,
                                        block_size, max_num_blocks, stream);
}

void qkv_bias_rope_scatter_batch(half *q, const half *q_bias, const half *k, const half *k_bias,
                                 const half *v, const half *v_bias, const float *rope_cos,
                                 const float *rope_sin, int batch, const int *positions,
                                 half *pool_k, half *pool_v, const int *block_tables,
                                 int block_table_stride, int num_q_heads, int num_kv_heads,
                                 int head_dim, int block_size, int max_num_blocks,
                                 cudaStream_t stream) {
    launch_qkv_bias_rope_scatter<true>(q, q_bias, k, k_bias, v, v_bias, rope_cos, rope_sin, batch,
                                       positions, positions, pool_k, pool_v, block_tables,
                                       block_table_stride, num_q_heads, num_kv_heads, head_dim,
                                       block_size, max_num_blocks, stream);
}

} // namespace kernels
} // namespace tiny_llm
