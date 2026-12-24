#include "qkv_fused_append.cuh"

#include <cstdint>

#include "rope.cuh"
#include "warp_utils.cuh"

namespace tiny_llm {
namespace kernels {

namespace {

__device__ __forceinline__ float fused_add_bias_rounded_to_half(half value, half bias) {
    const float sum = __fadd_rn(__half2float(value), __half2float(bias));
    return __half2float(__float2half(sum));
}

__device__ __forceinline__ half fused_add_bias_to_half(half value, half bias) {
    const float sum = __fadd_rn(__half2float(value), __half2float(bias));
    return __float2half(sum);
}

__global__ void fused_qkv_projection_rope_append_kernel(
    const half *__restrict__ input, const int8_t *__restrict__ q_weight_p,
    const half *__restrict__ q_scales_t, const int8_t *__restrict__ k_weight_p,
    const half *__restrict__ k_scales_t, const int8_t *__restrict__ v_weight_p,
    const half *__restrict__ v_scales_t, const half *__restrict__ q_bias,
    const half *__restrict__ k_bias, const half *__restrict__ v_bias,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    const int *__restrict__ rope_position, half *__restrict__ q_out, half *__restrict__ dst_k,
    half *__restrict__ dst_v, const int *__restrict__ append_position, int num_q_heads,
    int num_kv_heads, int head_dim, int K, int group_size) {
    const int lane = threadIdx.x & 31;
    const int side = threadIdx.x >> 5; // 0 = d, 1 = d + half_d
    const int half_d = head_dim / 2;
    const int q_pairs = num_q_heads * half_d;
    const int k_pairs = num_kv_heads * half_d;
    const int total_pairs = q_pairs + 2 * k_pairs;
    const int pair_id = blockIdx.x;
    if (pair_id >= total_pairs) return;

    int part;
    int head;
    int d;
    if (pair_id < q_pairs) {
        part = 0;
        head = pair_id / half_d;
        d = pair_id - head * half_d;
    } else if (pair_id < q_pairs + k_pairs) {
        part = 1;
        head = (pair_id - q_pairs) / half_d;
        d = (pair_id - q_pairs) - head * half_d;
    } else {
        part = 2;
        head = (pair_id - q_pairs - k_pairs) / half_d;
        d = (pair_id - q_pairs - k_pairs) - head * half_d;
    }

    const int       col = head * head_dim + d + side * half_d;
    const int8_t   *weight_p = part == 0 ? q_weight_p : (part == 1 ? k_weight_p : v_weight_p);
    const half     *scales_t = part == 0 ? q_scales_t : (part == 1 ? k_scales_t : v_scales_t);
    const int       scale_rows = (K + group_size - 1) / group_size;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;

    float     acc = 0.0f;
    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[(128 * g) / group_size]);
        const int      k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            acc += __half2float(input[k]) * w;
        }
    }
    const float sum = warp_reduce_sum(acc);

    __shared__ half raw[2];
    if (lane == 0) {
        raw[side] = __float2half(sum);
    }
    __syncthreads();

    if (side == 0 && lane == 0) {
        const int col0 = head * head_dim + d;
        const int col1 = col0 + half_d;
        if (part == 0) {
            const float x1 = fused_add_bias_rounded_to_half(raw[0], q_bias[col0]);
            const float x2 = fused_add_bias_rounded_to_half(raw[1], q_bias[col1]);
            const int   pos = rope_position[0];
            const float cv = rope_cos[pos * half_d + d];
            const float sv = rope_sin[pos * half_d + d];
            q_out[col0] = __float2half(detail::rope_rotate_first(x1, x2, cv, sv));
            q_out[col1] = __float2half(detail::rope_rotate_second(x1, x2, cv, sv));
        } else if (part == 1) {
            const float  x1 = fused_add_bias_rounded_to_half(raw[0], k_bias[col0]);
            const float  x2 = fused_add_bias_rounded_to_half(raw[1], k_bias[col1]);
            const int    pos = rope_position[0];
            const float  cv = rope_cos[pos * half_d + d];
            const float  sv = rope_sin[pos * half_d + d];
            const half   out0 = __float2half(detail::rope_rotate_first(x1, x2, cv, sv));
            const half   out1 = __float2half(detail::rope_rotate_second(x1, x2, cv, sv));
            const size_t base =
                static_cast<size_t>(append_position[0]) * num_kv_heads * head_dim + col0;
            dst_k[base] = out0;
            dst_k[base + half_d] = out1;
        } else {
            const size_t base =
                static_cast<size_t>(append_position[0]) * num_kv_heads * head_dim + col0;
            dst_v[base] = fused_add_bias_to_half(raw[0], v_bias[col0]);
            dst_v[base + half_d] = fused_add_bias_to_half(raw[1], v_bias[col1]);
        }
    }
}

template <int MVAL>
__global__ void fused_qkv_projection_rope_scatter_batch_kernel(
    const half *__restrict__ input_p, const int8_t *__restrict__ q_weight_p,
    const half *__restrict__ q_scales_t, const int8_t *__restrict__ k_weight_p,
    const half *__restrict__ k_scales_t, const int8_t *__restrict__ v_weight_p,
    const half *__restrict__ v_scales_t, const half *__restrict__ q_bias,
    const half *__restrict__ k_bias, const half *__restrict__ v_bias,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    const int *__restrict__ positions, half *__restrict__ q_out, half *__restrict__ pool_k,
    half *__restrict__ pool_v, const int *__restrict__ block_tables, int block_table_stride,
    int num_q_heads, int num_kv_heads, int head_dim, int block_size, int max_num_blocks, int K,
    int group_size) {
    const int lane = threadIdx.x & 31;
    const int side = threadIdx.x >> 5;
    const int half_d = head_dim / 2;
    const int q_pairs = num_q_heads * half_d;
    const int k_pairs = num_kv_heads * half_d;
    const int total_pairs = q_pairs + 2 * k_pairs;
    const int pair_id = blockIdx.x;
    if (pair_id >= total_pairs) return;

    int part;
    int head;
    int d;
    if (pair_id < q_pairs) {
        part = 0;
        head = pair_id / half_d;
        d = pair_id - head * half_d;
    } else if (pair_id < q_pairs + k_pairs) {
        part = 1;
        head = (pair_id - q_pairs) / half_d;
        d = (pair_id - q_pairs) - head * half_d;
    } else {
        part = 2;
        head = (pair_id - q_pairs - k_pairs) / half_d;
        d = (pair_id - q_pairs - k_pairs) - head * half_d;
    }

    const int       col = head * head_dim + d + side * half_d;
    const int8_t   *weight_p = part == 0 ? q_weight_p : (part == 1 ? k_weight_p : v_weight_p);
    const half     *scales_t = part == 0 ? q_scales_t : (part == 1 ? k_scales_t : v_scales_t);
    const int       scale_rows = (K + group_size - 1) / group_size;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;

    float acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[(128 * g) / group_size]);
        float          wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[j] = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
        }
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_p + (size_t)m * K + 128 * g + 4 * lane;
            const uint2 xv = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            acc[m] += __half2float(x01.x) * wf[0];
            acc[m] += __half2float(x01.y) * wf[1];
            acc[m] += __half2float(x23.x) * wf[2];
            acc[m] += __half2float(x23.y) * wf[3];
        }
    }

    __shared__ half raw[2][MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) raw[side][m] = __float2half(sum);
    }
    __syncthreads();

    if (side == 0 && lane < MVAL) {
        const int  row = lane;
        const int  col0 = head * head_dim + d;
        const int  col1 = col0 + half_d;
        const half r0 = raw[0][row];
        const half r1 = raw[1][row];
        const int  q_cols = num_q_heads * head_dim;
        const int  kv_cols = num_kv_heads * head_dim;
        if (part == 0) {
            const float x1 = fused_add_bias_rounded_to_half(r0, q_bias[col0]);
            const float x2 = fused_add_bias_rounded_to_half(r1, q_bias[col1]);
            const int   pos = positions[row];
            const float cv = rope_cos[pos * half_d + d];
            const float sv = rope_sin[pos * half_d + d];
            half       *qrow = q_out + (size_t)row * q_cols;
            qrow[col0] = __float2half(detail::rope_rotate_first(x1, x2, cv, sv));
            qrow[col1] = __float2half(detail::rope_rotate_second(x1, x2, cv, sv));
        } else {
            const int scatter_pos = positions[row];
            const int block_index = scatter_pos / block_size;
            const int within_block = scatter_pos - block_index * block_size;
            const int block_id =
                block_tables[static_cast<size_t>(row) * block_table_stride + block_index];
            if (block_id >= 0 && block_id < max_num_blocks) {
                const size_t base =
                    (static_cast<size_t>(block_id) * block_size + within_block) * kv_cols;
                if (part == 1) {
                    const float x1 = fused_add_bias_rounded_to_half(r0, k_bias[col0]);
                    const float x2 = fused_add_bias_rounded_to_half(r1, k_bias[col1]);
                    const float cv = rope_cos[scatter_pos * half_d + d];
                    const float sv = rope_sin[scatter_pos * half_d + d];
                    pool_k[base + col0] = __float2half(detail::rope_rotate_first(x1, x2, cv, sv));
                    pool_k[base + col1] = __float2half(detail::rope_rotate_second(x1, x2, cv, sv));
                } else {
                    pool_v[base + col0] = fused_add_bias_to_half(r0, v_bias[col0]);
                    pool_v[base + col1] = fused_add_bias_to_half(r1, v_bias[col1]);
                }
            }
        }
    }
}

} // namespace

bool fused_qkv_projection_rope_append(
    const half *input, const int8_t *q_weight_p, const half *q_scales_t, const int8_t *k_weight_p,
    const half *k_scales_t, const int8_t *v_weight_p, const half *v_scales_t, const half *q_bias,
    const half *k_bias, const half *v_bias, const float *rope_cos, const float *rope_sin,
    const int *rope_position, half *q_out, half *dst_k, half *dst_v, const int *append_position,
    int num_q_heads, int num_kv_heads, int head_dim, int K, int group_size, cudaStream_t stream) {
    if (input == nullptr || q_weight_p == nullptr || q_scales_t == nullptr ||
        k_weight_p == nullptr || k_scales_t == nullptr || v_weight_p == nullptr ||
        v_scales_t == nullptr || q_bias == nullptr || k_bias == nullptr || v_bias == nullptr ||
        rope_cos == nullptr || rope_sin == nullptr || rope_position == nullptr ||
        q_out == nullptr || dst_k == nullptr || dst_v == nullptr || append_position == nullptr) {
        return false;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || K <= 0 ||
        group_size <= 0 || (K % 128) != 0 || (group_size % 128) != 0) {
        return false;
    }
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
    if (cc_major != 12) {
        return false;
    }

    const int half_d = head_dim / 2;
    const int total_pairs = (num_q_heads + 2 * num_kv_heads) * half_d;
    fused_qkv_projection_rope_append_kernel<<<total_pairs, 64, 0, stream>>>(
        input, q_weight_p, q_scales_t, k_weight_p, k_scales_t, v_weight_p, v_scales_t, q_bias,
        k_bias, v_bias, rope_cos, rope_sin, rope_position, q_out, dst_k, dst_v, append_position,
        num_q_heads, num_kv_heads, head_dim, K, group_size);
    return true;
}

bool fused_qkv_projection_rope_scatter_batch(
    const half *input_p, const int8_t *q_weight_p, const half *q_scales_t, const int8_t *k_weight_p,
    const half *k_scales_t, const int8_t *v_weight_p, const half *v_scales_t, const half *q_bias,
    const half *k_bias, const half *v_bias, const float *rope_cos, const float *rope_sin,
    const int *positions, half *q_out, half *pool_k, half *pool_v, const int *block_tables,
    int block_table_stride, int num_q_heads, int num_kv_heads, int head_dim, int block_size,
    int max_num_blocks, int M, int K, int group_size, cudaStream_t stream) {
    if (input_p == nullptr || q_weight_p == nullptr || q_scales_t == nullptr ||
        k_weight_p == nullptr || k_scales_t == nullptr || v_weight_p == nullptr ||
        v_scales_t == nullptr || q_bias == nullptr || k_bias == nullptr || v_bias == nullptr ||
        rope_cos == nullptr || rope_sin == nullptr || positions == nullptr || q_out == nullptr ||
        pool_k == nullptr || pool_v == nullptr || block_tables == nullptr) {
        return false;
    }
    if (M != 4 && M != 8) return false;
    if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || K <= 0 ||
        group_size <= 0 || (K % 128) != 0 || (group_size % 128) != 0 || block_size <= 0 ||
        max_num_blocks <= 0 || block_table_stride < 0) {
        return false;
    }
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
    if (cc_major != 12) {
        return false;
    }
    const int half_d = head_dim / 2;
    const int total_pairs = (num_q_heads + 2 * num_kv_heads) * half_d;
    if (M == 4) {
        fused_qkv_projection_rope_scatter_batch_kernel<4><<<total_pairs, 64, 0, stream>>>(
            input_p, q_weight_p, q_scales_t, k_weight_p, k_scales_t, v_weight_p, v_scales_t, q_bias,
            k_bias, v_bias, rope_cos, rope_sin, positions, q_out, pool_k, pool_v, block_tables,
            block_table_stride, num_q_heads, num_kv_heads, head_dim, block_size, max_num_blocks, K,
            group_size);
    } else {
        fused_qkv_projection_rope_scatter_batch_kernel<8><<<total_pairs, 64, 0, stream>>>(
            input_p, q_weight_p, q_scales_t, k_weight_p, k_scales_t, v_weight_p, v_scales_t, q_bias,
            k_bias, v_bias, rope_cos, rope_sin, positions, q_out, pool_k, pool_v, block_tables,
            block_table_stride, num_q_heads, num_kv_heads, head_dim, block_size, max_num_blocks, K,
            group_size);
    }
    return true;
}

} // namespace kernels
} // namespace tiny_llm
