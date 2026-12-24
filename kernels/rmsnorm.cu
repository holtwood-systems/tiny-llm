#include "rmsnorm.cuh"
#include "tiny_llm/cuda_utils.h"
#include "warp_utils.cuh"

namespace tiny_llm {
namespace kernels {

// RMSNorm kernel - one block per row
// Uses warp shuffle for efficient reduction
__global__ void rmsnorm_kernel(const half *__restrict__ input, const half *__restrict__ weight,
                               half *__restrict__ output, int hidden_dim, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    const half *x = input + row * hidden_dim;
    half       *y = output + row * hidden_dim;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float val = __half2float(x[i]);
        sum_sq += val * val;
    }

    // Block-level reduction
    __shared__ float shared_mem[32]; // One per warp

    // Warp reduction
    sum_sq = warp_reduce_sum(sum_sq);

    // Write warp results to shared memory
    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) {
        shared_mem[warp_id] = sum_sq;
    }
    __syncthreads();

    // Final reduction in first warp
    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
    }

    // Broadcast result
    __shared__ float rms_inv;
    if (tid == 0) {
        float mean_sq = sum_sq / hidden_dim;
        rms_inv = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    // Apply normalization and weight. For 128-aligned hidden_dim use the same
    // warp-group output mapping as the dual-write kernels (4-element unrolled
    // per lane); other shapes keep the original strided loop.
    if ((hidden_dim % 128) == 0) {
        const int ngroups = hidden_dim / 128;
        for (int g = warp_id; g < ngroups; g += num_warps) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = g * 128 + lane + 32 * j;
                float     val = __half2float(x[i]);
                float     w = __half2float(weight[i]);
                y[i] = __float2half(val * rms_inv * w);
            }
        }
    } else {
        for (int i = tid; i < hidden_dim; i += block_size) {
            float val = __half2float(x[i]);
            float w = __half2float(weight[i]);
            float normalized = val * rms_inv * w;
            y[i] = __float2half(normalized);
        }
    }
}

void rmsnorm(const half *input, const half *weight, half *output, int batch_size, int hidden_dim,
             float eps, cudaStream_t stream) {
    if (batch_size <= 0 || hidden_dim <= 0) {
        return;
    }

    int block_size = 256;
    if (hidden_dim <= 256) block_size = 128;
    if (hidden_dim <= 128) block_size = 64;

    rmsnorm_kernel<<<batch_size, block_size, 0, stream>>>(input, weight, output, hidden_dim, eps);
}

// Dual-write variant of rmsnorm. The standard output remains the authoritative
// RMSNorm result; output_lane_permuted is a pure layout copy of the same
// rounded half bits for small-M laneinput GEMV consumers.
__global__ void rmsnorm_dualwrite_kernel(const half *__restrict__ input,
                                         const half *__restrict__ weight, half *__restrict__ output,
                                         half *__restrict__ output_lane_permuted, int hidden_dim,
                                         float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    const half *x = input + row * hidden_dim;
    half       *y = output + row * hidden_dim;
    half       *yp = output_lane_permuted + row * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float val = __half2float(x[i]);
        sum_sq += val * val;
    }

    __shared__ float shared_mem[32];
    sum_sq = warp_reduce_sum(sum_sq);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) {
        shared_mem[warp_id] = sum_sq;
    }
    __syncthreads();

    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
    }

    __shared__ float rms_inv;
    if (tid == 0) {
        float mean_sq = sum_sq / hidden_dim;
        rms_inv = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    // 输出阶段按 128-element lane group 重映射到 warp：每个 lane 处理
    // r=g*128+lane+32*j（j=0..3）。standard 写按固定 j 保持 warp 内连续，
    // 四个 half 又恰是 permuted 布局中的连续 4 half，可一次 uint2 写出。
    // 不改变 sum-of-squares 归约顺序，也不改变任一元素的 normalize/round 表达式。
    const int ngroups = hidden_dim / 128;
    for (int g = warp_id; g < ngroups; g += num_warps) {
        half vals[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = g * 128 + lane + 32 * j;
            float     val = __half2float(x[i]);
            float     w = __half2float(weight[i]);
            vals[j] = __float2half(val * rms_inv * w);
            y[i] = vals[j];
        }
        uint2 packed;
        packed.x = static_cast<unsigned>(__half_as_ushort(vals[0])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[1])) << 16);
        packed.y = static_cast<unsigned>(__half_as_ushort(vals[2])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[3])) << 16);
        *reinterpret_cast<uint2 *>(yp + g * 128 + 4 * lane) = packed;
    }
}

bool rmsnorm_dualwrite(const half *input, const half *weight, half *output,
                       half *output_lane_permuted, int batch_size, int hidden_dim, float eps,
                       cudaStream_t stream) {
    if (batch_size <= 0 || hidden_dim <= 0 || input == nullptr || weight == nullptr ||
        output == nullptr || output_lane_permuted == nullptr || output_lane_permuted == output ||
        (hidden_dim % 128) != 0) {
        return false;
    }

    int block_size = 256;
    if (hidden_dim <= 256) block_size = 128;
    if (hidden_dim <= 128) block_size = 64;

    rmsnorm_dualwrite_kernel<<<batch_size, block_size, 0, stream>>>(
        input, weight, output, output_lane_permuted, hidden_dim, eps);
    return true;
}

// In-place version
__global__ void rmsnorm_inplace_kernel(half *__restrict__ x, const half *__restrict__ weight,
                                       int hidden_dim, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    half *data = x + row * hidden_dim;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float val = __half2float(data[i]);
        sum_sq += val * val;
    }

    // Block-level reduction
    __shared__ float shared_mem[32];

    sum_sq = warp_reduce_sum(sum_sq);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) {
        shared_mem[warp_id] = sum_sq;
    }
    __syncthreads();

    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
    }

    __shared__ float rms_inv;
    if (tid == 0) {
        float mean_sq = sum_sq / hidden_dim;
        rms_inv = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    // Apply normalization and weight in-place with the same warp-group mapping
    // for 128-aligned hidden_dim; other shapes keep the original strided loop.
    if ((hidden_dim % 128) == 0) {
        const int ngroups = hidden_dim / 128;
        for (int g = warp_id; g < ngroups; g += num_warps) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = g * 128 + lane + 32 * j;
                float     val = __half2float(data[i]);
                float     w = __half2float(weight[i]);
                data[i] = __float2half(val * rms_inv * w);
            }
        }
    } else {
        for (int i = tid; i < hidden_dim; i += block_size) {
            float val = __half2float(data[i]);
            float w = __half2float(weight[i]);
            float normalized = val * rms_inv * w;
            data[i] = __float2half(normalized);
        }
    }
}

void rmsnorm_inplace(half *x, const half *weight, int batch_size, int hidden_dim, float eps,
                     cudaStream_t stream) {
    if (batch_size <= 0 || hidden_dim <= 0) {
        return;
    }

    int block_size = 256;
    if (hidden_dim <= 256) block_size = 128;
    if (hidden_dim <= 128) block_size = 64;

    rmsnorm_inplace_kernel<<<batch_size, block_size, 0, stream>>>(x, weight, hidden_dim, eps);
}

// Fused residual add + RMSNorm. The half-rounded residual update is part of
// the contract: it must match add_inplace followed by rmsnorm, rather than
// keeping the residual sum in FP32.
__global__ void add_rmsnorm_inplace_kernel(half *__restrict__ x, const half *__restrict__ add,
                                           const half *__restrict__ weight,
                                           half *__restrict__ output, int hidden_dim, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    half       *data = x + row * hidden_dim;
    const half *residual = add + row * hidden_dim;
    half       *y = output + row * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float a = __half2float(data[i]);
        float b = __half2float(residual[i]);
        half  updated = __float2half(a + b);
        data[i] = updated;
        float val = __half2float(updated);
        sum_sq += val * val;
    }

    __shared__ float shared_mem[32];
    sum_sq = warp_reduce_sum(sum_sq);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) {
        shared_mem[warp_id] = sum_sq;
    }
    __syncthreads();

    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
    }

    __shared__ float rms_inv;
    if (tid == 0) {
        float mean_sq = sum_sq / hidden_dim;
        rms_inv = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    if ((hidden_dim % 128) == 0) {
        const int ngroups = hidden_dim / 128;
        for (int g = warp_id; g < ngroups; g += num_warps) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = g * 128 + lane + 32 * j;
                float     val = __half2float(data[i]);
                float     w = __half2float(weight[i]);
                y[i] = __float2half(val * rms_inv * w);
            }
        }
    } else {
        for (int i = tid; i < hidden_dim; i += block_size) {
            float val = __half2float(data[i]);
            float w = __half2float(weight[i]);
            y[i] = __float2half(val * rms_inv * w);
        }
    }
}

void add_rmsnorm_inplace(half *x, const half *add, const half *weight, half *output, int batch_size,
                         int hidden_dim, float eps, cudaStream_t stream) {
    if (batch_size <= 0 || hidden_dim <= 0) {
        return;
    }

    int block_size = 256;
    if (hidden_dim <= 256) block_size = 128;
    if (hidden_dim <= 128) block_size = 64;

    add_rmsnorm_inplace_kernel<<<batch_size, block_size, 0, stream>>>(x, add, weight, output,
                                                                      hidden_dim, eps);
}

// Dual-write variant of add_rmsnorm_inplace. The standard output remains the
// authoritative RMSNorm result; output_lane_permuted is a pure layout copy of
// the same rounded half bits for small-M laneinput GEMV consumers.
__global__ void add_rmsnorm_inplace_dualwrite_kernel(
    half *__restrict__ x, const half *__restrict__ add, const half *__restrict__ weight,
    half *__restrict__ output, half *__restrict__ output_lane_permuted, int hidden_dim, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    half       *data = x + row * hidden_dim;
    const half *residual = add + row * hidden_dim;
    half       *y = output + row * hidden_dim;
    half       *yp = output_lane_permuted + row * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float a = __half2float(data[i]);
        float b = __half2float(residual[i]);
        half  updated = __float2half(a + b);
        data[i] = updated;
        float val = __half2float(updated);
        sum_sq += val * val;
    }

    __shared__ float shared_mem[32];
    sum_sq = warp_reduce_sum(sum_sq);

    int lane = tid % 32;
    int warp_id = tid / 32;
    if (lane == 0) {
        shared_mem[warp_id] = sum_sq;
    }
    __syncthreads();

    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
    }

    __shared__ float rms_inv;
    if (tid == 0) {
        float mean_sq = sum_sq / hidden_dim;
        rms_inv = rsqrtf(mean_sq + eps);
    }
    __syncthreads();

    // 与 plain dual-write 相同的 warp-group output 映射：sum-of-squares 与
    // residual update 顺序不变，仅把 standard/permuted 输出合成 coalesced
    // scalar/uint2 store。
    const int ngroups = hidden_dim / 128;
    for (int g = warp_id; g < ngroups; g += num_warps) {
        half vals[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = g * 128 + lane + 32 * j;
            float     val = __half2float(data[i]);
            float     w = __half2float(weight[i]);
            vals[j] = __float2half(val * rms_inv * w);
            y[i] = vals[j];
        }
        uint2 packed;
        packed.x = static_cast<unsigned>(__half_as_ushort(vals[0])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[1])) << 16);
        packed.y = static_cast<unsigned>(__half_as_ushort(vals[2])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[3])) << 16);
        *reinterpret_cast<uint2 *>(yp + g * 128 + 4 * lane) = packed;
    }
}

bool add_rmsnorm_inplace_dualwrite(half *x, const half *add, const half *weight, half *output,
                                   half *output_lane_permuted, int batch_size, int hidden_dim,
                                   float eps, cudaStream_t stream) {
    if (batch_size <= 0 || hidden_dim <= 0 || x == nullptr || add == nullptr || weight == nullptr ||
        output == nullptr || output_lane_permuted == nullptr || output_lane_permuted == output ||
        (hidden_dim % 128) != 0) {
        return false;
    }

    int block_size = 256;
    if (hidden_dim <= 256) block_size = 128;
    if (hidden_dim <= 128) block_size = 64;

    add_rmsnorm_inplace_dualwrite_kernel<<<batch_size, block_size, 0, stream>>>(
        x, add, weight, output, output_lane_permuted, hidden_dim, eps);
    return true;
}

} // namespace kernels
} // namespace tiny_llm
