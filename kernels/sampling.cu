#include "sampling.cuh"

#include <cmath>

namespace tiny_llm {
namespace kernels {

namespace {

constexpr int kArgmaxThreads = 256;

__device__ bool is_better(float value, int index, float best_value, int best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__global__ void greedy_argmax_kernel(const half *logits, int vocab_size, int *tokens) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    logits += static_cast<size_t>(row) * vocab_size;

    // CPU 基线以 logits[0] 初始化；首项为 NaN 时，所有 `>` 比较都为 false，
    // 因而固定返回 0。显式保留这条边界语义，避免 device 归约改变 greedy 结果。
    __shared__ int first_is_nan;
    if (tid == 0) {
        first_is_nan = isnan(__half2float(logits[0])) ? 1 : 0;
    }
    __syncthreads();
    if (first_is_nan != 0) {
        if (tid == 0) tokens[row] = 0;
        return;
    }

    float best_value = -INFINITY;
    int   best_index = vocab_size;
    for (int index = tid; index < vocab_size; index += blockDim.x) {
        const float value = __half2float(logits[index]);
        // CPU 侧 `value > max_value` 会忽略后续 NaN；这里保持相同语义。
        if (!isnan(value) && is_better(value, index, best_value, best_index)) {
            best_value = value;
            best_index = index;
        }
    }

    __shared__ float values[kArgmaxThreads];
    __shared__ int   indices[kArgmaxThreads];
    values[tid] = best_value;
    indices[tid] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride &&
            is_better(values[tid + stride], indices[tid + stride], values[tid], indices[tid])) {
            values[tid] = values[tid + stride];
            indices[tid] = indices[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) tokens[row] = indices[0];
}

// ── 两趟并行归约（rows ≤ kArgmaxParallelRows 的快路径）──────────────────
//
// 单 block 扫描 151936 词表在 RTX 4090 实测固定 ~135us/step（CUPTI
// activity 归因）：每行一个 block 的并行度在 128 SM 上利用率 <7%，
// 且该行显存流量仅 ~304KB，纯延迟受限。两趟结构：partial kernel 每行
// 32 个 block 各扫一个连续切片，reduce kernel 每行一个 warp 归约。
// is_better 是全序，max 归约可结合/可交换，与切片划分无关，因此结果与
// 单 block 扫描逐项一致（NaN 跳过规则与首项 NaN 边界不变）。
//
// workspace 用编译期固定大小的 __device__ 静态数组，避免 cudaMalloc
// 破坏 CUDA graph capture。约束：静态数组跨流不可重入——本引擎单进程
// 单实例顺序调用；rows > kArgmaxParallelRows 时回落单 block kernel。
constexpr int kArgmaxSlices = 32;
constexpr int kArgmaxParallelRows = 8;

__device__ float g_argmax_part_values[kArgmaxParallelRows * kArgmaxSlices];
__device__ int   g_argmax_part_indices[kArgmaxParallelRows * kArgmaxSlices];

__global__ void greedy_argmax_partial_kernel(const half *logits, int vocab_size) {
    const int   row = blockIdx.y;
    const int   slice = blockIdx.x;
    const int   tid = threadIdx.x;
    const half *row_logits = logits + static_cast<size_t>(row) * vocab_size;

    const int chunk = (vocab_size + kArgmaxSlices - 1) / kArgmaxSlices;
    const int begin = slice * chunk;
    const int end = min(begin + chunk, vocab_size);

    float best_value = -INFINITY;
    int   best_index = vocab_size;
    for (int index = begin + tid; index < end; index += kArgmaxThreads) {
        const float value = __half2float(row_logits[index]);
        if (!isnan(value) && is_better(value, index, best_value, best_index)) {
            best_value = value;
            best_index = index;
        }
    }

    __shared__ float values[kArgmaxThreads];
    __shared__ int   indices[kArgmaxThreads];
    values[tid] = best_value;
    indices[tid] = best_index;
    __syncthreads();
    for (int stride = kArgmaxThreads / 2; stride > 0; stride /= 2) {
        if (tid < stride &&
            is_better(values[tid + stride], indices[tid + stride], values[tid], indices[tid])) {
            values[tid] = values[tid + stride];
            indices[tid] = indices[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int slot = row * kArgmaxSlices + slice;
        g_argmax_part_values[slot] = values[0];
        g_argmax_part_indices[slot] = indices[0];
    }
}

__global__ void greedy_argmax_reduce_kernel(const half *logits, int vocab_size, int *tokens) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // kArgmaxSlices == 32，单 warp

    // 与单 block kernel 相同的首项 NaN 边界：固定返回 0。
    if (isnan(__half2float(logits[static_cast<size_t>(row) * vocab_size]))) {
        if (tid == 0) tokens[row] = 0;
        return;
    }

    const int slot = row * kArgmaxSlices + tid;
    float     best_value = tid < kArgmaxSlices ? g_argmax_part_values[slot] : -INFINITY;
    int       best_index = tid < kArgmaxSlices ? g_argmax_part_indices[slot] : vocab_size;

    for (int offset = kArgmaxSlices / 2; offset > 0; offset /= 2) {
        const float other_value = __shfl_xor_sync(0xffffffffu, best_value, offset);
        const int   other_index = __shfl_xor_sync(0xffffffffu, best_index, offset);
        if (is_better(other_value, other_index, best_value, best_index)) {
            best_value = other_value;
            best_index = other_index;
        }
    }
    if (tid == 0) tokens[row] = best_index;
}

} // namespace

void greedy_argmax_batch(const half *logits, int batch_size, int vocab_size, int *tokens,
                         cudaStream_t stream) {
    if (logits == nullptr || tokens == nullptr || batch_size <= 0 || vocab_size <= 0) return;
    if (batch_size <= kArgmaxParallelRows && vocab_size > kArgmaxThreads) {
        // 快路径仅在词表够大时启用：小词表单 block 扫描本就足够快，
        // 且两趟的额外 launch 不划算（切片语义对任意词表都正确，此处纯性能取舍）。
        greedy_argmax_partial_kernel<<<dim3(kArgmaxSlices, batch_size), kArgmaxThreads, 0,
                                       stream>>>(logits, vocab_size);
        greedy_argmax_reduce_kernel<<<batch_size, kArgmaxSlices, 0, stream>>>(logits, vocab_size,
                                                                              tokens);
        return;
    }
    greedy_argmax_kernel<<<batch_size, kArgmaxThreads, 0, stream>>>(logits, vocab_size, tokens);
}

void greedy_argmax(const half *logits, int vocab_size, int *token, cudaStream_t stream) {
    greedy_argmax_batch(logits, 1, vocab_size, token, stream);
}

} // namespace kernels
} // namespace tiny_llm
