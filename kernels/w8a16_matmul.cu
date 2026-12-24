#include "tiny_llm/cuda_utils.h"
#include "w8a16_matmul.cuh"
#include "warp_utils.cuh"

namespace tiny_llm {
namespace kernels {

// 诊断开关：强制走 reference kernel（用于区分 tiled kernel 与权重/上层逻辑问题）
bool g_force_reference = false;

// Dequantization kernel
__global__ void dequantize_kernel(const int8_t *__restrict__ weight_int8,
                                  const half *__restrict__ scales, half *__restrict__ weight_fp16,
                                  int K, int N, int group_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * N;

    if (idx < total) {
        int k = idx / N;
        int n = idx % N;

        int group_idx = k / group_size;
        int scale_idx = group_idx * N + n;

        float w_int = static_cast<float>(weight_int8[idx]);
        float s = __half2float(scales[scale_idx]);
        weight_fp16[idx] = __float2half(w_int * s);
    }
}

void dequantize_weights(const int8_t *weight_int8, const half *scales, half *weight_fp16, int K,
                        int N, int group_size, cudaStream_t stream) {
    if (K <= 0 || N <= 0 || group_size <= 0) {
        return;
    }

    int total = K * N;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    dequantize_kernel<<<grid_size, block_size, 0, stream>>>(weight_int8, scales, weight_fp16, K, N,
                                                            group_size);
}

// small-M lane-permuted activation pack kernel。每个线程处理一个 lane 在
// 128-k 组内的 4-half packet：逻辑 k=lane+32*(4g+j)（j=0..3）写到连续
// output[128g+4lane+j]。纯布局复制，不改变 half bit。
__global__ void w8a16_pack_input_lane_permuted_kernel(const half *__restrict__ input,
                                                      half *__restrict__ output, int M, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int packets_per_row = K / 4;
    if (idx >= M * packets_per_row) return;

    const int lane = idx & 31;
    const int rem = idx >> 5;
    const int ngroups = K / 128;
    const int g = rem % ngroups;
    const int m = rem / ngroups;

    const half *in = input + static_cast<size_t>(m) * K + 128 * g + lane;
    const half2 lo = __halves2half2(in[0], in[32]);
    const half2 hi = __halves2half2(in[64], in[96]);
    uint2       packed;
    *reinterpret_cast<half2 *>(&packed.x) = lo;
    *reinterpret_cast<half2 *>(&packed.y) = hi;
    *reinterpret_cast<uint2 *>(output + static_cast<size_t>(m) * K + 128 * g + 4 * lane) = packed;
}

bool w8a16_pack_input_lane_permuted(const half *input, half *output, int M, int K,
                                    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || M <= 0 || K <= 0 || (K % 128) != 0) {
        return false;
    }
    const int     total = M * (K / 4);
    constexpr int block = 256;
    const int     grid = (total + block - 1) / block;
    w8a16_pack_input_lane_permuted_kernel<<<grid, block, 0, stream>>>(input, output, M, K);
    return true;
}

// 256-k pair-wide activation pack kernel。每个线程处理一个 lane 在两个相邻
// 128-k group 中的 8-half packet：先写第一个 group 的 j=0..3，再写第二个
// group 的 j=0..3。逻辑 k 序列与 lane 布局完全相同，只是同一 lane 的两份
// 4-half packet 在连续 8 个 half 中，供 down residual kernel 一次 16-byte
// load 读取。纯布局复制，不改变 half bit。
__global__ void w8a16_pack_input_pairwide_kernel(const half *__restrict__ input,
                                                 half *__restrict__ output, int M, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int packets_per_row = K / 8;
    if (idx >= M * packets_per_row) return;

    const int lane = idx & 31;
    const int rem = idx >> 5;
    const int npairs = K / 256;
    const int pair = rem % npairs;
    const int m = rem / npairs;

    const half *in = input + static_cast<size_t>(m) * K + 256 * pair + lane;
    uint4       packed;
    *reinterpret_cast<half2 *>(&packed.x) = __halves2half2(in[0], in[32]);
    *reinterpret_cast<half2 *>(&packed.y) = __halves2half2(in[64], in[96]);
    *reinterpret_cast<half2 *>(&packed.z) = __halves2half2(in[128], in[160]);
    *reinterpret_cast<half2 *>(&packed.w) = __halves2half2(in[192], in[224]);
    *reinterpret_cast<uint4 *>(output + static_cast<size_t>(m) * K + 256 * pair + 8 * lane) =
        packed;
}

bool w8a16_pack_input_pairwide(const half *input, half *output, int M, int K,
                               cudaStream_t stream) {
    if (input == nullptr || output == nullptr || M <= 0 || K <= 0 || (K % 256) != 0) {
        return false;
    }
    const int     total = M * (K / 8);
    constexpr int block = 256;
    const int     grid = (total + block - 1) / block;
    w8a16_pack_input_pairwide_kernel<<<grid, block, 0, stream>>>(input, output, M, K);
    return true;
}

// Simple FP16 matmul reference kernel
__global__ void fp16_matmul_kernel(const half *__restrict__ A, const half *__restrict__ B,
                                   half *__restrict__ C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = __half2float(A[row * K + k]);
            float b = __half2float(B[k * N + col]);
            sum += a * b;
        }
        C[row * N + col] = __float2half(sum);
    }
}

void fp16_matmul_reference(const half *input, const half *weight, half *output, int M, int N, int K,
                           cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);

    fp16_matmul_kernel<<<grid, block, 0, stream>>>(input, weight, output, M, N, K);
}

// Decode-optimized FP16 GEMM for M == 1.  Same warp-per-output-column scheme
// as w8a16_matmul_m1_kernel; this keeps the fp16 lm_head path from becoming
// the decode bottleneck for large vocabularies.
__global__ void fp16_matmul_m1_kernel(const half *__restrict__ input,
                                      const half *__restrict__ weight, half *__restrict__ output,
                                      int N, int K) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    float     sum = 0.0f;

    for (int k = lane; k < K; k += 32) {
        float a = __half2float(input[k]);
        float w = __half2float(weight[k * N + col]);
        sum += a * w;
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        output[col] = __float2half(sum);
    }
}

// 行并行快路径（转置权重布局 [N, K]）：每个 warp 负责一个输出列，blockIdx.y
// 选择 batch row。32 个 lane 沿 K 并行 reduce；weight_t[col*K + k] 在 warp 内按 k
// 连续，访存完全 coalesced（对比旧 kernel 的 weight[k*N + col] 跨 lane stride=N）。
__global__ void fp16_matmul_transposed_rows_kernel(const half *__restrict__ input,
                                                   const half *__restrict__ weight_t,
                                                   half *__restrict__ output, int M, int N, int K) {
    const int row = blockIdx.y;
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= M || col >= N) return;

    const int lane = threadIdx.x & 31;
    float     sum = 0.0f;

    for (int k = lane; k < K; k += 32) {
        float a = __half2float(input[static_cast<size_t>(row) * K + k]);
        float w = __half2float(weight_t[(size_t)col * K + k]);
        sum += a * w;
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        output[static_cast<size_t>(row) * N + col] = __float2half(sum);
    }
}

// FP16 small-M 转置快路径：一个 warp 负责一个输出列，寄存器持有 M 个行累加器；
// weight_t[col,k] 每 lane 只读一次并摊薄到 M 行。每行仍按与原 rows kernel 相同
// 的 lane-k 顺序归约，因此输出 bitwise 一致。
template <int MVAL>
__global__ void fp16_matmul_smallm_transposed_kernel(const half *__restrict__ input,
                                                     const half *__restrict__ weight_t,
                                                     half *__restrict__ output, int N, int K) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float w = __half2float(weight_t[(size_t)col * K + k]);
#pragma unroll
        for (int m = 0; m < MVAL; ++m)
            acc[m] += __half2float(input[(size_t)m * K + k]) * w;
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// FP16 small-M lane-input 转置快路径：input_p 已按 128-k lane permutation
// 排列，weight_t 仍保持原 [N,K] logical layout。每个 lane 的 k 子集、
// k 升序累加、warp tree reduction 与最终 half round 都和
// fp16_matmul_smallm_transposed_kernel 完全相同；差异只是 input 用一次
// 8-byte load 取得 j=0..3 的 activation，weight 仍 scalar/coalesced 读取。
template <int MVAL>
__global__ void fp16_matmul_smallm_laneinput_transposed_kernel(const half *__restrict__ input_p,
                                                               const half *__restrict__ weight_t,
                                                               half *__restrict__ output, int N,
                                                               int K) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        float xv[MVAL][4];
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_p + (size_t)m * K + 128 * g + 4 * lane;
            const uint2 packed = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&packed.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&packed.y);
            xv[m][0] = __half2float(x01.x);
            xv[m][1] = __half2float(x01.y);
            xv[m][2] = __half2float(x23.x);
            xv[m][3] = __half2float(x23.y);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = 128 * g + lane + 32 * j;
            const float w = __half2float(weight_t[(size_t)col * K + k]);
#pragma unroll
            for (int m = 0; m < MVAL; ++m)
                acc[m] += xv[m][j] * w;
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

void fp16_matmul(const half *input, const half *weight, half *output, int M, int N, int K,
                 cudaStream_t stream) {
    fp16_matmul(input, weight, /*weight_t=*/nullptr, output, M, N, K, stream);
}

void fp16_matmul(const half *input, const half *weight, const half *weight_t, half *output, int M,
                 int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    constexpr int WARPS_PER_BLOCK = 4; // 128 threads
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, M);
    if (weight_t != nullptr) {
        dim3 smallm_grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        switch (M) {
        case 2:
            fp16_matmul_smallm_transposed_kernel<2>
                <<<smallm_grid, block, 0, stream>>>(input, weight_t, output, N, K);
            return;
        case 4:
            fp16_matmul_smallm_transposed_kernel<4>
                <<<smallm_grid, block, 0, stream>>>(input, weight_t, output, N, K);
            return;
        case 8:
            fp16_matmul_smallm_transposed_kernel<8>
                <<<smallm_grid, block, 0, stream>>>(input, weight_t, output, N, K);
            return;
        default:
            break;
        }
        fp16_matmul_transposed_rows_kernel<<<grid, block, 0, stream>>>(input, weight_t, output, M,
                                                                       N, K);
        return;
    }

    if (M == 1) {
        dim3 single_row_grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        fp16_matmul_m1_kernel<<<single_row_grid, block, 0, stream>>>(input, weight, output, N, K);
        return;
    }

    fp16_matmul_reference(input, weight, output, M, N, K, stream);
}

bool fp16_matmul_laneinput_transposed(const half *input_p, const half *weight_t, half *output,
                                      int M, int N, int K, cudaStream_t stream) {
    if (input_p == nullptr || weight_t == nullptr || output == nullptr || output == input_p ||
        M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) {
        return false;
    }

    // 目前只有 RTX 5070 Ti/sm_120、M=8 有真实模型与 isolated prototype 证据。
    // M=4 已贴近纯读地板，pack 成本只会侵蚀收益；M=1/2 不在本 contract 内。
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

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    if (M == 8) {
        fp16_matmul_smallm_laneinput_transposed_kernel<8>
            <<<grid, block, 0, stream>>>(input_p, weight_t, output, N, K);
        return true;
    }
    return false;
}

// W8A16 reference kernel (simple but correct)
__global__ void w8a16_matmul_reference_kernel(const half *__restrict__ input,
                                              const int8_t *__restrict__ weight,
                                              const half *__restrict__ scales,
                                              half *__restrict__ output, int M, int N, int K,
                                              int group_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;

        for (int k = 0; k < K; ++k) {
            // Load input
            float a = __half2float(input[row * K + k]);

            // Load and dequantize weight
            int8_t w_int = weight[k * N + col];
            int    group_idx = k / group_size;
            float  scale = __half2float(scales[group_idx * N + col]);
            float  w = static_cast<float>(w_int) * scale;

            sum += a * w;
        }

        output[row * N + col] = __float2half(sum);
    }
}

void w8a16_matmul_reference(const half *input, const int8_t *weight, const half *scales,
                            half *output, int M, int N, int K, int group_size,
                            cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0) {
        return;
    }

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);

    w8a16_matmul_reference_kernel<<<grid, block, 0, stream>>>(input, weight, scales, output, M, N,
                                                              K, group_size);
}

// Optimized W8A16 kernel with shared memory tiling
// Each thread block computes a TILE_M x TILE_N output tile
constexpr int TILE_M = 64;
constexpr int TILE_N = 64;
constexpr int BLOCK_K = 32;

__global__ void w8a16_matmul_tiled_kernel(const half *__restrict__ input,
                                          const int8_t *__restrict__ weight,
                                          const half *__restrict__ scales,
                                          half *__restrict__ output, int M, int N, int K,
                                          int group_size) {
    // Shared memory for input tile and weight tile
    __shared__ half   smem_input[TILE_M][BLOCK_K + 1];  // +1 to avoid bank conflicts
    __shared__ int8_t smem_weight[BLOCK_K][TILE_N + 4]; // +4 for alignment

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Each thread computes multiple output elements
    // Thread block is (TILE_N, TILE_M/4) = (64, 16)
    // Each thread handles 4 rows
    int global_col = bx * TILE_N + tx;

    // Thread-local accumulators for 4 rows
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Number of tiles along K dimension
    int num_k_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        int k_start = k_tile * BLOCK_K;

        // Cooperative load of input tile
        // Each thread loads multiple elements
        for (int i = ty; i < TILE_M; i += blockDim.y) {
            for (int j = tx; j < BLOCK_K; j += blockDim.x) {
                int global_row = by * TILE_M + i;
                int global_k = k_start + j;

                if (global_row < M && global_k < K) {
                    smem_input[i][j] = input[global_row * K + global_k];
                } else {
                    smem_input[i][j] = __float2half(0.0f);
                }
            }
        }

        // Cooperative load of weight tile
        for (int i = ty; i < BLOCK_K; i += blockDim.y) {
            for (int j = tx; j < TILE_N; j += blockDim.x) {
                int global_k = k_start + i;
                int g_col = bx * TILE_N + j;

                if (global_k < K && g_col < N) {
                    smem_weight[i][j] = weight[global_k * N + g_col];
                } else {
                    smem_weight[i][j] = 0;
                }
            }
        }

        __syncthreads();

        // Compute partial products for 4 rows per thread
        if (global_col < N) {
#pragma unroll
            for (int k = 0; k < BLOCK_K; ++k) {
                int global_k = k_start + k;
                if (global_k < K) {
                    // Get the correct scale for this k position
                    int   group_idx = global_k / group_size;
                    float scale = __half2float(scales[group_idx * N + global_col]);
                    float w = static_cast<float>(smem_weight[k][tx]) * scale;

// Accumulate for 4 rows
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int local_row = ty * 4 + r;
                        int global_row = by * TILE_M + local_row;
                        if (global_row < M && local_row < TILE_M) {
                            float a = __half2float(smem_input[local_row][k]);
                            acc[r] += a * w;
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

    // Write output for 4 rows
    if (global_col < N) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int local_row = ty * 4 + r;
            int global_row = by * TILE_M + local_row;
            if (global_row < M) {
                output[global_row * N + global_col] = __float2half(acc[r]);
            }
        }
    }
}

// Decode-optimized W8A16 matmul for M == 1.
// The generic dispatch used the slow reference kernel for small M*N (which is
// every single-token decode GEMM).  Here one warp owns one output column and
// the 32 lanes reduce over K in parallel, which is substantially faster for
// the [1, K] @ [K, N] shape that dominates autoregressive decode.
__global__ void w8a16_matmul_m1_kernel(const half *__restrict__ input,
                                       const int8_t *__restrict__ weight,
                                       const half *__restrict__ scales, half *__restrict__ output,
                                       int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    float     sum = 0.0f;

    for (int k = lane; k < K; k += 32) {
        float a = __half2float(input[k]);
        float w = static_cast<float>(weight[k * N + col]);
        float s = __half2float(scales[(k / group_size) * N + col]);
        sum += a * w * s;
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        output[col] = __float2half(sum);
    }
}

// M==1 decode 快路径（转置权重布局 [N, K]）：lane 沿 K 连续读
// weight_t[col*K + k]，跨 lane 地址 stride=1，完全 coalesced；
// 对比旧 kernel 的 weight[k*N + col] 跨 lane stride=N×2B（非 coalesced）。
__global__ void w8a16_matmul_m1_transposed_kernel(const half *__restrict__ input,
                                                  const int8_t *__restrict__ weight_t,
                                                  const half *__restrict__ scales_t,
                                                  half *__restrict__ output, int N, int K,
                                                  int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    float     sum = 0.0f;
    const int scale_rows = (K + group_size - 1) / group_size;

    for (int k = lane; k < K; k += 32) {
        float a = __half2float(input[k]);
        float w = static_cast<float>(weight_t[(size_t)col * K + k]);
        float s = __half2float(scales_t[(size_t)col * scale_rows + (k / group_size)]);
        sum += a * w * s;
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        output[col] = __float2half(sum);
    }
}

// 小 M decode 批量路径（转置权重 [N, K]）：一个 warp 负责一列，寄存器持有
// M 个行累加器——weight_t[col,k] 每 lane 只读一次，摊薄到全部 M 行；
// input 行读取为 warp 内广播（每行同地址），无额外带宽放大。
// 适用 M ∈ [2, kSmallMMax]；更大 M 交回 tiled 路径。
inline constexpr int kSmallMMax = 8;

template <int MVAL>
__global__ void w8a16_matmul_smallm_transposed_kernel(const half *__restrict__ input,
                                                      const int8_t *__restrict__ weight_t,
                                                      const half *__restrict__ scales_t,
                                                      half *__restrict__ output, int N, int K,
                                                      int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        const float w = static_cast<float>(weight_t[(size_t)col * K + k]) *
                        __half2float(scales_t[(size_t)col * scale_rows + (k / group_size)]);
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            acc[m] += __half2float(input[(size_t)m * K + k]) * w;
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// ---------------------------------------------------------------------------
// 列内置换布局的向量化解码 kernel（fast path，要求 K%128==0 且 group_size%128==0）。
//
// 布局契约（见 transpose_int8_permuted）：权重列内连续 4 字节（位置 128g+4L+j）
// 对应逻辑 k = L+32*(4g+j)。lane L 第 g 个 uint32 加载依次得到其原 stride-32
// k 序列的 4 个连续元素——每 lane 的 k 子集与累加顺序与标量 transposed kernel
// 完全一致，输出 bitwise 相同；scale 在每个 128-k 窗口内同组（gs%128==0 保证
// 窗口不跨组边界），每组一次加载、无需逐 k 整数除法。
// 收益机制（2026-11-30 微基准分解证据）：权重读取指令 4x 变宽提高每 warp 在途
// 字节数（kernel 为内存并行度受限而非带宽受限），并消除逐 k 除法依赖链。
// ---------------------------------------------------------------------------
template <int MVAL>
__global__ void w8a16_matmul_smallm_permuted_kernel(const half *__restrict__ input,
                                                    const int8_t *__restrict__ weight_p,
                                                    const half *__restrict__ scales_t,
                                                    half *__restrict__ output, int N, int K,
                                                    int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[(128 * g) / group_size]);
        const int      k0 = lane + 128 * g; // j=0 的 k；j 步进 32
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                acc[m] += __half2float(input[(size_t)m * K + k]) * w;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// M==1 置换布局向量化 decode kernel：与 smallm 版同一 k 序与归约结构。
__global__ void w8a16_matmul_m1_permuted_kernel(const half *__restrict__ input,
                                                const int8_t *__restrict__ weight_p,
                                                const half *__restrict__ scales_t,
                                                half *__restrict__ output, int N, int K,
                                                int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     sum = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[(128 * g) / group_size]);
        const int      k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            sum += __half2float(input[k0 + 32 * j]) * w;
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        output[col] = __float2half(sum);
    }
}

// FFN down projection residual epilogue：保持与 smallm/permuted kernel 相同的
// lane-k 子集、累加顺序和 warp 树归约。输出元素先按原 matmul 契约 round 到
// half，再按 add_inplace 契约读取 hidden、fp32 相加并 round 写回。每个输出
// 元素仍由同一个 warp 的 lane0 完整拥有，无跨线程依赖。
template <int MVAL>
__global__ void w8a16_matmul_smallm_permuted_residual_kernel(const half *__restrict__ input,
                                                             const int8_t *__restrict__ weight_p,
                                                             const half *__restrict__ scales_t,
                                                             half *__restrict__ hidden, int N,
                                                             int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[(128 * g) / group_size]);
        const int      k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                acc[m] += __half2float(input[(size_t)m * K + k]) * w;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(m) * N + col;
            const half   projected = __float2half(sum);
            const float  updated = __fadd_rn(__half2float(hidden[idx]), __half2float(projected));
            hidden[idx] = __float2half(updated);
        }
    }
}

// lane-permuted input residual kernel：与 w8a16_matmul_smallm_permuted_residual_kernel
// 保持完全相同的 lane-k 子集、j 升序累加、warp 树归约和 half/residual rounding。
// 差异只是 input_p[m*K+128g+4lane+j] 已经按同一 lane 置换布局存放，因此可一次
// 8-byte load 取得 j=0..3 的 activation，避免 4 次标量 stride-32 load。
template <int MVAL>
__global__ void w8a16_matmul_smallm_laneinput_permuted_residual_kernel(
    const half *__restrict__ input_p, const int8_t *__restrict__ weight_p,
    const half *__restrict__ scales_t, half *__restrict__ hidden, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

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

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(m) * N + col;
            const half   projected = __float2half(sum);
            const float  updated = __fadd_rn(__half2float(hidden[idx]), __half2float(projected));
            hidden[idx] = __float2half(updated);
        }
    }
}

// 原一 warp 一列 pair-wide residual kernel：保留给 N>1024 的通用形状 fallback，
// 避免在并行度已经充足的宽输出上承担 split-M2 的重复权重 decode 成本。
template <int MVAL>
__global__ void w8a16_matmul_smallm_pairinput_permuted_residual_kernel(
    const half *__restrict__ input_pw, const int8_t *__restrict__ weight_p,
    const half *__restrict__ scales_t, half *__restrict__ hidden, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       npairs = K / 256;

    for (int p = 0; p < npairs; ++p) {
        const int      g0 = 2 * p;
        const int      g1 = g0 + 1;
        const uint32_t wq0 = wrow[(size_t)g0 * 32 + lane];
        const uint32_t wq1 = wrow[(size_t)g1 * 32 + lane];
        const float    s0 = __half2float(srow[(128 * g0) / group_size]);
        const float    s1 = __half2float(srow[(128 * g1) / group_size]);
        float          wf0[4], wf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = static_cast<float>(static_cast<int8_t>((wq0 >> (8 * j)) & 0xff)) * s0;
            wf1[j] = static_cast<float>(static_cast<int8_t>((wq1 >> (8 * j)) & 0xff)) * s1;
        }
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_pw + (size_t)m * K + 256 * p + 8 * lane;
            const uint4 xv = *reinterpret_cast<const uint4 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            const half2 x45 = *reinterpret_cast<const half2 *>(&xv.z);
            const half2 x67 = *reinterpret_cast<const half2 *>(&xv.w);
            acc[m] += __half2float(x01.x) * wf0[0];
            acc[m] += __half2float(x01.y) * wf0[1];
            acc[m] += __half2float(x23.x) * wf0[2];
            acc[m] += __half2float(x23.y) * wf0[3];
            acc[m] += __half2float(x45.x) * wf1[0];
            acc[m] += __half2float(x45.y) * wf1[1];
            acc[m] += __half2float(x67.x) * wf1[2];
            acc[m] += __half2float(x67.y) * wf1[3];
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(m) * N + col;
            const half   projected = __float2half(sum);
            const float  updated = __fadd_rn(__half2float(hidden[idx]), __half2float(projected));
            hidden[idx] = __float2half(updated);
        }
    }
}

// pair-wide input residual kernel：input_pw 把同一 lane 在两个相邻 128-k
// group 中的 activation 按“第一个 group j=0..3、第二个 group j=0..3”连续
// 摆放。kernel 仍按相同逻辑顺序累加；lane-k 子集、scale 选择、warp 树归约、
// GEMV half round 和 residual fp32 add+round 都与 laneinput/standard residual
// 完全相同。差异只是每行每 256-k pair 用一次 16-byte load 取得 8 个 activation。
//
// split-M2：N=896 的一 warp 一列只有 896 warps，长 K 循环受低并行度影响。
// 每输出列改为 2 个同 block warp，各持有 MVAL 行（M=4 用 MVAL=2，M=8 用 MVAL=4）；
// block 4 warps 负责 2 列，grid=ceil(N/2)。每一行的 lane-k 子集、累加顺序、树归约
// 与 residual epilogue 不变，因此输出 bitwise 等价；两 warp 读同一列权重希望由 L1 共享。
template <int MVAL>
__global__ void w8a16_matmul_smallm_pairinput_permuted_residual_splitm2_kernel(
    const half *__restrict__ input_pw, const int8_t *__restrict__ weight_p,
    const half *__restrict__ scales_t, half *__restrict__ hidden, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int cols_per_block = warps_per_block / 2;
    const int warp_in_block = threadIdx.x / 32;
    const int col = blockIdx.x * cols_per_block + warp_in_block / 2;
    if (col >= N) return;
    const int row_base = (warp_in_block % 2) * MVAL;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       npairs = K / 256;

    for (int p = 0; p < npairs; ++p) {
        const int      g0 = 2 * p;
        const int      g1 = g0 + 1;
        const uint32_t wq0 = wrow[(size_t)g0 * 32 + lane];
        const uint32_t wq1 = wrow[(size_t)g1 * 32 + lane];
        const float    s0 = __half2float(srow[(128 * g0) / group_size]);
        const float    s1 = __half2float(srow[(128 * g1) / group_size]);
        float          wf0[4], wf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = static_cast<float>(static_cast<int8_t>((wq0 >> (8 * j)) & 0xff)) * s0;
            wf1[j] = static_cast<float>(static_cast<int8_t>((wq1 >> (8 * j)) & 0xff)) * s1;
        }
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_pw + (size_t)(row_base + m) * K + 256 * p + 8 * lane;
            const uint4 xv = *reinterpret_cast<const uint4 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            const half2 x45 = *reinterpret_cast<const half2 *>(&xv.z);
            const half2 x67 = *reinterpret_cast<const half2 *>(&xv.w);
            acc[m] += __half2float(x01.x) * wf0[0];
            acc[m] += __half2float(x01.y) * wf0[1];
            acc[m] += __half2float(x23.x) * wf0[2];
            acc[m] += __half2float(x23.y) * wf0[3];
            acc[m] += __half2float(x45.x) * wf1[0];
            acc[m] += __half2float(x45.y) * wf1[1];
            acc[m] += __half2float(x67.x) * wf1[2];
            acc[m] += __half2float(x67.y) * wf1[3];
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(row_base + m) * N + col;
            const half   projected = __float2half(sum);
            const float  updated = __fadd_rn(__half2float(hidden[idx]), __half2float(projected));
            hidden[idx] = __float2half(updated);
        }
    }
}

// lane-permuted input non-residual kernel：主循环与 residual 变体完全相同，
// 只把每个输出按原 small-M GEMV 契约 round 到 half 并写独立 output。
// 该入口服务 attention o projection 等下游仍需要 projection output 的场景；
// 不改变 lane-k 子集、j 升序累加或 warp 树归约。
template <int MVAL>
__global__ void w8a16_matmul_smallm_laneinput_permuted_kernel(const half *__restrict__ input_p,
                                                              const int8_t *__restrict__ weight_p,
                                                              const half *__restrict__ scales_t,
                                                              half *__restrict__ output, int N,
                                                              int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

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

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// o projection laneinput non-residual 的 split-M2 变体：每输出列 2 个同 block warp，
// 各持有 MVAL 行（当前生产仅 M=8/MVAL=4），block 4 warps 负责 2 列，grid=ceil(N/2)。
// 每一行的 lane-k 子集、j 升序累加、warp 树归约与 half round 都与上面单 warp 版本相同。
template <int MVAL>
__global__ void w8a16_matmul_smallm_laneinput_permuted_splitm2_kernel(
    const half *__restrict__ input_p, const int8_t *__restrict__ weight_p,
    const half *__restrict__ scales_t, half *__restrict__ output, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int cols_per_block = warps_per_block / 2;
    const int warp_in_block = threadIdx.x / 32;
    const int col = blockIdx.x * cols_per_block + warp_in_block / 2;
    if (col >= N) return;
    const int row_base = (warp_in_block % 2) * MVAL;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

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
            const half *xbase = input_p + (size_t)(row_base + m) * K + 128 * g + 4 * lane;
            const uint2 xv = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            acc[m] += __half2float(x01.x) * wf[0];
            acc[m] += __half2float(x01.y) * wf[1];
            acc[m] += __half2float(x23.x) * wf[2];
            acc[m] += __half2float(x23.y) * wf[3];
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)(row_base + m) * N + col] = __float2half(sum);
    }
}

struct W8A16SmallMOperand {
    const int8_t *weight_t;
    const half   *scales_t;
    half         *output;
    int           N;
};

template <int COUNT>
struct W8A16SmallMOperands {
    W8A16SmallMOperand ops[COUNT];
};

template <int MVAL, int COUNT>
__global__ void w8a16_matmul_smallm_fused_transposed_kernel(const half *__restrict__ input,
                                                            W8A16SmallMOperands<COUNT> operands,
                                                            int total_n, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int flat_col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (flat_col >= total_n) return;

    int           base = 0;
    int           col = 0;
    int           out_n = 0;
    const int8_t *weight_t = nullptr;
    const half   *scales_t = nullptr;
    half         *output = nullptr;
#pragma unroll
    for (int part = 0; part < COUNT; ++part) {
        const int part_end = base + operands.ops[part].N;
        if (flat_col < part_end && output == nullptr) {
            col = flat_col - base;
            out_n = operands.ops[part].N;
            weight_t = operands.ops[part].weight_t;
            scales_t = operands.ops[part].scales_t;
            output = operands.ops[part].output;
        }
        base = part_end;
    }
    if (output == nullptr) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        const float w = static_cast<float>(weight_t[(size_t)col * K + k]) *
                        __half2float(scales_t[(size_t)col * scale_rows + (k / group_size)]);
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            acc[m] += __half2float(input[(size_t)m * K + k]) * w;
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * out_n + col] = __float2half(sum);
    }
}

// 列内置换布局的融合向量化解码 kernel（fast path，要求 K%128==0 且
// group_size%128==0）。布局契约与 bitwise 论证同 w8a16_matmul_smallm_permuted_
// kernel：每 lane 的 k 子集与累加顺序与标量 fused_transposed kernel 完全一致，
// 输出 bitwise 相同。外层 flat_col→operand 映射与标量版逐行相同。
template <int MVAL, int COUNT>
__global__ void w8a16_matmul_smallm_fused_permuted_kernel(const half *__restrict__ input,
                                                          W8A16SmallMOperands<COUNT> operands,
                                                          int total_n, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int flat_col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (flat_col >= total_n) return;

    int           base = 0;
    int           col = 0;
    int           out_n = 0;
    const int8_t *weight_p = nullptr;
    const half   *scales_t = nullptr;
    half         *output = nullptr;
#pragma unroll
    for (int part = 0; part < COUNT; ++part) {
        const int part_end = base + operands.ops[part].N;
        if (flat_col < part_end && output == nullptr) {
            col = flat_col - base;
            out_n = operands.ops[part].N;
            weight_p = operands.ops[part].weight_t;
            scales_t = operands.ops[part].scales_t;
            output = operands.ops[part].output;
        }
        base = part_end;
    }
    if (output == nullptr) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[(128 * g) / group_size]);
        const int      k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                acc[m] += __half2float(input[(size_t)m * K + k]) * w;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * out_n + col] = __float2half(sum);
    }
}

// laneinput fused small-M variant. input_p is already in the same lane
// permutation used by the permuted weight columns, so each lane reads its four
// activations in a 128-k group with one 8-byte load. Operand selection, flat
// column mapping, lane-k subsets, ascending j accumulation, warp reduction,
// and final half rounding are unchanged from the standard-input fused kernel.
template <int MVAL, int COUNT>
__global__ void
w8a16_matmul_smallm_fused_laneinput_permuted_kernel(const half *__restrict__ input_p,
                                                    W8A16SmallMOperands<COUNT> operands,
                                                    int total_n, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int flat_col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (flat_col >= total_n) return;

    int           base = 0;
    int           col = 0;
    int           out_n = 0;
    const int8_t *weight_p = nullptr;
    const half   *scales_t = nullptr;
    half         *output = nullptr;
#pragma unroll
    for (int part = 0; part < COUNT; ++part) {
        const int part_end = base + operands.ops[part].N;
        if (flat_col < part_end && output == nullptr) {
            col = flat_col - base;
            out_n = operands.ops[part].N;
            weight_p = operands.ops[part].weight_t;
            scales_t = operands.ops[part].scales_t;
            output = operands.ops[part].output;
        }
        base = part_end;
    }
    if (output == nullptr) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m)
        acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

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
            const float x0 = __half2float(x01.x);
            const float x1 = __half2float(x01.y);
            const float x2 = __half2float(x23.x);
            const float x3 = __half2float(x23.y);
            acc[m] += x0 * wf[0];
            acc[m] += x1 * wf[1];
            acc[m] += x2 * wf[2];
            acc[m] += x3 * wf[3];
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * out_n + col] = __float2half(sum);
    }
}

// gate/up + SiLU-mul epilogue：同一个 warp 归约相同列编号的 gate/up 两列。
// 这不改变任一输出的 lane-k 子集或累加顺序；相比把 gate/up 分到配对 warp 后再用
// shared memory 交换，sm_120 实测总 warp 数减半反而提高在途字节与 batch small-M
// 效率，因此采用该布局。GEMV 归约后先 round 到 half，再按 silu_mul_inplace 的
// 同一浮点操作顺序写最终 gate。
template <int MVAL, bool DUALWRITE, bool PAIR_OUTPUT>
__global__ void w8a16_matmul_smallm_gateup_silu_permuted_kernel(
    const half *__restrict__ input, const int8_t *__restrict__ gate_weight_p,
    const half *__restrict__ gate_scales_t, const int8_t *__restrict__ up_weight_p,
    const half *__restrict__ up_scales_t, half *__restrict__ output,
    half *__restrict__ output_lane_permuted, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc_gate[MVAL], acc_up[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        acc_gate[m] = 0.0f;
        acc_up[m] = 0.0f;
    }

    const uint32_t *gate_wrow =
        reinterpret_cast<const uint32_t *>(gate_weight_p + (size_t)col * K);
    const uint32_t *up_wrow = reinterpret_cast<const uint32_t *>(up_weight_p + (size_t)col * K);
    const half     *gate_srow = gate_scales_t + (size_t)col * scale_rows;
    const half     *up_srow = up_scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t gate_wq = gate_wrow[(size_t)g * 32 + lane];
        const uint32_t up_wq = up_wrow[(size_t)g * 32 + lane];
        const float    gate_s = __half2float(gate_srow[(128 * g) / group_size]);
        const float    up_s = __half2float(up_srow[(128 * g) / group_size]);
        const int      k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float gate_w =
                static_cast<float>(static_cast<int8_t>((gate_wq >> (8 * j)) & 0xff)) * gate_s;
            const float up_w =
                static_cast<float>(static_cast<int8_t>((up_wq >> (8 * j)) & 0xff)) * up_s;
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                const float x = __half2float(input[(size_t)m * K + k]);
                acc_gate[m] += x * gate_w;
                acc_up[m] += x * up_w;
            }
        }
    }

    const auto store_singlewrite = [&] {
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const float sum_gate = warp_reduce_sum(acc_gate[m]);
            const float sum_up = warp_reduce_sum(acc_up[m]);
            if (lane == 0) {
                // 先复现原 GEMV 写回的 half round，再进入 elementwise epilogue。
                const float g = __half2float(__float2half(sum_gate));
                const float u = __half2float(__float2half(sum_up));
                const float silu = g / (1.0f + expf(-g));
                output[(size_t)m * N + col] = __float2half(silu * u);
            }
        }
    };
    if constexpr (!DUALWRITE) {
        store_singlewrite();
        return;
    }
    // host 分派不会给 dual-write instantiation 传 nullptr；该运行时分支不是为了生产
    // fallback，而是 nvcc 13.3/sm_120 上实测更快的 unified codegen 形态，不能“清理”。
    if (output_lane_permuted == nullptr) {
        store_singlewrite();
        return;
    }

    // 双写时每行仍只在 lane0 计算一次 epilogue，然后把同一 half bit 广播给
    // 负责 standard/permuted 两个 store 的 lane。这样 M 行的两份布局可以用一次
    // predicated store 写出，避免 lane0 串行发射 2*M 条半字 store；每个 bit 仍与
    // 单写路径完全相同。
    unsigned short my_bits = 0;
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum_gate = warp_reduce_sum(acc_gate[m]);
        const float sum_up = warp_reduce_sum(acc_up[m]);
        half          activated = __ushort_as_half(0);
        if (lane == 0) {
            const float g = __half2float(__float2half(sum_gate));
            const float u = __half2float(__float2half(sum_up));
            const float silu = g / (1.0f + expf(-g));
            activated = __float2half(silu * u);
        }
        const unsigned short bits = __shfl_sync(FULL_MASK, __half_as_ushort(activated), 0);
        if (lane == m || lane == m + MVAL) {
            my_bits = bits;
        }
    }

    const size_t r = static_cast<size_t>(col);
    size_t       pos = 0;
    if constexpr (PAIR_OUTPUT) {
        // 256-k pair layout：同一 lane 的两个相邻 128-group packet 连续摆放。
        // 低位为 lane*8 + group_parity*4 + j；纯索引置换，不改变 bit。
        pos = (r & ~static_cast<size_t>(255)) | ((r & 31) << 3) | (((r >> 7) & 1) << 2) |
              ((r >> 5) & 3);
    } else {
        pos = (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
    }
    half          *dst = nullptr;
    if (lane < MVAL) {
        dst = output + (size_t)lane * N + col;
    } else if (lane < 2 * MVAL) {
        const int m = lane - MVAL;
        dst = output_lane_permuted + (size_t)m * N + pos;
    }
    if (dst != nullptr) {
        *dst = __ushort_as_half(my_bits);
    }
}

// laneinput gate/up + SiLU-mul variant. input_p is already in the same lane
// permutation used by the permuted weight layout, so each lane reads its four
// activations in a 128-k group with one 8-byte load. The per-lane k subset,
// ascending j accumulation order, warp tree reduction, GEMV half round, and
// SiLU epilogue are unchanged from the standard-input kernel above.
template <int MVAL, bool DUALWRITE, bool PAIR_OUTPUT>
__global__ void w8a16_matmul_smallm_gateup_silu_laneinput_permuted_kernel(
    const half *__restrict__ input_p, const int8_t *__restrict__ gate_weight_p,
    const half *__restrict__ gate_scales_t, const int8_t *__restrict__ up_weight_p,
    const half *__restrict__ up_scales_t, half *__restrict__ output,
    half *__restrict__ output_lane_permuted, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float     acc_gate[MVAL], acc_up[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        acc_gate[m] = 0.0f;
        acc_up[m] = 0.0f;
    }

    const uint32_t *gate_wrow = reinterpret_cast<const uint32_t *>(gate_weight_p + (size_t)col * K);
    const uint32_t *up_wrow = reinterpret_cast<const uint32_t *>(up_weight_p + (size_t)col * K);
    const half     *gate_srow = gate_scales_t + (size_t)col * scale_rows;
    const half     *up_srow = up_scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t gate_wq = gate_wrow[(size_t)g * 32 + lane];
        const uint32_t up_wq = up_wrow[(size_t)g * 32 + lane];
        const float    gate_s = __half2float(gate_srow[(128 * g) / group_size]);
        const float    up_s = __half2float(up_srow[(128 * g) / group_size]);
        float          gate_wf[4], up_wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gate_wf[j] =
                static_cast<float>(static_cast<int8_t>((gate_wq >> (8 * j)) & 0xff)) * gate_s;
            up_wf[j] = static_cast<float>(static_cast<int8_t>((up_wq >> (8 * j)) & 0xff)) * up_s;
        }
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_p + (size_t)m * K + 128 * g + 4 * lane;
            const uint2 xv = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            const float x0 = __half2float(x01.x);
            const float x1 = __half2float(x01.y);
            const float x2 = __half2float(x23.x);
            const float x3 = __half2float(x23.y);
            acc_gate[m] += x0 * gate_wf[0];
            acc_up[m] += x0 * up_wf[0];
            acc_gate[m] += x1 * gate_wf[1];
            acc_up[m] += x1 * up_wf[1];
            acc_gate[m] += x2 * gate_wf[2];
            acc_up[m] += x2 * up_wf[2];
            acc_gate[m] += x3 * gate_wf[3];
            acc_up[m] += x3 * up_wf[3];
        }
    }

    const auto store_singlewrite = [&] {
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const float sum_gate = warp_reduce_sum(acc_gate[m]);
            const float sum_up = warp_reduce_sum(acc_up[m]);
            if (lane == 0) {
                // 先复现原 GEMV 写回的 half round，再进入 elementwise epilogue。
                const float g = __half2float(__float2half(sum_gate));
                const float u = __half2float(__float2half(sum_up));
                const float silu = g / (1.0f + expf(-g));
                output[(size_t)m * N + col] = __float2half(silu * u);
            }
        }
    };
    if constexpr (!DUALWRITE) {
        store_singlewrite();
        return;
    }
    // 与 standard-input dual-write 一样保留运行时 null 分支：host 不会走该分支，
    // 但强制删除它会改变 nvcc 13.3/sm_120 的寄存器/指令调度，必须单独测量后才能清理。
    if (output_lane_permuted == nullptr) {
        store_singlewrite();
        return;
    }

    unsigned short my_bits = 0;
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum_gate = warp_reduce_sum(acc_gate[m]);
        const float sum_up = warp_reduce_sum(acc_up[m]);
        half        activated = __ushort_as_half(0);
        if (lane == 0) {
            const float g = __half2float(__float2half(sum_gate));
            const float u = __half2float(__float2half(sum_up));
            const float silu = g / (1.0f + expf(-g));
            activated = __float2half(silu * u);
        }
        const unsigned short bits = __shfl_sync(FULL_MASK, __half_as_ushort(activated), 0);
        if (lane == m || lane == m + MVAL) {
            my_bits = bits;
        }
    }

    const size_t r = static_cast<size_t>(col);
    size_t       pos = 0;
    if constexpr (PAIR_OUTPUT) {
        // 256-k pair layout：同一 lane 的两个相邻 128-group packet 连续摆放。
        // 低位为 lane*8 + group_parity*4 + j；纯索引置换，不改变 bit。
        pos = (r & ~static_cast<size_t>(255)) | ((r & 31) << 3) | (((r >> 7) & 1) << 2) |
              ((r >> 5) & 3);
    } else {
        pos = (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
    }
    half        *dst = nullptr;
    if (lane < MVAL) {
        dst = output + (size_t)lane * N + col;
    } else if (lane < 2 * MVAL) {
        const int m = lane - MVAL;
        dst = output_lane_permuted + (size_t)m * N + pos;
    }
    if (dst != nullptr) {
        *dst = __ushort_as_half(my_bits);
    }
}

template <int COUNT>
static bool launchSmallMFused(const half *input, const W8A16SmallMOperand *ops, int M, int K,
                              int group_size, cudaStream_t stream) {
    if (input == nullptr || K <= 0 || group_size <= 0) return false;
    int total_n = 0;
    for (int i = 0; i < COUNT; ++i) {
        if (ops[i].weight_t == nullptr || ops[i].scales_t == nullptr || ops[i].output == nullptr ||
            ops[i].N <= 0) {
            return false;
        }
        total_n += ops[i].N;
    }

    constexpr int              WARPS_PER_BLOCK = 4;
    dim3                       block(WARPS_PER_BLOCK * 32);
    dim3                       grid((total_n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    W8A16SmallMOperands<COUNT> operands{};
    for (int i = 0; i < COUNT; ++i)
        operands.ops[i] = ops[i];

    // 布局分流（与 loader 的 transpose_int8_permuted 同一 K%128 规则）：
    // K%128==0 时 data_t 为列内置换布局——gs%128==0 走向量化 permuted kernel
    // （bitwise 等价），gs%128!=0（生产不存在）拒绝融合、由调用方回退逐投影
    // permuted 入口；K%128!=0 时布局为标准转置，沿用标量 fused kernel。
    const bool layout_permuted = (K % 128 == 0);
    if (layout_permuted && group_size % 128 != 0) {
        return false;
    }

    switch (M) {
    case 1: {
        // M=1 单流 decode：融合 kernel 与逐投影 m1 入口逐位等价（同 lane-k 子集、
        // 同归约顺序、同树归约），收益来自 kernel 合并后的并行度（qkv 融合
        // total_n=1152 对比 k/v 单投影仅 128 warps）与 launch 边界减少。
        // arch 门控：RTX 4090（sm_89）上 M=1 融合的冷权重链收益不稳定且可低于
        // 1.0（见 2026-11-29-fused-shared-input-smallm 笔记），而 RTX 5070 Ti
        // （sm_120）链上配对 1.38x 稳定——跨代结论反转，仅对 cc 12.x 启用，
        // 其余架构保持逐投影回退。证据：
        // docs/performance/results/2026-12-22-rtx5070ti-m1-fused-projections.md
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
        if (layout_permuted) {
            w8a16_matmul_smallm_fused_permuted_kernel<1, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        } else {
            w8a16_matmul_smallm_fused_transposed_kernel<1, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        }
        return true;
    }
    case 2:
        if (layout_permuted) {
            w8a16_matmul_smallm_fused_permuted_kernel<2, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        } else {
            w8a16_matmul_smallm_fused_transposed_kernel<2, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        }
        return true;
    case 4:
        if (layout_permuted) {
            w8a16_matmul_smallm_fused_permuted_kernel<4, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        } else {
            w8a16_matmul_smallm_fused_transposed_kernel<4, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        }
        return true;
    case 8:
        if (layout_permuted) {
            w8a16_matmul_smallm_fused_permuted_kernel<8, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        } else {
            w8a16_matmul_smallm_fused_transposed_kernel<8, COUNT>
                <<<grid, block, 0, stream>>>(input, operands, total_n, K, group_size);
        }
        return true;
    default:
        return false;
    }
}

template <int COUNT>
static bool launchSmallMFusedLaneInput(const half *input_p, const W8A16SmallMOperand *ops, int M,
                                       int K, int group_size, cudaStream_t stream) {
    if (input_p == nullptr || K <= 0 || group_size <= 0 || g_force_reference) return false;
    if ((K % 128) != 0 || (group_size % 128) != 0) return false;

    int total_n = 0;
    for (int i = 0; i < COUNT; ++i) {
        if (ops[i].weight_t == nullptr || ops[i].scales_t == nullptr || ops[i].output == nullptr ||
            ops[i].output == input_p || ops[i].N <= 0) {
            return false;
        }
        total_n += ops[i].N;
    }

    // input layout 变体先限制在 cc 12.x、M=4/8 的评估/生产候选边界；其他架构
    // 和小 M 保留 standard-input fused/逐投影路径。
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

    constexpr int              WARPS_PER_BLOCK = 4;
    dim3                       block(WARPS_PER_BLOCK * 32);
    dim3                       grid((total_n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    W8A16SmallMOperands<COUNT> operands{};
    for (int i = 0; i < COUNT; ++i)
        operands.ops[i] = ops[i];

    switch (M) {
    case 4:
        w8a16_matmul_smallm_fused_laneinput_permuted_kernel<4, COUNT>
            <<<grid, block, 0, stream>>>(input_p, operands, total_n, K, group_size);
        return true;
    case 8:
        w8a16_matmul_smallm_fused_laneinput_permuted_kernel<8, COUNT>
            <<<grid, block, 0, stream>>>(input_p, operands, total_n, K, group_size);
        return true;
    default:
        return false;
    }
}

bool w8a16_matmul3_same_input_laneinput_permuted(const half *input_p, const int8_t *weight0_t,
                                                 const half *scales0_t, half *output0, int n0,
                                                 const int8_t *weight1_t, const half *scales1_t,
                                                 half *output1, int n1, const int8_t *weight2_t,
                                                 const half *scales2_t, half *output2, int n2,
                                                 int M, int K, int group_size,
                                                 cudaStream_t stream) {
    const W8A16SmallMOperand ops[3] = {{weight0_t, scales0_t, output0, n0},
                                       {weight1_t, scales1_t, output1, n1},
                                       {weight2_t, scales2_t, output2, n2}};
    return launchSmallMFusedLaneInput<3>(input_p, ops, M, K, group_size, stream);
}

bool w8a16_matmul3_same_input_transposed(const half *input, const int8_t *weight0_t,
                                         const half *scales0_t, half *output0, int n0,
                                         const int8_t *weight1_t, const half *scales1_t,
                                         half *output1, int n1, const int8_t *weight2_t,
                                         const half *scales2_t, half *output2, int n2, int M, int K,
                                         int group_size, cudaStream_t stream) {
    const W8A16SmallMOperand ops[3] = {{weight0_t, scales0_t, output0, n0},
                                       {weight1_t, scales1_t, output1, n1},
                                       {weight2_t, scales2_t, output2, n2}};
    return launchSmallMFused<3>(input, ops, M, K, group_size, stream);
}

bool w8a16_matmul2_same_input_transposed(const half *input, const int8_t *weight0_t,
                                         const half *scales0_t, half *output0, int n0,
                                         const int8_t *weight1_t, const half *scales1_t,
                                         half *output1, int n1, int M, int K, int group_size,
                                         cudaStream_t stream) {
    const W8A16SmallMOperand ops[2] = {{weight0_t, scales0_t, output0, n0},
                                       {weight1_t, scales1_t, output1, n1}};
    return launchSmallMFused<2>(input, ops, M, K, group_size, stream);
}

template <int MVAL>
static bool launchGateUpSiluPermutedKernel(const half *input, const int8_t *gate_weight_t,
                                           const half *gate_scales_t, const int8_t *up_weight_t,
                                           const half *up_scales_t, half *output,
                                           half *output_lane_permuted, int N, int K,
                                           int group_size, bool pair_output, dim3 grid, dim3 block,
                                           cudaStream_t stream) {
    if (output_lane_permuted != nullptr) {
        if (pair_output) {
            w8a16_matmul_smallm_gateup_silu_permuted_kernel<MVAL, true, true>
                <<<grid, block, 0, stream>>>(input, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, output_lane_permuted, N, K,
                                             group_size);
        } else {
            w8a16_matmul_smallm_gateup_silu_permuted_kernel<MVAL, true, false>
                <<<grid, block, 0, stream>>>(input, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, output_lane_permuted, N, K,
                                             group_size);
        }
    } else {
        w8a16_matmul_smallm_gateup_silu_permuted_kernel<MVAL, false, false>
            <<<grid, block, 0, stream>>>(input, gate_weight_t, gate_scales_t, up_weight_t,
                                         up_scales_t, output, nullptr, N, K, group_size);
    }
    return true;
}

static bool launchGateUpSiluPermuted(const half *input, const int8_t *gate_weight_t,
                                     const half *gate_scales_t, const int8_t *up_weight_t,
                                     const half *up_scales_t, half *output,
                                     half *output_lane_permuted, int N, int M, int K,
                                     int group_size, bool pair_output, cudaStream_t stream) {
    if (input == nullptr || gate_weight_t == nullptr || gate_scales_t == nullptr ||
        up_weight_t == nullptr || up_scales_t == nullptr || output == nullptr || M <= 0 || N <= 0 ||
        K <= 0 || group_size <= 0 || g_force_reference) {
        return false;
    }
    if ((K % 128) != 0 || (group_size % 128) != 0) {
        return false;
    }
    const int layout_mod = pair_output ? 256 : 128;
    if (output_lane_permuted != nullptr &&
        (output_lane_permuted == output || (N % layout_mod) != 0)) {
        return false;
    }

    // 与 M=1 shared-input fusion 一样，跨代性能结论可能反转；该 epilogue 只在已验证的
    // cc 12.x 生产目标启用，其余架构保留原 fused projection + silu kernel 链。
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

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    switch (M) {
    case 1:
        return launchGateUpSiluPermutedKernel<1>(input, gate_weight_t, gate_scales_t,
                                                 up_weight_t, up_scales_t, output,
                                                 output_lane_permuted, N, K, group_size,
                                                 pair_output, grid, block, stream);
    case 2:
        return launchGateUpSiluPermutedKernel<2>(input, gate_weight_t, gate_scales_t,
                                                 up_weight_t, up_scales_t, output,
                                                 output_lane_permuted, N, K, group_size,
                                                 pair_output, grid, block, stream);
    case 4:
        return launchGateUpSiluPermutedKernel<4>(input, gate_weight_t, gate_scales_t,
                                                 up_weight_t, up_scales_t, output,
                                                 output_lane_permuted, N, K, group_size,
                                                 pair_output, grid, block, stream);
    case 8:
        return launchGateUpSiluPermutedKernel<8>(input, gate_weight_t, gate_scales_t,
                                                 up_weight_t, up_scales_t, output,
                                                 output_lane_permuted, N, K, group_size,
                                                 pair_output, grid, block, stream);
    default:
        return false;
    }
}

bool w8a16_matmul2_silu_mul_same_input_permuted(
    const half *input, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, int N, int M, int K,
    int group_size, cudaStream_t stream) {
    return launchGateUpSiluPermuted(input, gate_weight_t, gate_scales_t, up_weight_t, up_scales_t,
                                    output, nullptr, N, M, K, group_size, false, stream);
}

bool w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
    const half *input, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output,
    half *output_lane_permuted, int N, int M, int K, int group_size, cudaStream_t stream) {
    if (output_lane_permuted == nullptr) {
        return false;
    }
    return launchGateUpSiluPermuted(input, gate_weight_t, gate_scales_t, up_weight_t, up_scales_t,
                                    output, output_lane_permuted, N, M, K, group_size, false, stream);
}


bool w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
    const half *input, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_permuted, int N,
    int M, int K, int group_size, cudaStream_t stream) {
    if (output_permuted == nullptr) {
        return false;
    }
    return launchGateUpSiluPermuted(input, gate_weight_t, gate_scales_t, up_weight_t, up_scales_t,
                                    output, output_permuted, N, M, K, group_size, true, stream);
}

template <int MVAL>
static bool launchGateUpSiluLaneInputPermutedKernel(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_lane_permuted,
    int N, int K, int group_size, bool pair_output, dim3 grid, dim3 block, cudaStream_t stream) {
    if (output_lane_permuted != nullptr) {
        if (pair_output) {
            w8a16_matmul_smallm_gateup_silu_laneinput_permuted_kernel<MVAL, true, true>
                <<<grid, block, 0, stream>>>(input_p, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, output_lane_permuted, N, K,
                                             group_size);
        } else {
            w8a16_matmul_smallm_gateup_silu_laneinput_permuted_kernel<MVAL, true, false>
                <<<grid, block, 0, stream>>>(input_p, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, output_lane_permuted, N, K,
                                             group_size);
        }
    } else {
        w8a16_matmul_smallm_gateup_silu_laneinput_permuted_kernel<MVAL, false, false>
            <<<grid, block, 0, stream>>>(input_p, gate_weight_t, gate_scales_t, up_weight_t,
                                         up_scales_t, output, nullptr, N, K, group_size);
    }
    return true;
}

static bool launchGateUpSiluLaneInputPermuted(const half *input_p, const int8_t *gate_weight_t,
                                              const half *gate_scales_t, const int8_t *up_weight_t,
                                              const half *up_scales_t, half *output,
                                              half *output_lane_permuted, int N, int M, int K,
                                              int group_size, bool pair_output,
                                              cudaStream_t stream) {
    if (input_p == nullptr || gate_weight_t == nullptr || gate_scales_t == nullptr ||
        up_weight_t == nullptr || up_scales_t == nullptr || output == nullptr ||
        output == input_p || (output_lane_permuted != nullptr && output_lane_permuted == input_p) ||
        M <= 0 || N <= 0 || K <= 0 || group_size <= 0 || g_force_reference) {
        return false;
    }
    if ((K % 128) != 0 || (group_size % 128) != 0) {
        return false;
    }
    const int layout_mod = pair_output ? 256 : 128;
    if (output_lane_permuted != nullptr &&
        (output_lane_permuted == output || (N % layout_mod) != 0)) {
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

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    switch (M) {
    case 4:
        return launchGateUpSiluLaneInputPermutedKernel<4>(
            input_p, gate_weight_t, gate_scales_t, up_weight_t, up_scales_t, output,
            output_lane_permuted, N, K, group_size, pair_output, grid, block, stream);
    case 8:
        return launchGateUpSiluLaneInputPermutedKernel<8>(
            input_p, gate_weight_t, gate_scales_t, up_weight_t, up_scales_t, output,
            output_lane_permuted, N, K, group_size, pair_output, grid, block, stream);
    default:
        return false;
    }
}

bool w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, int N, int M, int K,
    int group_size, cudaStream_t stream) {
    return launchGateUpSiluLaneInputPermuted(input_p, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, nullptr, N, M, K, group_size,
                                             false, stream);
}

bool w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_lane_permuted,
    int N, int M, int K, int group_size, cudaStream_t stream) {
    if (output_lane_permuted == nullptr) {
        return false;
    }
    return launchGateUpSiluLaneInputPermuted(input_p, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, output_lane_permuted, N, M, K,
                                             group_size, false, stream);
}


bool w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_permuted, int N,
    int M, int K, int group_size, cudaStream_t stream) {
    if (output_permuted == nullptr) {
        return false;
    }
    return launchGateUpSiluLaneInputPermuted(input_p, gate_weight_t, gate_scales_t, up_weight_t,
                                             up_scales_t, output, output_permuted, N, M, K,
                                             group_size, true, stream);
}

void w8a16_matmul(const half *input, const int8_t *weight, const half *scales, half *output, int M,
                  int N, int K, int group_size, cudaStream_t stream) {
    w8a16_matmul(input, weight, scales, /*weight_t=*/nullptr, /*scales_t=*/nullptr, output, M, N, K,
                 group_size, stream);
}

void w8a16_matmul(const half *input, const int8_t *weight, const half *scales,
                  const int8_t *weight_t, const half *scales_t, half *output, int M, int N, int K,
                  int group_size, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0) {
        return;
    }

    if (g_force_reference) {
        w8a16_matmul_reference(input, weight, scales, output, M, N, K, group_size, stream);
        return;
    }

    // Autoregressive decode fast path: [1, K] @ [K, N].
    if (M == 1) {
        constexpr int WARPS_PER_BLOCK = 4; // 128 threads
        dim3          block(WARPS_PER_BLOCK * 32);
        dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        if (weight_t != nullptr && scales_t != nullptr) {
            w8a16_matmul_m1_transposed_kernel<<<grid, block, 0, stream>>>(input, weight_t, scales_t,
                                                                          output, N, K, group_size);
        } else {
            w8a16_matmul_m1_kernel<<<grid, block, 0, stream>>>(input, weight, scales, output, N, K,
                                                               group_size);
        }
        return;
    }

    // 小 M 批量 decode：转置布局可用时走 small-M 快路径（权重读取摊薄 M 行）。
    if (M > 1 && M <= kSmallMMax && weight_t != nullptr && scales_t != nullptr) {
        constexpr int WARPS_PER_BLOCK = 4; // 128 threads
        dim3          block(WARPS_PER_BLOCK * 32);
        dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        switch (M) {
        case 2:
            w8a16_matmul_smallm_transposed_kernel<2>
                <<<grid, block, 0, stream>>>(input, weight_t, scales_t, output, N, K, group_size);
            return;
        case 4:
            w8a16_matmul_smallm_transposed_kernel<4>
                <<<grid, block, 0, stream>>>(input, weight_t, scales_t, output, N, K, group_size);
            return;
        case 8:
            w8a16_matmul_smallm_transposed_kernel<8>
                <<<grid, block, 0, stream>>>(input, weight_t, scales_t, output, N, K, group_size);
            return;
        default:
            break; // 非 {2,4,8}：交回下方既有 reference/tiled 路由
        }
    }

    if (M * N < 4096) {
        w8a16_matmul_reference(input, weight, scales, output, M, N, K, group_size, stream);
        return;
    }

    dim3 block(TILE_N, TILE_M / 4);
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);

    w8a16_matmul_tiled_kernel<<<grid, block, 0, stream>>>(input, weight, scales, output, M, N, K,
                                                          group_size);
}

// 置换布局专用调度入口（wo/w2 等非融合投影专用；契约见 transpose_int8_permuted）。
// 布局推导规则与 loader 一致：K%128==0 时 weight_t 为列内置换布局，否则为标准
// 转置布局。fast path（K%128==0 且 gs%128==0 且 M∈{1,2,4,8}）走向量化置换
// kernel——输出与现行标量路径 bitwise 相同（每 lane k 子集与累加顺序不变）。
// 其余情形交回既有调度；K%128==0 但 gs%128!=0 的生产不存在情形（loader 恒
// gs=128）强制走非转置路径保证正确性。
void w8a16_matmul_permuted(const half *input, const int8_t *weight, const half *scales,
                           const int8_t *weight_t, const half *scales_t, half *output, int M, int N,
                           int K, int group_size, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0) {
        return;
    }
    if (g_force_reference) {
        w8a16_matmul(input, weight, scales, output, M, N, K, group_size, stream);
        return;
    }

    const bool layout_permuted = (K % 128 == 0) && weight_t != nullptr && scales_t != nullptr;
    if (layout_permuted && group_size % 128 == 0) {
        constexpr int WARPS_PER_BLOCK = 4; // 128 threads，与标量 small-M 路径一致
        dim3          block(WARPS_PER_BLOCK * 32);
        dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        switch (M) {
        case 1:
            w8a16_matmul_m1_permuted_kernel<<<grid, block, 0, stream>>>(input, weight_t, scales_t,
                                                                        output, N, K, group_size);
            return;
        case 2:
            w8a16_matmul_smallm_permuted_kernel<2>
                <<<grid, block, 0, stream>>>(input, weight_t, scales_t, output, N, K, group_size);
            return;
        case 4:
            w8a16_matmul_smallm_permuted_kernel<4>
                <<<grid, block, 0, stream>>>(input, weight_t, scales_t, output, N, K, group_size);
            return;
        case 8:
            w8a16_matmul_smallm_permuted_kernel<8>
                <<<grid, block, 0, stream>>>(input, weight_t, scales_t, output, N, K, group_size);
            return;
        default:
            break; // 非 fast M（含 prefill 大 M）：与现行 dispatch 一致走非转置路径
        }
        w8a16_matmul(input, weight, scales, /*weight_t=*/nullptr, /*scales_t=*/nullptr, output, M,
                     N, K, group_size, stream);
        return;
    }

    if (!layout_permuted) {
        // K%128!=0 或缺转置缓冲：weight_t 为标准布局（loader 同一规则），沿用现行调度。
        w8a16_matmul(input, weight, scales, weight_t, scales_t, output, M, N, K, group_size,
                     stream);
        return;
    }

    // K%128==0 但 group_size%128!=0：布局已置换而向量化路径不支持该 gs。
    // 生产不存在（loader 恒 128）；强制非转置路径保证正确性。
    w8a16_matmul(input, weight, scales, /*weight_t=*/nullptr, /*scales_t=*/nullptr, output, M, N, K,
                 group_size, stream);
}

bool w8a16_matmul_permuted_residual(const half *input, const int8_t *weight, const half *scales,
                                    const int8_t *weight_t, const half *scales_t, half *hidden,
                                    int M, int N, int K, int group_size, cudaStream_t stream) {
    if (input == nullptr || weight == nullptr || scales == nullptr || weight_t == nullptr ||
        scales_t == nullptr || hidden == nullptr || M <= 0 || N <= 0 || K <= 0 || group_size <= 0 ||
        g_force_reference) {
        return false;
    }
    if ((K % 128) != 0 || (group_size % 128) != 0) {
        return false;
    }

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    switch (M) {
    case 1:
        w8a16_matmul_smallm_permuted_residual_kernel<1>
            <<<grid, block, 0, stream>>>(input, weight_t, scales_t, hidden, N, K, group_size);
        return true;
    case 2:
        w8a16_matmul_smallm_permuted_residual_kernel<2>
            <<<grid, block, 0, stream>>>(input, weight_t, scales_t, hidden, N, K, group_size);
        return true;
    case 4:
        w8a16_matmul_smallm_permuted_residual_kernel<4>
            <<<grid, block, 0, stream>>>(input, weight_t, scales_t, hidden, N, K, group_size);
        return true;
    case 8:
        w8a16_matmul_smallm_permuted_residual_kernel<8>
            <<<grid, block, 0, stream>>>(input, weight_t, scales_t, hidden, N, K, group_size);
        return true;
    default:
        return false;
    }
}

bool w8a16_matmul_laneinput_permuted(const half *input_p, const int8_t *weight, const half *scales,
                                     const int8_t *weight_t, const half *scales_t, half *output,
                                     int M, int N, int K, int group_size, cudaStream_t stream) {
    if (input_p == nullptr || weight == nullptr || scales == nullptr || weight_t == nullptr ||
        scales_t == nullptr || output == nullptr || output == input_p || M <= 0 || N <= 0 ||
        K <= 0 || group_size <= 0 || g_force_reference) {
        return false;
    }
    if ((K % 128) != 0 || (group_size % 128) != 0) {
        return false;
    }

    // 与 residual 变体同一启用边界：input layout 收益目前只在 cc 12.x、M=4/8
    // 的真实模型证据链内闭合；其他形状由调用方保留 standard-input fast path。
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

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    switch (M) {
    case 4: {
        dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        w8a16_matmul_smallm_laneinput_permuted_kernel<4>
            <<<grid, block, 0, stream>>>(input_p, weight_t, scales_t, output, N, K, group_size);
        return true;
    }
    case 8: {
        // 只有低 N 形状（当前生产 N=896）有 split-M2 正证据；宽输出回退原一 warp 一列
        // kernel，避免在并行度已充足时重复 decode 权重。
        if (N <= 1024) {
            dim3 grid((N + 1) / 2);
            w8a16_matmul_smallm_laneinput_permuted_splitm2_kernel<4>
                <<<grid, block, 0, stream>>>(input_p, weight_t, scales_t, output, N, K, group_size);
        } else {
            dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
            w8a16_matmul_smallm_laneinput_permuted_kernel<8>
                <<<grid, block, 0, stream>>>(input_p, weight_t, scales_t, output, N, K, group_size);
        }
        return true;
    }
    default:
        return false;
    }
}

bool w8a16_matmul_laneinput_permuted_residual(const half *input_p, const int8_t *weight,
                                              const half *scales, const int8_t *weight_t,
                                              const half *scales_t, half *hidden, int M, int N,
                                              int K, int group_size, cudaStream_t stream) {
    if (input_p == nullptr || weight == nullptr || scales == nullptr || weight_t == nullptr ||
        scales_t == nullptr || hidden == nullptr || M <= 0 || N <= 0 || K <= 0 || group_size <= 0 ||
        g_force_reference) {
        return false;
    }
    if ((K % 128) != 0 || (group_size % 128) != 0) {
        return false;
    }

    // input layout 优化的收益口径目前只在 RTX 5070 Ti/sm_120 冷权重 CUDA Graph
    // 原型中闭合；与其他 small-M epilogue 一样先限制在 cc 12.x。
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

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    // M=1/2 在真实模型 paged/continuous decode 配对测量中无净收益甚至退化：
    // input 复用太少，pack kernel 成本无法摊薄；low-level fast path 直接拒绝，
    // 由调用方走标准 input residual kernel。M=4/8 才有已闭合的正收益证据。
    switch (M) {
    case 4:
        w8a16_matmul_smallm_laneinput_permuted_residual_kernel<4>
            <<<grid, block, 0, stream>>>(input_p, weight_t, scales_t, hidden, N, K, group_size);
        return true;
    case 8:
        w8a16_matmul_smallm_laneinput_permuted_residual_kernel<8>
            <<<grid, block, 0, stream>>>(input_p, weight_t, scales_t, hidden, N, K, group_size);
        return true;
    default:
        return false;
    }
}


bool w8a16_matmul_pairinput_permuted_residual(const half *input_pw, const int8_t *weight,
                                              const half *scales, const int8_t *weight_t,
                                              const half *scales_t, half *hidden, int M, int N,
                                              int K, int group_size, cudaStream_t stream) {
    if (input_pw == nullptr || weight == nullptr || scales == nullptr || weight_t == nullptr ||
        scales_t == nullptr || hidden == nullptr || hidden == input_pw || M <= 0 || N <= 0 ||
        K <= 0 || group_size <= 0 || g_force_reference) {
        return false;
    }
    if ((K % 256) != 0 || (group_size % 128) != 0) {
        return false;
    }

    // 与 laneinput 一样先限制在已有生产证据的 cc 12.x、M=4/8。K%256==0 是
    // pair 布局完整平铺的硬条件；K%128==0 但不能整 pair 的形状必须由调用方
    // 回退 128-group laneinput 或 standard input。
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

    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    const bool    use_split_m2 = N <= 1024;
    switch (M) {
    case 4:
        if (use_split_m2) {
            dim3 grid((N + 1) / 2);
            w8a16_matmul_smallm_pairinput_permuted_residual_splitm2_kernel<2>
                <<<grid, block, 0, stream>>>(input_pw, weight_t, scales_t, hidden, N, K,
                                             group_size);
        } else {
            dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
            w8a16_matmul_smallm_pairinput_permuted_residual_kernel<4><<<grid, block, 0, stream>>>(
                input_pw, weight_t, scales_t, hidden, N, K, group_size);
        }
        return true;
    case 8:
        if (use_split_m2) {
            dim3 grid((N + 1) / 2);
            w8a16_matmul_smallm_pairinput_permuted_residual_splitm2_kernel<4>
                <<<grid, block, 0, stream>>>(input_pw, weight_t, scales_t, hidden, N, K,
                                             group_size);
        } else {
            dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
            w8a16_matmul_smallm_pairinput_permuted_residual_kernel<8><<<grid, block, 0, stream>>>(
                input_pw, weight_t, scales_t, hidden, N, K, group_size);
        }
        return true;
    default:
        return false;
    }
}

} // namespace kernels
} // namespace tiny_llm
