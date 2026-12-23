// bench_smallm_decomp2.cu — round 2：bitwise 优化候选验证微基准
//
// round 1（bench_smallm_decomp.cu）结论：
//   - input 读取成本主导 M 缩放（M=8 占 63%）；整数除法约 28%（bitwise 可消除）；
//   - 手工 4x 展开（v4）中性/负收益——nvcc 已软流水，per-warp MLP 批量无新增收益；
//   - 向量化（v5，非 bitwise）−40~56%——字节/指令与独立流是主杠杆。
//
// round 2 候选（全部设计为 bitwise，verify 必须 bad_bits=0）：
//   v6 permvec4     — 权重列内置换布局 + uint32 向量加载 + 顺序 scale 索引。
//                     lane L 的 k 子集与累加顺序与 v0 完全一致（k=L+32t 升序），
//                     仅权重内存位置列内重排（加载时离线置换，input/scale 布局不变）。
//                     gs=128 时每个向量组（4 个连续 seq step = 128 个连续 k）同 scale
//                     组且组号 = 组索引 g，无需除法。
//   v7 cols2        — 标量列阻塞：每 warp 2 列，input 读取摊薄 2x（warp 数减半），
//                     除法保留（隔离列阻塞效应）。
//   v8 permvec4c2   — v6 + 列阻塞 C=2 组合。
// 参考行：v0 base、v1 shiftdiv、v5 vec4w（非 bitwise 天花板）。
//
// 编译：nvcc -O3 -arch=sm_89 -o bench_smallm_decomp2 bench_smallm_decomp2.cu

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static void ck(cudaError_t e, const char *s) {
    if (e) {
        std::fprintf(stderr, "%s: %s\n", s, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// v0：生产 kernel 逐字拷贝 -----------------------------------------------------
template <int MVAL>
__global__ void k_v0(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;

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

// v1：除法换移位（参考行） -----------------------------------------------------
template <int MVAL>
__global__ void k_v1(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        const float w = static_cast<float>(weight_t[(size_t)col * K + k]) *
                        __half2float(scales_t[(size_t)col * scale_rows + (k >> 7)]);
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

// v5：非 bitwise 向量化参考行（布局不变，k→lane 映射改变） ----------------------
template <int MVAL>
__global__ void k_v5(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_t + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;

    for (int base = 0; base < K; base += 128) {
        const int      k = base + lane * 4;
        const uint32_t wq = wrow[(size_t)k / 4];
        const float    s = __half2float(srow[k / group_size]);
        float          wf[4];
        wf[0] = static_cast<float>(static_cast<int8_t>(wq & 0xff)) * s;
        wf[1] = static_cast<float>(static_cast<int8_t>((wq >> 8) & 0xff)) * s;
        wf[2] = static_cast<float>(static_cast<int8_t>((wq >> 16) & 0xff)) * s;
        wf[3] = static_cast<float>(static_cast<int8_t>((wq >> 24) & 0xff)) * s;
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half2 *ip = reinterpret_cast<const half2 *>(input + (size_t)m * K + k);
            const half2  i01 = ip[0];
            const half2  i23 = ip[1];
            acc[m] += __half2float(i01.x) * wf[0];
            acc[m] += __half2float(i01.y) * wf[1];
            acc[m] += __half2float(i23.x) * wf[2];
            acc[m] += __half2float(i23.y) * wf[3];
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// ---------------------------------------------------------------------------
// 列内置换布局（host 端离线置换，与生产 transpose_int8 同阶段可做）：
// 原始转置布局 [N,K] 内每列独立置换：k → 位置 p = 128*(seq/4) + 4*(k%32) + (seq%4)，
// 其中 seq = k/32。要求 K % 128 == 0（与 gs=128 对齐）。lane L 第 g 个 uint32 向量
// 加载（字节 [128g+4L, 128g+4L+3]）依次得到 seq = 4g+0..3 即 k = L+32(4g+j)，
// j 升序——与 v0 每 lane 的 k 子集和累加顺序完全一致（bitwise）。
// scale：k/128 = g（因 L+32j <= 127），组号即向量组索引，顺序递增无需除法；
// scales_t 布局不变（[N, scale_rows]，列内按 g 连续）。
// ---------------------------------------------------------------------------
static void permuteColumnwise(const std::vector<int8_t> &src, std::vector<int8_t> &dst, int N,
                              int K) {
    dst.assign(src.size(), 0);
    for (int col = 0; col < N; ++col) {
        for (int k = 0; k < K; ++k) {
            const int lane = k % 32;
            const int seq = k / 32;
            const int p = 128 * (seq / 4) + 4 * lane + (seq % 4);
            dst[(size_t)col * K + p] = src[(size_t)col * K + k];
        }
    }
}

// v6：置换布局 + uint32 权重向量 + 顺序 scale（bitwise 候选核心） --------------
template <int MVAL>
__global__ void k_v6(const half *__restrict__ input, const int8_t *__restrict__ weight_p,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128; // 每 lane 的向量组数（K%128==0）

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[g]);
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

// v7：标量列阻塞 C=2（warp 数减半；除法保留，隔离列阻塞效应） -------------------
template <int MVAL>
__global__ void k_v7(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int colpair = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    const int col0 = colpair * 2;
    if (col0 >= N) return;
    const int col1 = col0 + 1;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc0[MVAL], acc1[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int8_t *w0 = weight_t + (size_t)col0 * K;
    const int8_t *w1 = weight_t + (size_t)col1 * K;
    const half   *s0 = scales_t + (size_t)col0 * scale_rows;
    const half   *s1 = scales_t + (size_t)col1 * scale_rows;

    for (int k = lane; k < K; k += 32) {
        const int   sr = k / group_size;
        const float wa = static_cast<float>(w0[k]) * __half2float(s0[sr]);
        const float wb = static_cast<float>(w1[k]) * __half2float(s1[sr]);
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const float a = __half2float(input[(size_t)m * K + k]);
            acc0[m] += a * wa;
            acc1[m] += a * wb;
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc0[m]);
        if (lane == 0) output[(size_t)m * N + col0] = __float2half(sum);
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc1[m]);
        if (lane == 0) output[(size_t)m * N + col1] = __float2half(sum);
    }
}

// v8：置换布局 + 列阻塞 C=2（bitwise 组合候选） --------------------------------
template <int MVAL>
__global__ void k_v8(const half *__restrict__ input, const int8_t *__restrict__ weight_p,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int colpair = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    const int col0 = colpair * 2;
    if (col0 >= N) return;
    const int col1 = col0 + 1;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc0[MVAL], acc1[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const uint32_t *w0 = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col0 * K);
    const uint32_t *w1 = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col1 * K);
    const half     *s0 = scales_t + (size_t)col0 * scale_rows;
    const half     *s1 = scales_t + (size_t)col1 * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wa = w0[(size_t)g * 32 + lane];
        const uint32_t wb = w1[(size_t)g * 32 + lane];
        const float    sa = __half2float(s0[g]);
        const float    sb = __half2float(s1[g]);
        const int      k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float fa = static_cast<float>(static_cast<int8_t>((wa >> (8 * j)) & 0xff)) * sa;
            const float fb = static_cast<float>(static_cast<int8_t>((wb >> (8 * j)) & 0xff)) * sb;
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                const float a = __half2float(input[(size_t)m * K + k]);
                acc0[m] += a * fa;
                acc1[m] += a * fb;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc0[m]);
        if (lane == 0) output[(size_t)m * N + col0] = __float2half(sum);
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc1[m]);
        if (lane == 0) output[(size_t)m * N + col1] = __float2half(sum);
    }
}

// v9：input 也按同一列内置换布局存储的 bitwise 候选 ------------------------------
// input_p[m*K + pos(k)] = input[m*K+k]，pos 与权重列内置换相同。lane 在组 g
// 连续读 4 个 half，仍按逻辑 k=lane+32*(4g+j) 的 j 升序累加，因此每 lane 的
// k 子集/累加顺序与 v0/v6 一致；差异只是 activation 由 4 次标量 load 变成一次
// uint2 向量 load。
template <int MVAL>
__global__ void k_v9(const half *__restrict__ input_p, const int8_t *__restrict__ weight_p,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;
    const int       ngroups = K / 128;

    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float    s = __half2float(srow[g]);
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

// 独立 activation pack kernel：standard half rows -> lane-permuted rows。
// 仅用于估计“pack + input-permuted GEMV”的生产净收益上界；每个线程处理一个
// lane 的 4-half packet，输出按 uint2 连续写。
__global__ void pack_input_perm_kernel(const half *__restrict__ input, half *__restrict__ output,
                                       int M, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int packets_per_row = K / 4;
    if (idx >= M * packets_per_row) return;
    const int lane = idx & 31;
    const int rem = idx >> 5;
    const int ngroups = K / 128;
    const int g = rem % ngroups;
    const int m = rem / ngroups;

    const half *in = input + (size_t)m * K + 128 * g + lane;
    half2 lo = __halves2half2(in[0], in[32]);
    half2 hi = __halves2half2(in[64], in[96]);
    uint2 packed;
    *reinterpret_cast<half2 *>(&packed.x) = lo;
    *reinterpret_cast<half2 *>(&packed.y) = hi;
    *reinterpret_cast<uint2 *>(output + (size_t)m * K + 128 * g + 4 * lane) = packed;
}

static void launchPackInputPerm(const half *input, half *output, int M, int K, cudaStream_t st) {
    const int total = M * (K / 4);
    const int block = 256;
    pack_input_perm_kernel<<<(total + block - 1) / block, block, 0, st>>>(input, output, M, K);
}

// host 端 activation 置换，定义与 permuteColumnwise 的列内 pos 相同。
static void permuteInputRows(const std::vector<half> &src, std::vector<half> &dst, int M, int K) {
    dst.assign(src.size(), __float2half(0.0f));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int lane = k % 32;
            const int seq = k / 32;
            const int p = 128 * (seq / 4) + 4 * lane + (seq % 4);
            dst[(size_t)m * K + p] = src[(size_t)m * K + k];
        }
    }
}

// ---------------------------------------------------------------------------
namespace {

constexpr int kLayers = 24;
constexpr int kGS = 128;

struct ShapeBuf {
    int                   N = 0;
    int                   K = 0;
    const char           *name = nullptr;
    std::vector<int8_t *> w;  // 标准转置布局 [N,K]
    std::vector<int8_t *> wp; // 置换布局 [N,K]（v6/v8 用）
    std::vector<half *>   s;
    half                 *input = nullptr;
    half                 *input_p = nullptr;
    half                 *output = nullptr;
};

void allocShape(ShapeBuf &buf, int N, int K, const char *name, int mmax, std::mt19937 &rng) {
    buf.N = N;
    buf.K = K;
    buf.name = name;
    const int    sr = (K + kGS - 1) / kGS;
    const size_t wn = (size_t)N * K;
    const size_t sn = (size_t)N * sr;
    std::uniform_int_distribution<int>    wd(-3, 3);
    std::uniform_real_distribution<float> sd(0.005f, 0.03f);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int8_t> hw(wn);
        for (auto &v : hw) v = (int8_t)wd(rng);
        std::vector<int8_t> hp;
        permuteColumnwise(hw, hp, N, K);
        int8_t *wp1 = nullptr, *wp2 = nullptr;
        half   *sp = nullptr;
        ck(cudaMalloc(&wp1, wn), "malloc w");
        ck(cudaMalloc(&wp2, wn), "malloc wp");
        ck(cudaMalloc(&sp, sn * 2), "malloc s");
        ck(cudaMemcpy(wp1, hw.data(), wn, cudaMemcpyHostToDevice), "copy w");
        ck(cudaMemcpy(wp2, hp.data(), wn, cudaMemcpyHostToDevice), "copy wp");
        std::vector<half> hs(sn);
        for (auto &v : hs) v = __float2half(sd(rng));
        ck(cudaMemcpy(sp, hs.data(), sn * 2, cudaMemcpyHostToDevice), "copy s");
        buf.w.push_back(wp1);
        buf.wp.push_back(wp2);
        buf.s.push_back(sp);
    }
    ck(cudaMalloc(&buf.input, (size_t)mmax * K * 2), "malloc input");
    ck(cudaMalloc(&buf.input_p, (size_t)mmax * K * 2), "malloc input_p");
    ck(cudaMalloc(&buf.output, (size_t)mmax * N * 2), "malloc output");
    std::uniform_real_distribution<float> id(-0.2f, 0.2f);
    std::vector<half> hi((size_t)mmax * K);
    for (auto &v : hi) v = __float2half(id(rng));
    ck(cudaMemcpy(buf.input, hi.data(), hi.size() * 2, cudaMemcpyHostToDevice), "copy input");
    std::vector<half> hip;
    permuteInputRows(hi, hip, mmax, K);
    ck(cudaMemcpy(buf.input_p, hip.data(), hip.size() * 2, cudaMemcpyHostToDevice), "copy input_p");
}

// grid 计算：v7/v8 列阻塞 warp 数减半
using LaunchFn = void (*)(const half *, const int8_t *, const half *, half *, int, int, int,
                          cudaStream_t);

template <int MVAL, int VARIANT>
struct Launcher;

template <int MVAL>
struct Launcher<MVAL, 0> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v0<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return false; }
};
template <int MVAL>
struct Launcher<MVAL, 1> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v1<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return false; }
};
template <int MVAL>
struct Launcher<MVAL, 5> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v5<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return false; }
};
template <int MVAL>
struct Launcher<MVAL, 6> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v6<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return true; }
};
template <int MVAL>
struct Launcher<MVAL, 7> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v7<MVAL><<<(N / 2 + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return false; }
};
template <int MVAL>
struct Launcher<MVAL, 8> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v8<MVAL><<<(N / 2 + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return true; }
};

template <int MVAL>
struct Launcher<MVAL, 9> {
    static void run(const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs,
                    cudaStream_t st) {
        k_v9<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs);
    }
    static bool permuted() { return true; }
};

template <int MVAL>
void launchVariant(int variant, const half *i, const half *ip, const int8_t *w, const int8_t *wp,
                   const half *s, half *o, int N, int K, int gs, cudaStream_t st) {
    switch (variant) {
    case 0: Launcher<MVAL, 0>::run(i, w, s, o, N, K, gs, st); return;
    case 1: Launcher<MVAL, 1>::run(i, w, s, o, N, K, gs, st); return;
    case 5: Launcher<MVAL, 5>::run(i, w, s, o, N, K, gs, st); return;
    case 6: Launcher<MVAL, 6>::run(i, wp, s, o, N, K, gs, st); return;
    case 7: Launcher<MVAL, 7>::run(i, w, s, o, N, K, gs, st); return;
    case 8: Launcher<MVAL, 8>::run(i, wp, s, o, N, K, gs, st); return;
    case 9: Launcher<MVAL, 9>::run(ip, wp, s, o, N, K, gs, st); return;
    }
}

const char *vname(int variant) {
    switch (variant) {
    case 0: return "v0_base";
    case 1: return "v1_shiftdiv";
    case 5: return "v5_vec4w";
    case 6: return "v6_permvec4";
    case 7: return "v7_cols2";
    case 8: return "v8_permvec4c2";
    case 9: return "v9_permvec4_inputp";
    case 10: return "v10_pack_plus_inputp";
    }
    return "?";
}

float measure(cudaGraphExec_t ge, cudaStream_t st, int reps) {
    for (int i = 0; i < 3; ++i) ck(cudaGraphLaunch(ge, st), "warm launch");
    ck(cudaStreamSynchronize(st), "warm sync");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, st);
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(ge, st), "launch");
    cudaEventRecord(b, st);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

struct Job {
    std::string     desc;
    int             kernels_per_replay = 0;
    cudaGraphExec_t ge = nullptr;
};

template <int MVAL>
Job makeShapeJob(const ShapeBuf &buf, int variant, cudaStream_t st) {
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
    for (int l = 0; l < kLayers; ++l) {
        const int launch_variant = (variant == 10) ? 9 : variant;
        if (variant == 10) {
            launchPackInputPerm(buf.input, buf.input_p, MVAL, buf.K, st);
        }
        launchVariant<MVAL>(launch_variant, buf.input, buf.input_p, buf.w[l], buf.wp[l], buf.s[l],
                            buf.output, buf.N, buf.K, kGS, st);
    }
    cudaGraph_t g;
    ck(cudaStreamEndCapture(st, &g), "end cap");
    Job job;
    ck(cudaGraphInstantiate(&job.ge, g, 0), "instantiate");
    cudaGraphDestroy(g);
    char tmp[128];
    std::snprintf(tmp, sizeof(tmp), "chain,%s,%s,M=%d", vname(variant), buf.name, MVAL);
    job.desc = tmp;
    job.kernels_per_replay = kLayers;
    return job;
}

template <int MVAL>
Job makeComboJob(const ShapeBuf &oproj, const ShapeBuf &down, int variant, cudaStream_t st) {
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
    for (int l = 0; l < kLayers; ++l) {
        const int launch_variant = (variant == 10) ? 9 : variant;
        if (variant == 10) {
            launchPackInputPerm(oproj.input, oproj.input_p, MVAL, oproj.K, st);
            launchPackInputPerm(down.input, down.input_p, MVAL, down.K, st);
        }
        launchVariant<MVAL>(launch_variant, oproj.input, oproj.input_p, oproj.w[l], oproj.wp[l],
                            oproj.s[l], oproj.output, oproj.N, oproj.K, kGS, st);
        launchVariant<MVAL>(launch_variant, down.input, down.input_p, down.w[l], down.wp[l], down.s[l],
                            down.output, down.N, down.K, kGS, st);
    }
    cudaGraph_t g;
    ck(cudaStreamEndCapture(st, &g), "end cap");
    Job job;
    ck(cudaGraphInstantiate(&job.ge, g, 0), "instantiate");
    cudaGraphDestroy(g);
    char tmp[160];
    std::snprintf(tmp, sizeof(tmp), "combo,%s,oproj+down,M=%d", vname(variant), MVAL);
    job.desc = tmp;
    job.kernels_per_replay = kLayers * 2;
    return job;
}

void runJobs(std::vector<Job> &jobs, cudaStream_t st, int reps) {
    std::vector<std::vector<float>> samples(jobs.size());
    for (int r = 0; r < 5; ++r) {
        for (size_t j = 0; j < jobs.size(); ++j) {
            const float ms = measure(jobs[j].ge, st, reps);
            samples[j].push_back(ms);
            std::printf("%s,round,%d,chain_ms,%.4f,per_kernel_us,%.3f\n", jobs[j].desc.c_str(), r,
                        ms, ms * 1000.0f / jobs[j].kernels_per_replay);
        }
    }
    for (size_t j = 0; j < jobs.size(); ++j) {
        std::sort(samples[j].begin(), samples[j].end());
        const float med = samples[j][2];
        std::printf("median,%s,chain_ms,%.4f,per_kernel_us,%.3f\n", jobs[j].desc.c_str(), med,
                    med * 1000.0f / jobs[j].kernels_per_replay);
    }
}

template <int MVAL>
void verifyVariant(const ShapeBuf &buf, int variant, cudaStream_t st) {
    half *ref = nullptr, *tst = nullptr;
    ck(cudaMalloc(&ref, (size_t)MVAL * buf.N * 2), "malloc ref");
    ck(cudaMalloc(&tst, (size_t)MVAL * buf.N * 2), "malloc tst");
    launchVariant<MVAL>(0, buf.input, buf.input_p, buf.w[0], buf.wp[0], buf.s[0], ref, buf.N,
                        buf.K, kGS, st);
    launchVariant<MVAL>(variant, buf.input, buf.input_p, buf.w[0], buf.wp[0], buf.s[0], tst,
                        buf.N, buf.K, kGS, st);
    ck(cudaDeviceSynchronize(), "verify sync");
    std::vector<half> hr((size_t)MVAL * buf.N), ht((size_t)MVAL * buf.N);
    ck(cudaMemcpy(hr.data(), ref, hr.size() * 2, cudaMemcpyDeviceToHost), "copy ref");
    ck(cudaMemcpy(ht.data(), tst, ht.size() * 2, cudaMemcpyDeviceToHost), "copy tst");
    size_t bad = 0;
    float  maxdiff = 0.0f;
    for (size_t i = 0; i < hr.size(); ++i) {
        if (__half_as_ushort(hr[i]) != __half_as_ushort(ht[i])) ++bad;
        maxdiff = std::max(maxdiff, std::fabs(__half2float(hr[i]) - __half2float(ht[i])));
    }
    std::printf("verify,%s,%s,M=%d,bad_bits,%zu,max_abs_diff,%.6f\n", vname(variant), buf.name,
                MVAL, bad, maxdiff);
    cudaFree(ref);
    cudaFree(tst);
}

} // namespace

int main() {
    ck(cudaSetDevice(0), "set device");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261130);

    constexpr int MMAX = 8;
    ShapeBuf oproj, down;
    allocShape(oproj, 896, 896, "oproj", MMAX, rng);
    allocShape(down, 896, 4864, "down", MMAX, rng);

    // 正确性：v6/v7/v8 必须 bitwise（bad_bits=0）；v5 参考非 bitwise
    for (int v : {1, 5, 6, 7, 8, 9}) {
        verifyVariant<1>(down, v, st);
        verifyVariant<2>(down, v, st);
        verifyVariant<4>(down, v, st);
        verifyVariant<8>(down, v, st);
        verifyVariant<8>(oproj, v, st);
    }

    const std::vector<int> vars = {0, 1, 5, 6, 7, 8, 9, 10};

    for (int M : {1, 2, 4, 8}) {
        std::vector<Job> jobs;
        if (M == 1) {
            for (int v : vars) jobs.push_back(makeShapeJob<1>(down, v, st));
        } else if (M == 2) {
            for (int v : vars) jobs.push_back(makeShapeJob<2>(down, v, st));
        } else if (M == 4) {
            for (int v : vars) jobs.push_back(makeShapeJob<4>(down, v, st));
        } else {
            for (int v : vars) jobs.push_back(makeShapeJob<8>(down, v, st));
        }
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    // oproj-only 参考口径（偏热）；combo 生产配对口径
    {
        std::vector<Job> jobs;
        for (int v : vars) jobs.push_back(makeShapeJob<8>(oproj, v, st));
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    for (int M : {1, 2, 4, 8}) {
        std::vector<Job> jobs;
        if (M == 1) {
            for (int v : vars) jobs.push_back(makeComboJob<1>(oproj, down, v, st));
        } else if (M == 2) {
            for (int v : vars) jobs.push_back(makeComboJob<2>(oproj, down, v, st));
        } else if (M == 4) {
            for (int v : vars) jobs.push_back(makeComboJob<4>(oproj, down, v, st));
        } else {
            for (int v : vars) jobs.push_back(makeComboJob<8>(oproj, down, v, st));
        }
        runJobs(jobs, st, 30);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }

    return 0;
}
