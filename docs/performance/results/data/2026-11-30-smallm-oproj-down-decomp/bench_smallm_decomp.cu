// bench_smallm_decomp.cu — oproj/down small-M W8A16 GEMM 延迟构成分解微基准
//
// 目的：分解 w8a16_matmul_smallm_transposed_kernel 在 Qwen2.5-0.5B oproj
// (K=896,N=896) / down (K=4864,N=896) 形状、M∈{2,4,8} 下的延迟构成。
// 方法：24 层独立权重 chain（oproj+down 合并 chain 权重总量 123MB > 72MB L2，
// 跨 replay 近似冷流，贴近生产 per-step 权重流行为），CUDA graph capture +
// replay，events 计时；变体间逐轮交替测量控制时钟漂移（非交替测量曾出假象，
// 见 2026-11-29 CUPTI 归因报告测量教训）。
//
// 变体（分解探针）：
//   v0 base     — 生产 kernel 逐字拷贝（warp_reduce_sum 用 __shfl_down_sync 原版）
//   v1 shiftdiv — scale 索引 k/gs 换成 k>>7（gs=128 下数值逐位等价；隔离整数除法成本）
//   v2 noinput  — input 读取替换为常量（探针，数值不正确；隔离 input 读取成本）
//   v3 memonly  — 去掉 input 读取与 M 路 FMA，单累加器（探针；权重流+循环+除法地板）
//   v4 unroll4  — 每 lane 相同 k 子集、相同累加顺序，仅 4× 手工展开批量加载
//                 （数值逐位等价；MLP/延迟隐藏余量探针与 bitwise 候选）
//   v5 vec4w    — 4B 向量化权重+input 加载、scale 每外层迭代一次（gs=128 对齐）；
//                 k→lane 映射改变，数值非逐位（报告 max_abs_diff）；向量化天花板上界
//
// 参考：cudaMemcpy D2D 带宽地板（同等工作集）。
//
// 编译：nvcc -O3 -arch=sm_89 -o bench_smallm_decomp bench_smallm_decomp.cu
// 运行：./bench_smallm_decomp  （输出 CSV 到 stdout）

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

// ---------------------------------------------------------------------------
// v0：生产 w8a16_matmul_smallm_transposed_kernel 逐字拷贝
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// v1：除法换移位（gs=128 时 k/128 == k>>7，数值逐位等价）
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// v2：input 读取替换为常量（探针，数值不正确）
// ---------------------------------------------------------------------------
template <int MVAL>
__global__ void k_v2(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    (void)input;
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
            acc[m] += 0.25f * w;
        }
    }

#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// ---------------------------------------------------------------------------
// v3：仅权重流+scale+除法+循环，单累加器（探针，数值不正确）
// ---------------------------------------------------------------------------
__global__ void k_v3(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
                     const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
                     int group_size) {
    (void)input;
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float      acc = 0.0f;

    for (int k = lane; k < K; k += 32) {
        const float w = static_cast<float>(weight_t[(size_t)col * K + k]) *
                        __half2float(scales_t[(size_t)col * scale_rows + (k / group_size)]);
        acc += w;
    }

    const float sum = warp_reduce_sum(acc);
    if (lane == 0) output[col] = __float2half(sum);
}

// ---------------------------------------------------------------------------
// v4：4× 手工展开，批量加载后再 FMA。每 lane 的 k 子集与累加顺序与 v0 完全一致
// （k = lane + 32*(4b+j)，j 升序、块升序），scale 除法保持逐 k 计算——逐位等价。
// 要求本 lane 迭代数可被 4 整除走展开主循环，余数标量尾（生产形状 28/152
// 均整除，尾循环不触发）。
// ---------------------------------------------------------------------------
template <int MVAL>
__global__ void k_v4(const half *__restrict__ input, const int8_t *__restrict__ weight_t,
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

    const int iters = (K - lane + 31) / 32; // 本 lane 的迭代数
    const int blocks4 = iters / 4;
    const int8_t *wrow = weight_t + (size_t)col * K;
    const half   *srow = scales_t + (size_t)col * scale_rows;

    for (int b = 0; b < blocks4; ++b) {
        const int k0 = lane + 32 * (4 * b);
        // 批量加载 4 个子迭代的权重与输入（彼此独立，增加在途 load 数）
        int8_t wq[4];
        half   iq[MVAL][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wq[j] = wrow[k0 + 32 * j];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int m = 0; m < MVAL; ++m) iq[m][j] = input[(size_t)m * K + k0 + 32 * j];
        }
        // FMA 顺序与 v0 逐位一致：j 升序（k 升序）、m 在内
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(wq[j]) * __half2float(srow[k / group_size]);
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                acc[m] += __half2float(iq[m][j]) * w;
            }
        }
    }
    // 标量尾（生产形状不触发；保留正确性）
    for (int i = blocks4 * 4; i < iters; ++i) {
        const int   k = lane + 32 * i;
        const float w = static_cast<float>(wrow[k]) * __half2float(srow[k / group_size]);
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
// v5：4B 向量化（每 lane 每外层迭代 4 个连续 k；warp 覆盖 128 连续 k）。
// 权重 uint32 向量化、input 2×half2 向量化、scale 每外层一次（gs=128 且
// warp 128-k 对齐时全 lane 同组）。k→lane 映射不同于 v0，数值非逐位
// （报告 max_abs_diff）。要求 K % 128 == 0（896、4864 均满足）。
// ---------------------------------------------------------------------------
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
// harness 主体
// ---------------------------------------------------------------------------
namespace {

constexpr int kLayers = 24;
constexpr int kGS = 128;

struct ShapeBuf {
    int                   N = 0;
    int                   K = 0;
    const char           *name = nullptr;
    std::vector<int8_t *> w; // [layer] transposed [N,K]
    std::vector<half *>   s; // [layer] transposed [N,scale_rows]
    half                 *input = nullptr;  // [Mmax,K]
    half                 *output = nullptr; // [Mmax,N]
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
        int8_t *wp = nullptr;
        half   *sp = nullptr;
        ck(cudaMalloc(&wp, wn), "malloc w");
        ck(cudaMalloc(&sp, sn * 2), "malloc s");
        std::vector<int8_t> hw(wn);
        for (auto &v : hw) v = (int8_t)wd(rng);
        ck(cudaMemcpy(wp, hw.data(), wn, cudaMemcpyHostToDevice), "copy w");
        std::vector<half> hs(sn);
        for (auto &v : hs) v = __float2half(sd(rng));
        ck(cudaMemcpy(sp, hs.data(), sn * 2, cudaMemcpyHostToDevice), "copy s");
        buf.w.push_back(wp);
        buf.s.push_back(sp);
    }
    ck(cudaMalloc(&buf.input, (size_t)mmax * K * 2), "malloc input");
    ck(cudaMalloc(&buf.output, (size_t)mmax * N * 2), "malloc output");
    std::uniform_real_distribution<float> id(-0.2f, 0.2f);
    std::vector<half> hi((size_t)mmax * K);
    for (auto &v : hi) v = __float2half(id(rng));
    ck(cudaMemcpy(buf.input, hi.data(), hi.size() * 2, cudaMemcpyHostToDevice), "copy input");
}

using LaunchFn = void (*)(const half *, const int8_t *, const half *, half *, int, int, int,
                          cudaStream_t);

template <int MVAL>
LaunchFn pick(int variant) {
    switch (variant) {
    case 0: return [](const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs, cudaStream_t st) { k_v0<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs); };
    case 1: return [](const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs, cudaStream_t st) { k_v1<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs); };
    case 2: return [](const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs, cudaStream_t st) { k_v2<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs); };
    case 3: return [](const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs, cudaStream_t st) { (void)sizeof(MVAL); k_v3<<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs); };
    case 4: return [](const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs, cudaStream_t st) { k_v4<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs); };
    case 5: return [](const half *i, const int8_t *w, const half *s, half *o, int N, int K, int gs, cudaStream_t st) { k_v5<MVAL><<<(N + 3) / 4, 128, 0, st>>>(i, w, s, o, N, K, gs); };
    }
    return nullptr;
}

const char *vname(int variant) {
    switch (variant) {
    case 0: return "v0_base";
    case 1: return "v1_shiftdiv";
    case 2: return "v2_noinput";
    case 3: return "v3_memonly";
    case 4: return "v4_unroll4";
    case 5: return "v5_vec4w";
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

// 测量任务：一个 (shape组合, variant, M) 对应一条 graph chain
struct Job {
    std::string    desc;
    int            kernels_per_replay = 0;
    cudaGraphExec_t ge = nullptr;
};

template <int MVAL>
Job makeShapeJob(const ShapeBuf &buf, int variant, cudaStream_t st) {
    LaunchFn fn = pick<MVAL>(variant);
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
    for (int l = 0; l < kLayers; ++l) {
        fn(buf.input, buf.w[l], buf.s[l], buf.output, buf.N, buf.K, kGS, st);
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
    LaunchFn fn = pick<MVAL>(variant);
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
    for (int l = 0; l < kLayers; ++l) {
        fn(oproj.input, oproj.w[l], oproj.s[l], oproj.output, oproj.N, oproj.K, kGS, st);
        fn(down.input, down.w[l], down.s[l], down.output, down.N, down.K, kGS, st);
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

// 逐轮交替测量一组 job（控制时钟漂移），输出逐轮与 median 行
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

// 单层正确性比对：variant vs v0，逐位计数 + max abs diff
template <int MVAL>
void verifyVariant(const ShapeBuf &buf, int variant, cudaStream_t st) {
    half *ref = nullptr, *tst = nullptr;
    ck(cudaMalloc(&ref, (size_t)MVAL * buf.N * 2), "malloc ref");
    ck(cudaMalloc(&tst, (size_t)MVAL * buf.N * 2), "malloc tst");
    pick<MVAL>(0)(buf.input, buf.w[0], buf.s[0], ref, buf.N, buf.K, kGS, st);
    pick<MVAL>(variant)(buf.input, buf.w[0], buf.s[0], tst, buf.N, buf.K, kGS, st);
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

void memcpyFloor(cudaStream_t st) {
    // D2D copy 带宽参考：与 down chain 权重等量（24×4864×896 B）
    const size_t bytes = (size_t)kLayers * 4864 * 896;
    void *a = nullptr, *b = nullptr;
    ck(cudaMalloc(&a, bytes), "malloc a");
    ck(cudaMalloc(&b, bytes), "malloc b");
    ck(cudaMemset(a, 1, bytes), "memset a");
    for (int i = 0; i < 3; ++i)
        ck(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice, st), "warm");
    ck(cudaStreamSynchronize(st), "sync");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    const int reps = 20;
    for (int i = 0; i < reps; ++i)
        ck(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice, st), "copy");
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= reps;
    std::printf("memcpy_d2d,bytes,%zu,ms,%.4f,read_effective_gbps,%.1f\n", bytes, ms,
                bytes / (ms / 1000.0) / 1e9);
    cudaFree(a);
    cudaFree(b);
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

    memcpyFloor(st);

    // 正确性：v1/v4 必须逐位（bad_bits=0）；v2/v3/v5 为探针仅记录 diff
    for (int v : {1, 2, 3, 4, 5}) {
        verifyVariant<8>(down, v, st);
        verifyVariant<8>(oproj, v, st);
    }

    const std::vector<int> allv = {0, 1, 2, 3, 4, 5};
    const std::vector<int> keyv = {0, 1, 4, 5};

    // 先构建全部 graph，再逐轮交替测量（组内变体交替控时钟漂移）
    {
        std::vector<Job> jobs;
        for (int v : allv) jobs.push_back(makeShapeJob<2>(down, v, st));
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    {
        std::vector<Job> jobs;
        for (int v : allv) jobs.push_back(makeShapeJob<4>(down, v, st));
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    {
        std::vector<Job> jobs;
        for (int v : allv) jobs.push_back(makeShapeJob<8>(down, v, st));
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    {
        // oproj-only chain：24 层 18.4MB < L2，跨 replay 偏热，仅参考口径
        std::vector<Job> jobs;
        for (int v : allv) jobs.push_back(makeShapeJob<8>(oproj, v, st));
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    {
        std::vector<Job> jobs;
        for (int v : keyv) jobs.push_back(makeComboJob<2>(oproj, down, v, st));
        runJobs(jobs, st, 30);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    {
        std::vector<Job> jobs;
        for (int v : keyv) jobs.push_back(makeComboJob<4>(oproj, down, v, st));
        runJobs(jobs, st, 30);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    {
        std::vector<Job> jobs;
        for (int v : keyv) jobs.push_back(makeComboJob<8>(oproj, down, v, st));
        runJobs(jobs, st, 30);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }

    return 0;
}
