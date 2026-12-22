// bench_m1_splitk.cu — M=1 decode GEMV split-K 可行性探针（sm_120）
//
// 背景：tiny-llm 单流 decode（M=1）层内 GEMV warp-per-column 并行度受限于 N，
//   N=896 仅 896 warps（70 SM 占用率 ~20%），权重流带宽利用率远低于峰值。
//   既有审计（2026-11-29, RTX 4090, M=2-8）否决了 splitw（形状间收益不一致+
//   改变归约顺序），但明确留了门：能证明链上收益则可考虑形状门控+契约变化。
//   本探针针对**单流 M=1**（审计未覆盖的口径）测：v6 生产 permuted baseline
//   vs splitk2/splitk4（K 分段跨 warp，shared memory 合并 partial，再原树归约）。
//
// 口径：24 层不同权重 CUDA Graph chain replay（生产冷流代理），变体逐轮交替。
// 正确性口径：split-K 改变 fp32 累加顺序，非 bitwise——报告 max_abs_diff 量级。
//
// 编译：nvcc -O3 -arch=sm_120 -o bench_m1_splitk bench_m1_splitk.cu

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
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

// v6：生产 m1_permuted 等价（列内置换布局 + uint32 向量加载）-----------------
// 布局契约：窗口 128g 内，物理位置 128g+4L+j 对应逻辑 k = L+32*(4g+j)。
__global__ void k_v6_m1(const half *__restrict__ input, const int8_t *__restrict__ weight_p,
                        const half *__restrict__ scales_t, half *__restrict__ output, int N, int K,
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
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            sum += __half2float(input[k]) * w;
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) output[col] = __float2half(sum);
}

// splitk：每列 S 个 warp，warp w 处理 k 段 [w*K/S, (w+1)*K/S) 的 lane 子序列。
// 每 warp 内保持与 v6 相同的 lane-k 映射与累加顺序（bitwise 不等价：跨段合并
// 顺序不同）。partial 经 shared memory 合并后由 warp0 做原树归约。
// 布局复用同一置换布局：段内 128 窗口结构相同。
template <int SPLITS>
__global__ void k_splitk_m1(const half *__restrict__ input, const int8_t *__restrict__ weight_p,
                            const half *__restrict__ scales_t, half *__restrict__ output, int N,
                            int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    // block 组织：每列 SPLITS 个连续 warp；block 内列数 = warps_per_block / SPLITS
    const int cols_per_block = warps_per_block / SPLITS;
    const int warp_in_block = threadIdx.x / 32;
    const int col_in_block = warp_in_block / SPLITS;
    const int split = warp_in_block % SPLITS;
    const int col = blockIdx.x * cols_per_block + col_in_block;
    if (col >= N) return;

    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;

    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half     *srow = scales_t + (size_t)col * scale_rows;

    float sum = 0.0f;
    // 交错窗口分配：warp s 处理窗口 g ≡ s (mod SPLITS)——窗口完整归属单个 warp，
    // 无边界掩码、无权重重复读取；任意 K%128==0 与任意 SPLITS<=ngroups 合法。
    const int ngroups_total = K / 128;
    for (int gw = split; gw < ngroups_total; gw += SPLITS) {
        const uint32_t wq = wrow[(size_t)gw * 32 + lane];
        const float    s = __half2float(srow[(128 * gw) / group_size]);
        const int      k0 = lane + 128 * gw;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int   k = k0 + 32 * j;
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            sum += __half2float(input[k]) * w;
        }
    }

    // 段内树归约到 lane0，再跨 split 合并
    sum = warp_reduce_sum(sum);

    __shared__ float partial[32 /*max warps*/ / 1];  // 按 warps 上界静态分配
    const int warp_global_in_block = threadIdx.x / 32;
    if (lane == 0) partial[warp_global_in_block] = sum;
    __syncthreads();

    if (split == 0 && lane == 0) {
        float total = 0.0f;
#pragma unroll
        for (int sp = 0; sp < SPLITS; ++sp) {
            total += partial[col_in_block * SPLITS + sp];
        }
        output[col] = __float2half(total);
    }
}

// ---- host 侧 ---------------------------------------------------------------

constexpr int kLayers = 24;
constexpr int kGS = 128;

// 列内置换（与 tiny-llm transpose_int8_permuted 同一双射，K%128==0 前提）
static void permuteColumnwise(const std::vector<int8_t> &src, std::vector<int8_t> &dst, int N,
                              int K) {
    dst.resize(src.size());
    for (int col = 0; col < N; ++col) {
        for (int k = 0; k < K; ++k) {
            // 逻辑 k = lane + 32*t；物理位置 = 128*(t/4) + 4*lane + (t%4)
            const int lane = k % 32;
            const int t = k / 32;
            const int phys = 128 * (t / 4) + 4 * lane + (t % 4);
            dst[(size_t)col * K + phys] = src[(size_t)col * K + k];
        }
    }
}

struct ShapeBuf {
    const char *name;
    int N = 0, K = 0;
    half *input = nullptr;
    int8_t *wp[kLayers] = {};  // permuted weights per layer
    half *s[kLayers] = {};
    half *output = nullptr;
    std::vector<std::vector<int8_t>> hw;
    std::vector<std::vector<half>> hs;
};

static void allocShape(ShapeBuf &b, int N, int K, const char *name, std::mt19937 &rng) {
    b.name = name;
    b.N = N;
    b.K = K;
    ck(cudaMalloc(&b.input, (size_t)K * 2), "malloc input");
    ck(cudaMalloc(&b.output, (size_t)N * 2), "malloc output");
    std::vector<half> hi(K);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto &v : hi) v = __float2half(dist(rng) * 0.1f);
    ck(cudaMemcpy(b.input, hi.data(), K * 2, cudaMemcpyHostToDevice), "copy input");

    const int scale_rows = (K + kGS - 1) / kGS;
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int8_t> w((size_t)N * K);
        for (auto &v : w) v = (int8_t)(dist(rng) * 30.0f);
        std::vector<int8_t> wp;
        permuteColumnwise(w, wp, N, K);
        ck(cudaMalloc(&b.wp[l], (size_t)N * K), "malloc wp");
        ck(cudaMemcpy(b.wp[l], wp.data(), (size_t)N * K, cudaMemcpyHostToDevice), "copy wp");
        std::vector<half> sc((size_t)N * scale_rows);
        for (auto &v : sc) v = __float2half(0.01f);
        ck(cudaMalloc(&b.s[l], sc.size() * 2), "malloc scales");
        ck(cudaMemcpy(b.s[l], sc.data(), sc.size() * 2, cudaMemcpyHostToDevice), "copy scales");
    }
}

float measure(cudaGraphExec_t ge, cudaStream_t st, int reps) {
    for (int i = 0; i < 3; ++i) ck(cudaGraphLaunch(ge, st), "warm");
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

// variant: 0=v6prod, 2=splitk2, 4=splitk4
template <int VAR>
void launchVar(const half *i, const int8_t *wp, const half *s, half *o, int N, int K, int gs,
               cudaStream_t st) {
    if (VAR == 0) {
        constexpr int WPB = 4;
        dim3 grid((N + WPB - 1) / WPB);
        k_v6_m1<<<grid, WPB * 32, 0, st>>>(i, wp, s, o, N, K, gs);
    } else if (VAR == 2) {
        constexpr int SPLITS = 2;
        constexpr int WPB = 8;  // 4 cols/block
        const int cols_per_block = WPB / SPLITS;
        dim3 grid((N + cols_per_block - 1) / cols_per_block);
        k_splitk_m1<SPLITS><<<grid, WPB * 32, 0, st>>>(i, wp, s, o, N, K, gs);
    } else {
        constexpr int SPLITS = 4;
        constexpr int WPB = 8;  // 2 cols/block
        const int cols_per_block = WPB / SPLITS;
        dim3 grid((N + cols_per_block - 1) / cols_per_block);
        k_splitk_m1<SPLITS><<<grid, WPB * 32, 0, st>>>(i, wp, s, o, N, K, gs);
    }
}

struct Job {
    std::string desc;
    cudaGraphExec_t ge = nullptr;
};

template <int VAR>
Job makeJob(const ShapeBuf &buf, const char *vname, cudaStream_t st) {
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
    for (int l = 0; l < kLayers; ++l) {
        launchVar<VAR>(buf.input, buf.wp[l], buf.s[l], buf.output, buf.N, buf.K, kGS, st);
    }
    cudaGraph_t g;
    ck(cudaStreamEndCapture(st, &g), "end cap");
    Job job;
    ck(cudaGraphInstantiate(&job.ge, g, 0), "instantiate");
    cudaGraphDestroy(g);
    char tmp[160];
    std::snprintf(tmp, sizeof(tmp), "chain,%s,%s,M=1", vname, buf.name);
    job.desc = tmp;
    return job;
}

static void runJobs(std::vector<Job> &jobs, cudaStream_t st, int reps) {
    std::vector<std::vector<float>> samples(jobs.size());
    for (int r = 0; r < 6; ++r) {
        for (size_t j = 0; j < jobs.size(); ++j) {
            samples[j].push_back(measure(jobs[j].ge, st, reps));
        }
    }
    // 打印逐轮 + median；逐轮交替顺序使时钟漂移对各变体近似公平
    for (size_t j = 0; j < jobs.size(); ++j) {
        std::sort(samples[j].begin(), samples[j].end());
        std::printf("median,%s,chain_ms,%.4f,per_kernel_us,%.3f,min_ms,%.4f\n",
                    jobs[j].desc.c_str(), samples[j][samples[j].size() / 2],
                    samples[j][samples[j].size() / 2] * 1000.0f / kLayers, samples[j][0]);
    }
}

template <int VAR>
void verifyVar(const ShapeBuf &buf, const char *vname, cudaStream_t st) {
    half *ref = nullptr, *tst = nullptr;
    ck(cudaMalloc(&ref, (size_t)buf.N * 2), "malloc ref");
    ck(cudaMalloc(&tst, (size_t)buf.N * 2), "malloc tst");
    launchVar<0>(buf.input, buf.wp[0], buf.s[0], ref, buf.N, buf.K, kGS, st);
    launchVar<VAR>(buf.input, buf.wp[0], buf.s[0], tst, buf.N, buf.K, kGS, st);
    ck(cudaDeviceSynchronize(), "verify sync");
    std::vector<half> hr(buf.N), ht(buf.N);
    ck(cudaMemcpy(hr.data(), ref, hr.size() * 2, cudaMemcpyDeviceToHost), "copy ref");
    ck(cudaMemcpy(ht.data(), tst, ht.size() * 2, cudaMemcpyDeviceToHost), "copy tst");
    size_t bad = 0;
    float maxdiff = 0.0f;
    for (size_t i = 0; i < hr.size(); ++i) {
        if (__half_as_ushort(hr[i]) != __half_as_ushort(ht[i])) ++bad;
        maxdiff = std::max(maxdiff, std::fabs(__half2float(hr[i]) - __half2float(ht[i])));
    }
    std::printf("verify,%s,%s,bad_bits,%zu,of,%zu,max_abs_diff,%.6f\n", vname, buf.name, bad,
                hr.size(), maxdiff);
    cudaFree(ref);
    cudaFree(tst);
}

int main() {
    ck(cudaSetDevice(0), "set device");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261222);

    // 生产形状：qkv 融合（N=1152,K=896）、oproj（N=896,K=896）、
    // gate/up 融合（N=9728,K=896）、down（N=896,K=4864）
    ShapeBuf qkv, oproj, gateup, down;
    allocShape(qkv, 1152, 896, "qkv_fused", rng);
    allocShape(oproj, 896, 896, "oproj", rng);
    allocShape(gateup, 9728, 896, "gateup_fused", rng);
    allocShape(down, 896, 4864, "down", rng);

    // 正确性/数值差
    verifyVar<2>(down, "splitk2", st);
    verifyVar<4>(down, "splitk4", st);
    verifyVar<2>(qkv, "splitk2", st);
    verifyVar<4>(gateup, "splitk4", st);

    for (ShapeBuf *buf : {&qkv, &oproj, &down, &gateup}) {
        std::vector<Job> jobs;
        jobs.push_back(makeJob<0>(*buf, "v6_prod", st));
        jobs.push_back(makeJob<2>(*buf, "splitk2", st));
        jobs.push_back(makeJob<4>(*buf, "splitk4", st));
        runJobs(jobs, st, 50);
        for (auto &j : jobs) cudaGraphExecDestroy(j.ge);
    }
    return 0;
}
