// bench_m1_fusion.cu — M=1 fused-projection 收益探针（sm_120）
// A: 生产现状 unfused —— q/k/v 三个独立 kernel、gate/up 两个独立 kernel
// B: 提案 fused —— qkv 单 kernel（total_n=1152）、gateup 单 kernel（total_n=9728）
// 口径：24 层不同权重 CUDA Graph chain replay，变体逐轮交替（与仓内方法论一致）。
// fused kernel 为生产 w8a16_matmul_smallm_fused_permuted_kernel<1,COUNT> 的逐字拷贝。
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void ck(cudaError_t e, const char *s) {
    if (e) { std::fprintf(stderr, "%s: %s\n", s, cudaGetErrorString(e)); std::exit(1); }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffffu, val, offset);
    return val;
}

// 生产 m1 permuted unfused kernel（逐字拷贝自 w8a16_matmul.cu）
__global__ void k_m1_permuted(const half *__restrict__ input, const int8_t *__restrict__ weight_p,
                              const half *__restrict__ scales_t, half *__restrict__ output, int N,
                              int K, int group_size) {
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

// 生产 fused smallm permuted kernel 逐字拷贝（模板 MVAL=1 实例化）
struct Opnd {
    const int8_t *weight_t;
    const half   *scales_t;
    half         *output;
    int           N;
};
template <int COUNT>
struct Opnds {
    Opnd ops[COUNT];
};

template <int MVAL, int COUNT>
__global__ void k_fused_permuted(const half *__restrict__ input, Opnds<COUNT> operands,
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
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;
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
            for (int m = 0; m < MVAL; ++m)
                acc[m] += __half2float(input[(size_t)m * K + k]) * w;
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * out_n + col] = __float2half(sum);
    }
}

constexpr int kLayers = 24;
constexpr int kGS = 128;

static void permuteColumnwise(const std::vector<int8_t> &src, std::vector<int8_t> &dst, int N, int K) {
    dst.resize(src.size());
    for (int col = 0; col < N; ++col)
        for (int k = 0; k < K; ++k) {
            const int lane = k % 32, t = k / 32;
            dst[(size_t)col * K + 128 * (t / 4) + 4 * lane + (t % 4)] = src[(size_t)col * K + k];
        }
}

struct Weights {
    int8_t *wp[kLayers] = {};
    half *s[kLayers] = {};
};

struct ShapeSet {
    // qkv: q(896) k(128) v(128); gateup: g(4864) u(4864); 全部 K=896
    Weights wq, wk, wv, wg, wu;
    half *input = nullptr;
    half *out_q = nullptr, *out_k = nullptr, *out_v = nullptr, *out_g = nullptr, *out_u = nullptr;
};

static void allocW(Weights &w, int N, int K, std::mt19937 &rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int scale_rows = (K + kGS - 1) / kGS;
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int8_t> h((size_t)N * K), hp;
        for (auto &v : h) v = (int8_t)(dist(rng) * 30.0f);
        permuteColumnwise(h, hp, N, K);
        ck(cudaMalloc(&w.wp[l], (size_t)N * K), "malloc");
        ck(cudaMemcpy(w.wp[l], hp.data(), (size_t)N * K, cudaMemcpyHostToDevice), "copy");
        std::vector<half> sc((size_t)N * scale_rows, __float2half(0.01f));
        ck(cudaMalloc(&w.s[l], sc.size() * 2), "malloc s");
        ck(cudaMemcpy(w.s[l], sc.data(), sc.size() * 2, cudaMemcpyHostToDevice), "copy s");
    }
}

float measure(cudaGraphExec_t ge, cudaStream_t st, int reps) {
    for (int i = 0; i < 3; ++i) ck(cudaGraphLaunch(ge, st), "warm");
    ck(cudaStreamSynchronize(st), "wsync");
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, st);
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(ge, st), "launch");
    cudaEventRecord(b, st);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / reps;
}

void launchUnfused(const ShapeSet &ss, int l, cudaStream_t st) {
    constexpr int WPB = 4;
    auto one = [&](const Weights &w, half *out, int N) {
        dim3 grid((N + WPB - 1) / WPB);
        k_m1_permuted<<<grid, WPB * 32, 0, st>>>(ss.input, w.wp[l], w.s[l], out, N, 896, kGS);
    };
    one(ss.wq, ss.out_q, 896);
    one(ss.wk, ss.out_k, 128);
    one(ss.wv, ss.out_v, 128);
    one(ss.wg, ss.out_g, 4864);
    one(ss.wu, ss.out_u, 4864);
}

void launchFused(const ShapeSet &ss, int l, cudaStream_t st) {
    constexpr int WPB = 4;
    {
        Opnds<3> ops{};
        ops.ops[0] = {ss.wq.wp[l], ss.wq.s[l], ss.out_q, 896};
        ops.ops[1] = {ss.wk.wp[l], ss.wk.s[l], ss.out_k, 128};
        ops.ops[2] = {ss.wv.wp[l], ss.wv.s[l], ss.out_v, 128};
        dim3 grid((1152 + WPB - 1) / WPB);
        k_fused_permuted<1, 3><<<grid, WPB * 32, 0, st>>>(ss.input, ops, 1152, 896, kGS);
    }
    {
        Opnds<2> ops{};
        ops.ops[0] = {ss.wg.wp[l], ss.wg.s[l], ss.out_g, 4864};
        ops.ops[1] = {ss.wu.wp[l], ss.wu.s[l], ss.out_u, 4864};
        dim3 grid((9728 + WPB - 1) / WPB);
        k_fused_permuted<1, 2><<<grid, WPB * 32, 0, st>>>(ss.input, ops, 9728, 896, kGS);
    }
}

int main() {
    ck(cudaSetDevice(0), "setdev");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261222);
    ShapeSet ss;
    allocW(ss.wq, 896, 896, rng);
    allocW(ss.wk, 128, 896, rng);
    allocW(ss.wv, 128, 896, rng);
    allocW(ss.wg, 4864, 896, rng);
    allocW(ss.wu, 4864, 896, rng);
    ck(cudaMalloc(&ss.input, 896 * 2), "malloc in");
    ck(cudaMalloc(&ss.out_q, 896 * 2), "m1");
    ck(cudaMalloc(&ss.out_k, 128 * 2), "m2");
    ck(cudaMalloc(&ss.out_v, 128 * 2), "m3");
    ck(cudaMalloc(&ss.out_g, 4864 * 2), "m4");
    ck(cudaMalloc(&ss.out_u, 4864 * 2), "m5");
    std::vector<half> hi(896, __float2half(0.05f));
    ck(cudaMemcpy(ss.input, hi.data(), 896 * 2, cudaMemcpyHostToDevice), "copy in");

    // 正确性：fused 与 unfused 应 bitwise 一致
    {
        launchUnfused(ss, 0, st);
        ck(cudaDeviceSynchronize(), "s1");
        std::vector<half> ref_q(896), ref_g(4864);
        ck(cudaMemcpy(ref_q.data(), ss.out_q, 896 * 2, cudaMemcpyDeviceToHost), "c1");
        ck(cudaMemcpy(ref_g.data(), ss.out_g, 4864 * 2, cudaMemcpyDeviceToHost), "c2");
        cudaMemset(ss.out_q, 0, 896 * 2);
        cudaMemset(ss.out_g, 0, 4864 * 2);
        launchFused(ss, 0, st);
        ck(cudaDeviceSynchronize(), "s2");
        std::vector<half> tst_q(896), tst_g(4864);
        ck(cudaMemcpy(tst_q.data(), ss.out_q, 896 * 2, cudaMemcpyDeviceToHost), "c3");
        ck(cudaMemcpy(tst_g.data(), ss.out_g, 4864 * 2, cudaMemcpyDeviceToHost), "c4");
        size_t bad = 0;
        for (size_t i = 0; i < ref_q.size(); ++i)
            if (__half_as_ushort(ref_q[i]) != __half_as_ushort(tst_q[i])) ++bad;
        std::printf("verify,qkv_fused_vs_unfused,bad_bits,%zu,of,%zu\n", bad, ref_q.size());
        bad = 0;
        for (size_t i = 0; i < ref_g.size(); ++i)
            if (__half_as_ushort(ref_g[i]) != __half_as_ushort(tst_g[i])) ++bad;
        std::printf("verify,gateup_fused_vs_unfused,bad_bits,%zu,of,%zu\n", bad, ref_g.size());
    }

    // chain A/B
    cudaGraphExec_t ge_unfused, ge_fused;
    {
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "cap");
        for (int l = 0; l < kLayers; ++l) launchUnfused(ss, l, st);
        cudaGraph_t g;
        ck(cudaStreamEndCapture(st, &g), "end");
        ck(cudaGraphInstantiate(&ge_unfused, g, 0), "inst");
        cudaGraphDestroy(g);
    }
    {
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "cap");
        for (int l = 0; l < kLayers; ++l) launchFused(ss, l, st);
        cudaGraph_t g;
        ck(cudaStreamEndCapture(st, &g), "end");
        ck(cudaGraphInstantiate(&ge_fused, g, 0), "inst");
        cudaGraphDestroy(g);
    }
    std::vector<float> sa, sb;
    for (int r = 0; r < 8; ++r) {
        sa.push_back(measure(ge_unfused, st, 50));
        sb.push_back(measure(ge_fused, st, 50));
        std::printf("round,%d,unfused5,%.4f,fused2,%.4f,ratio,%.3f\n", r, sa.back(), sb.back(),
                    sa.back() / sb.back());
    }
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    std::printf("median,unfused5_kernels_per_layer,%.4f,fused2_kernels_per_layer,%.4f,ratio,%.3f\n",
                sa[4], sb[4], sa[4] / sb[4]);
    return 0;
}
