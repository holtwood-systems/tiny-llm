// Pair-wide input prototype for down projection small-M laneinput GEMV.
// Compares the production 128-group laneinput residual kernel with a scoped
// 256-k pair-wide input layout. Weight layout and arithmetic order are unchanged.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                            \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),     \
                         __FILE__, __LINE__);                                            \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffffu, val, offset);
    return val;
}

template <int MVAL>
__global__ void down_laneinput_residual_kernel(const half *__restrict__ input_p,
                                               const int8_t *__restrict__ weight_p,
                                               const half *__restrict__ scales_t,
                                               half *__restrict__ hidden, int N, int K,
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
        float          wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wf[j] = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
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

template <int MVAL>
__global__ void down_pairinput_residual_kernel(const half *__restrict__ input_pw,
                                               const int8_t *__restrict__ weight_p,
                                               const half *__restrict__ scales_t,
                                               half *__restrict__ hidden, int N, int K,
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

static size_t lane_pos(size_t k) {
    return (k & ~static_cast<size_t>(127)) | ((k & 31) << 2) | ((k >> 5) & 3);
}

static size_t pair_pos(size_t k) {
    const size_t pair_base = k & ~static_cast<size_t>(255);
    const size_t r = k & 255;
    const size_t group_parity = (r >> 7) & 1;
    const size_t within = r & 127;
    const size_t lane = within & 31;
    const size_t j = (within >> 5) & 3;
    return pair_base + lane * 8 + group_parity * 4 + j;
}

static void permute_input_lane(const std::vector<half> &in, std::vector<half> *out, int M, int K) {
    out->assign(in.size(), __float2half(0.0f));
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            (*out)[(size_t)m * K + lane_pos(k)] = in[(size_t)m * K + k];
}

static void permute_input_pair(const std::vector<half> &in, std::vector<half> *out, int M, int K) {
    out->assign(in.size(), __float2half(0.0f));
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            (*out)[(size_t)m * K + pair_pos(k)] = in[(size_t)m * K + k];
}

static void permute_weight_cols(const std::vector<int8_t> &weight, std::vector<int8_t> *out, int N,
                                int K) {
    out->assign((size_t)N * K, 0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            (*out)[(size_t)n * K + lane_pos(k)] = weight[(size_t)k * N + n];
}

template <typename T>
static T *dalloc(size_t n) {
    T *p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <typename T>
static void copy_to(T *dst, const std::vector<T> &src) {
    CK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

static int bit_mismatches(const std::vector<half> &a, const std::vector<half> &b) {
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(half)) != 0) ++bad;
    return bad;
}

template <int MVAL>
static void verify_shape(int M, int N, int K, int gs, std::mt19937 *rng) {
    if (M != MVAL) std::exit(2);
    const int sr = (K + gs - 1) / gs;
    std::uniform_real_distribution<float> xf(-0.5f, 0.5f);
    std::uniform_int_distribution<int> wi(-8, 7);
    std::vector<half> input((size_t)M * K), hidden0((size_t)M * N), scales((size_t)sr * N);
    std::vector<int8_t> weight((size_t)K * N);
    for (auto &x : input) x = __float2half(xf(*rng));
    for (auto &x : hidden0) x = __float2half(xf(*rng) * 0.25f);
    for (auto &x : scales) x = __float2half(0.05f + 0.03f * xf(*rng));
    for (auto &x : weight) x = static_cast<int8_t>(wi(*rng));

    std::vector<half> input_lane, input_pair;
    std::vector<int8_t> weight_p;
    permute_input_lane(input, &input_lane, M, K);
    permute_input_pair(input, &input_pair, M, K);
    permute_weight_cols(weight, &weight_p, N, K);

    half *d_il = dalloc<half>(input.size());
    half *d_ip = dalloc<half>(input.size());
    half *d_ha = dalloc<half>(hidden0.size());
    half *d_hb = dalloc<half>(hidden0.size());
    half *d_sc = dalloc<half>(scales.size());
    int8_t *d_wp = dalloc<int8_t>(weight_p.size());
    copy_to(d_il, input_lane);
    copy_to(d_ip, input_pair);
    copy_to(d_ha, hidden0);
    copy_to(d_hb, hidden0);
    copy_to(d_sc, scales);
    copy_to(d_wp, weight_p);

    constexpr int warps = 4;
    dim3 block(warps * 32), grid((N + warps - 1) / warps);
    down_laneinput_residual_kernel<MVAL><<<grid, block>>>(d_il, d_wp, d_sc, d_ha, N, K, gs);
    down_pairinput_residual_kernel<MVAL><<<grid, block>>>(d_ip, d_wp, d_sc, d_hb, N, K, gs);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<half> ha(hidden0.size()), hb(hidden0.size());
    CK(cudaMemcpy(ha.data(), d_ha, ha.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), d_hb, hb.size() * sizeof(half), cudaMemcpyDeviceToHost));
    const int bad = bit_mismatches(ha, hb);
    std::printf("verify,M=%d,N=%d,K=%d,gs=%d,bad_bits,%d,of,%zu\n", M, N, K, gs, bad,
                hidden0.size());
    if (bad != 0) std::exit(3);

    cudaFree(d_il);
    cudaFree(d_ip);
    cudaFree(d_ha);
    cudaFree(d_hb);
    cudaFree(d_sc);
    cudaFree(d_wp);
}

struct LayerWeights {
    int8_t *weight = nullptr;
    half *scales = nullptr;
};

template <int MVAL>
static float time_graph_variant(cudaGraphExec_t exec, int reps, cudaStream_t stream) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> ts;
    ts.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CK(cudaEventRecord(a, stream));
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaEventRecord(b, stream));
        CK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, a, b));
        ts.push_back(ms * 1000.0f);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

template <int MVAL>
static void bench_production_shape(int M, std::mt19937 *rng) {
    const int N = 896, K = 4864, gs = 128, layers = 24;
    const int sr = (K + gs - 1) / gs;
    std::uniform_real_distribution<float> xf(-0.35f, 0.35f);
    std::uniform_int_distribution<int> wi(-8, 7);
    std::vector<half> input((size_t)M * K), hidden0((size_t)M * N);
    for (auto &x : input) x = __float2half(xf(*rng));
    for (auto &x : hidden0) x = __float2half(xf(*rng) * 0.2f);
    std::vector<half> input_lane, input_pair;
    permute_input_lane(input, &input_lane, M, K);
    permute_input_pair(input, &input_pair, M, K);

    half *d_il = dalloc<half>(input.size());
    half *d_ip = dalloc<half>(input.size());
    half *d_ha = dalloc<half>(hidden0.size());
    half *d_hb = dalloc<half>(hidden0.size());
    copy_to(d_il, input_lane);
    copy_to(d_ip, input_pair);
    copy_to(d_ha, hidden0);
    copy_to(d_hb, hidden0);

    std::vector<LayerWeights> ws(layers);
    std::vector<std::vector<int8_t>> host_wp(layers);
    std::vector<std::vector<half>> host_sc(layers);
    for (int l = 0; l < layers; ++l) {
        std::vector<int8_t> weight((size_t)K * N);
        host_sc[l].resize((size_t)sr * N);
        for (auto &x : weight) x = static_cast<int8_t>(wi(*rng));
        for (auto &x : host_sc[l]) x = __float2half(0.05f + 0.02f * xf(*rng));
        permute_weight_cols(weight, &host_wp[l], N, K);
        ws[l].weight = dalloc<int8_t>(host_wp[l].size());
        ws[l].scales = dalloc<half>(host_sc[l].size());
        copy_to(ws[l].weight, host_wp[l]);
        copy_to(ws[l].scales, host_sc[l]);
    }

    constexpr int warps = 4;
    dim3 block(warps * 32), grid((N + warps - 1) / warps);
    cudaGraph_t graph_a, graph_b;
    cudaGraphExec_t exec_a = nullptr, exec_b = nullptr;
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < layers; ++l)
        down_laneinput_residual_kernel<MVAL><<<grid, block, 0, stream>>>(
            d_il, ws[l].weight, ws[l].scales, d_ha, N, K, gs);
    CK(cudaStreamEndCapture(stream, &graph_a));
    CK(cudaGraphInstantiate(&exec_a, graph_a, nullptr, nullptr, 0));
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < layers; ++l)
        down_pairinput_residual_kernel<MVAL><<<grid, block, 0, stream>>>(
            d_ip, ws[l].weight, ws[l].scales, d_hb, N, K, gs);
    CK(cudaStreamEndCapture(stream, &graph_b));
    CK(cudaGraphInstantiate(&exec_b, graph_b, nullptr, nullptr, 0));

    // Warm both executables once before alternating rounds.
    CK(cudaGraphLaunch(exec_a, stream));
    CK(cudaGraphLaunch(exec_b, stream));
    CK(cudaDeviceSynchronize());

    std::vector<float> lane_rounds, pair_rounds;
    for (int round = 0; round < 8; ++round) {
        if ((round & 1) == 0) {
            lane_rounds.push_back(time_graph_variant<MVAL>(exec_a, 7, stream));
            pair_rounds.push_back(time_graph_variant<MVAL>(exec_b, 7, stream));
        } else {
            pair_rounds.push_back(time_graph_variant<MVAL>(exec_b, 7, stream));
            lane_rounds.push_back(time_graph_variant<MVAL>(exec_a, 7, stream));
        }
    }
    const float lane_med = lane_rounds[lane_rounds.size() / 2];
    const float pair_med = pair_rounds[pair_rounds.size() / 2];
    std::printf("bench,M=%d,lane_us,", M);
    for (size_t i = 0; i < lane_rounds.size(); ++i)
        std::printf("%s%.3f", i == 0 ? "" : ",", lane_rounds[i]);
    std::printf(",pair_us,");
    for (size_t i = 0; i < pair_rounds.size(); ++i)
        std::printf("%s%.3f", i == 0 ? "" : ",", pair_rounds[i]);
    std::printf(",lane_med,%.3f,pair_med,%.3f,ratio,%.4f\n", lane_med, pair_med,
                lane_med / pair_med);

    cudaGraphExecDestroy(exec_a);
    cudaGraphExecDestroy(exec_b);
    cudaGraphDestroy(graph_a);
    cudaGraphDestroy(graph_b);
    for (auto &w : ws) {
        cudaFree(w.weight);
        cudaFree(w.scales);
    }
    cudaFree(d_il);
    cudaFree(d_ip);
    cudaFree(d_ha);
    cudaFree(d_hb);
    cudaStreamDestroy(stream);
}

int main() {
    std::mt19937 rng(1234);
    verify_shape<4>(4, 896, 4864, 128, &rng);
    verify_shape<8>(8, 896, 4864, 128, &rng);
    verify_shape<4>(4, 192, 512, 128, &rng);
    verify_shape<8>(8, 192, 512, 128, &rng);
    bench_production_shape<4>(4, &rng);
    bench_production_shape<8>(8, &rng);
    CK(cudaDeviceSynchronize());
    return 0;
}
