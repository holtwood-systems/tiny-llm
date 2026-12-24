#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                                              \
    do {                                                                                           \
        cudaError_t err_ = (x);                                                                    \
        if (err_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__,   \
                         __LINE__);                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

template <int MVAL>
__global__ void lmhead_smallm_baseline_kernel(const half *__restrict__ input,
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

// 只向量化 weight：weight_p 的每个 128-k group 内按 lane*4+j 重排；
// input 仍按原 logical k scalar load。每个 acc[m] 的 k 顺序不变。
template <int MVAL>
__global__ void lmhead_smallm_wvec_kernel(const half *__restrict__ input,
                                          const half *__restrict__ weight_p,
                                          half *__restrict__ output, int N, int K) {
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
        const half *wbase = weight_p + (size_t)col * K + 128 * g + 4 * lane;
        const uint2 wv = *reinterpret_cast<const uint2 *>(wbase);
        const half2 w01 = *reinterpret_cast<const half2 *>(&wv.x);
        const half2 w23 = *reinterpret_cast<const half2 *>(&wv.y);
        const float w[4] = {__half2float(w01.x), __half2float(w01.y), __half2float(w23.x),
                            __half2float(w23.y)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 128 * g + lane + 32 * j;
#pragma unroll
            for (int m = 0; m < MVAL; ++m)
                acc[m] += __half2float(input[(size_t)m * K + k]) * w[j];
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

// 只向量化 input：input_p 按 lane*4+j 重排；weight 仍按原 transposed logical k scalar load。
template <int MVAL>
__global__ void lmhead_smallm_xvec_kernel(const half *__restrict__ input_p,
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

// input/weight 都按 lane*4+j 重排；严格保持原每 lane k 顺序与每行 acc 链。
template <int MVAL>
__global__ void lmhead_smallm_bothvec_kernel(const half *__restrict__ input_p,
                                             const half *__restrict__ weight_p,
                                             half *__restrict__ output, int N, int K) {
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
        const half *wbase = weight_p + (size_t)col * K + 128 * g + 4 * lane;
        const uint2 wv = *reinterpret_cast<const uint2 *>(wbase);
        const half2 w01 = *reinterpret_cast<const half2 *>(&wv.x);
        const half2 w23 = *reinterpret_cast<const half2 *>(&wv.y);
        const float w[4] = {__half2float(w01.x), __half2float(w01.y), __half2float(w23.x),
                            __half2float(w23.y)};
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_p + (size_t)m * K + 128 * g + 4 * lane;
            const uint2 xv = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            const float x[4] = {__half2float(x01.x), __half2float(x01.y), __half2float(x23.x),
                                __half2float(x23.y)};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[m] += x[j] * w[j];
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) output[(size_t)m * N + col] = __float2half(sum);
    }
}

static size_t lane_pos(size_t r) {
    return (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
}

template <typename T>
static T *dalloc(size_t n) {
    T *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <typename T>
static void copy_to_device(T *dst, const std::vector<T> &src) {
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
static void copy_to_host(std::vector<T> &dst, const T *src, size_t n) {
    dst.resize(n);
    CUDA_CHECK(cudaMemcpy(dst.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
}

template <int MVAL>
static void launch_variant(const std::string &name, const half *input, const half *input_p,
                           const half *weight, const half *weight_p, half *output, int N, int K,
                           cudaStream_t stream) {
    constexpr int WARPS_PER_BLOCK = 4;
    dim3          block(WARPS_PER_BLOCK * 32);
    dim3          grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    if (name == "base") {
        lmhead_smallm_baseline_kernel<MVAL><<<grid, block, 0, stream>>>(input, weight, output, N, K);
    } else if (name == "wvec") {
        lmhead_smallm_wvec_kernel<MVAL><<<grid, block, 0, stream>>>(input, weight_p, output, N, K);
    } else if (name == "xvec") {
        lmhead_smallm_xvec_kernel<MVAL><<<grid, block, 0, stream>>>(input_p, weight, output, N, K);
    } else if (name == "both") {
        lmhead_smallm_bothvec_kernel<MVAL><<<grid, block, 0, stream>>>(input_p, weight_p, output, N,
                                                                       K);
    } else {
        std::fprintf(stderr, "unknown variant %s\n", name.c_str());
        std::exit(1);
    }
}

template <int MVAL>
static void run_case(int N, int K) {
    std::printf("case,M=%d,N=%d,K=%d\n", MVAL, N, K);
    std::mt19937                          gen(123 + MVAL + N);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    std::vector<half>                     input((size_t)MVAL * K), weight((size_t)N * K);
    for (auto &x : input)
        x = __float2half(dist(gen));
    for (auto &x : weight)
        x = __float2half(dist(gen));

    std::vector<half> input_p(input.size()), weight_p(weight.size());
    for (int m = 0; m < MVAL; ++m)
        for (int k = 0; k < K; ++k)
            input_p[(size_t)m * K + lane_pos(k)] = input[(size_t)m * K + k];
    for (size_t n = 0; n < (size_t)N; ++n)
        for (int k = 0; k < K; ++k)
            weight_p[n * K + lane_pos(k)] = weight[n * K + k];

    half *d_input = dalloc<half>(input.size());
    half *d_input_p = dalloc<half>(input_p.size());
    half *d_weight = dalloc<half>(weight.size());
    half *d_weight_p = dalloc<half>(weight_p.size());
    half *d_ref = dalloc<half>((size_t)MVAL * N);
    half *d_out = dalloc<half>((size_t)MVAL * N);
    copy_to_device(d_input, input);
    copy_to_device(d_input_p, input_p);
    copy_to_device(d_weight, weight);
    copy_to_device(d_weight_p, weight_p);

    const std::vector<std::string> variants = {"base", "wvec", "xvec", "both"};
    launch_variant<MVAL>("base", d_input, d_input_p, d_weight, d_weight_p, d_ref, N, K, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> ref, out;
    copy_to_host(ref, d_ref, (size_t)MVAL * N);
    for (const auto &name : variants) {
        CUDA_CHECK(cudaMemset(d_out, 0, (size_t)MVAL * N * sizeof(half)));
        launch_variant<MVAL>(name, d_input, d_input_p, d_weight, d_weight_p, d_out, N, K, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        copy_to_host(out, d_out, (size_t)MVAL * N);
        size_t bad = 0;
        for (size_t i = 0; i < out.size(); ++i)
            if (std::memcmp(&out[i], &ref[i], sizeof(half)) != 0) ++bad;
        std::printf("verify,%s,bad_bits,%zu,of,%zu\n", name.c_str(), bad, out.size());
    }

    // CUDA Graph repeated-kernel timing. 272MB weight does not fit L2，因此重复读同一
    // LM head 权重仍接近生产每 step 的冷权重流；交替顺序降低时钟/邻居噪声偏差。
    constexpr int repetitions = 4;
    constexpr int rounds = 6;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::vector<cudaGraphExec_t> execs(variants.size(), nullptr);
    for (size_t v = 0; v < variants.size(); ++v) {
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int r = 0; r < repetitions; ++r)
            launch_variant<MVAL>(variants[v], d_input, d_input_p, d_weight, d_weight_p, d_out, N, K,
                                 stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&execs[v], graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<std::vector<float>> times(variants.size());
    for (int round = 0; round < rounds; ++round) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t vi = 0; vi < variants.size(); ++vi) {
                const size_t idx = pass == 0 ? vi : variants.size() - 1 - vi;
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                CUDA_CHECK(cudaGraphLaunch(execs[idx], stream));
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (round > 0 || pass > 0) times[idx].push_back(ms * 1000.0f / repetitions);
            }
        }
    }
    for (size_t v = 0; v < variants.size(); ++v) {
        std::sort(times[v].begin(), times[v].end());
        const float med = times[v][times[v].size() / 2];
        std::printf("bench,%s,median_us,%.3f,min_us,%.3f,max_us,%.3f\n", variants[v].c_str(), med,
                    times[v].front(), times[v].back());
        CUDA_CHECK(cudaGraphExecDestroy(execs[v]));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    cudaFree(d_input);
    cudaFree(d_input_p);
    cudaFree(d_weight);
    cudaFree(d_weight_p);
    cudaFree(d_ref);
    cudaFree(d_out);
}

int main() {
    run_case<4>(151936, 896);
    run_case<8>(151936, 896);
    run_case<8>(4096, 896);
    return 0;
}
