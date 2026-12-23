// Temporary prototype harness: compare production chain, block-paired epilogue,
// same-warp dual-column epilogue, and 2-warp pair epilogue for gate/up+SiLU.
#include "elementwise.cuh"
#include "w8a16_matmul.cuh"
#include "warp_utils.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace tiny_llm::kernels;

void ck(cudaError_t e, const char *file, int line) {
    if (e != cudaSuccess) {
        fprintf(stderr, "cuda error %s:%d %s\n", file, line, cudaGetErrorString(e));
        exit(1);
    }
}
#define CK(x) ck((x), __FILE__, __LINE__)

template <int MVAL>
__global__ void gateup_silu_dual_kernel(const half *__restrict__ input,
                                        const int8_t *__restrict__ gate_weight_p,
                                        const half *__restrict__ gate_scales_t,
                                        const int8_t *__restrict__ up_weight_p,
                                        const half *__restrict__ up_scales_t,
                                        half *__restrict__ output, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float accg[MVAL], accu[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        accg[m] = 0.0f;
        accu[m] = 0.0f;
    }
    const uint32_t *grow = reinterpret_cast<const uint32_t *>(gate_weight_p + (size_t)col * K);
    const uint32_t *urow = reinterpret_cast<const uint32_t *>(up_weight_p + (size_t)col * K);
    const half *gsrow = gate_scales_t + (size_t)col * scale_rows;
    const half *usrow = up_scales_t + (size_t)col * scale_rows;
    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t gwq = grow[(size_t)g * 32 + lane];
        const uint32_t uwq = urow[(size_t)g * 32 + lane];
        const float gs = __half2float(gsrow[(128 * g) / group_size]);
        const float us = __half2float(usrow[(128 * g) / group_size]);
        const int k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = k0 + 32 * j;
            const float gw = static_cast<float>(static_cast<int8_t>((gwq >> (8 * j)) & 0xff)) * gs;
            const float uw = static_cast<float>(static_cast<int8_t>((uwq >> (8 * j)) & 0xff)) * us;
#pragma unroll
            for (int m = 0; m < MVAL; ++m) {
                const float x = __half2float(input[(size_t)m * K + k]);
                accg[m] += x * gw;
                accu[m] += x * uw;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sumg = warp_reduce_sum(accg[m]);
        const float sumu = warp_reduce_sum(accu[m]);
        if (lane == 0) {
            const float gv = __half2float(__float2half(sumg));
            const float uv = __half2float(__float2half(sumu));
            const float silu = gv / (1.0f + expf(-gv));
            output[(size_t)m * N + col] = __float2half(silu * uv);
        }
    }
}

template <int MVAL>
__global__ void gateup_silu_pair1_kernel(const half *__restrict__ input,
                                         const int8_t *__restrict__ gate_weight_p,
                                         const half *__restrict__ gate_scales_t,
                                         const int8_t *__restrict__ up_weight_p,
                                         const half *__restrict__ up_scales_t,
                                         half *__restrict__ output, int N, int K, int group_size) {
    const int col = blockIdx.x;
    const bool is_up = threadIdx.x >= 32;
    const bool valid = col < N;
    const int lane = threadIdx.x & 31;
    const int8_t *weight_p = is_up ? up_weight_p : gate_weight_p;
    const half *scales_t = is_up ? up_scales_t : gate_scales_t;
    const int scale_rows = (K + group_size - 1) / group_size;
    float acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;
    if (valid) {
        const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
        const half *srow = scales_t + (size_t)col * scale_rows;
        for (int g = 0; g < K / 128; ++g) {
            const uint32_t wq = wrow[(size_t)g * 32 + lane];
            const float s = __half2float(srow[(128 * g) / group_size]);
            const int k0 = lane + 128 * g;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + 32 * j;
                const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
#pragma unroll
                for (int m = 0; m < MVAL; ++m)
                    acc[m] += __half2float(input[(size_t)m * K + k]) * w;
            }
        }
    }
    __shared__ half gv[MVAL], uv[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (is_up) uv[m] = __float2half(sum); else gv[m] = __float2half(sum);
        }
    }
    __syncthreads();
    if (!is_up && valid) {
        for (int m = lane; m < MVAL; m += 32) {
            const float g = __half2float(gv[m]);
            const float u = __half2float(uv[m]);
            const float silu = g / (1.0f + expf(-g));
            output[(size_t)m * N + col] = __float2half(silu * u);
        }
    }
}

int main() {
    constexpr int M = 1, N = 4864, K = 896, GS = 128, L = 24;
    constexpr int SR = K / GS;
    half *input, *gate, *up, *gate_scales, *up_scales;
    int8_t *gate_weight, *up_weight;
    CK(cudaMalloc(&input, (size_t)M * K * sizeof(half)));
    CK(cudaMalloc(&gate, (size_t)M * N * sizeof(half)));
    CK(cudaMalloc(&up, (size_t)M * N * sizeof(half)));
    CK(cudaMalloc(&gate_weight, (size_t)L * N * K));
    CK(cudaMalloc(&up_weight, (size_t)L * N * K));
    CK(cudaMalloc(&gate_scales, (size_t)L * N * SR * sizeof(half)));
    CK(cudaMalloc(&up_scales, (size_t)L * N * SR * sizeof(half)));
    std::vector<half> h_input((size_t)M * K);
    for (size_t i = 0; i < h_input.size(); ++i)
        h_input[i] = __float2half(((int)(i * 37 % 101) - 50) / 500.0f);
    std::vector<half> h_scales((size_t)L * N * SR, __float2half(0.005f));
    std::vector<int8_t> h_weight((size_t)L * N * K);
    for (size_t i = 0; i < h_weight.size(); ++i) h_weight[i] = (int8_t)((i * 17 + (i >> 7)) % 31 - 15);
    CK(cudaMemcpy(input, h_input.data(), h_input.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gate_scales, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(up_scales, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gate_weight, h_weight.data(), h_weight.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(up_weight, h_weight.data(), h_weight.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    auto chain_once = [&](int layer) {
        const size_t woff = (size_t)layer * N * K, soff = (size_t)layer * N * SR;
        if (!w8a16_matmul2_same_input_transposed(input, gate_weight + woff, gate_scales + soff,
                                                 gate, N, up_weight + woff, up_scales + soff, up,
                                                 N, M, K, GS, stream)) exit(2);
        silu_mul_inplace(gate, up, M * N, stream);
    };
    auto paired_once = [&](int layer) {
        const size_t woff = (size_t)layer * N * K, soff = (size_t)layer * N * SR;
        if (!w8a16_matmul2_silu_mul_same_input_permuted(input, gate_weight + woff,
                                                        gate_scales + soff, up_weight + woff,
                                                        up_scales + soff, gate, N, M, K, GS,
                                                        stream)) exit(2);
    };
    auto dual_once = [&](int layer) {
        const size_t woff = (size_t)layer * N * K, soff = (size_t)layer * N * SR;
        dim3 block(128), grid((N + 3) / 4);
        gateup_silu_dual_kernel<1><<<grid, block, 0, stream>>>(
            input, gate_weight + woff, gate_scales + soff, up_weight + woff, up_scales + soff,
            gate, N, K, GS);
    };
    auto pair1_once = [&](int layer) {
        const size_t woff = (size_t)layer * N * K, soff = (size_t)layer * N * SR;
        dim3 block(64), grid(N);
        gateup_silu_pair1_kernel<1><<<grid, block, 0, stream>>>(
            input, gate_weight + woff, gate_scales + soff, up_weight + woff, up_scales + soff,
            gate, N, K, GS);
    };

    using Fn = void (*)(int);
    // std::function/lambda capture complexity avoided by repeating explicit capture lambdas.
    auto capture = [&](int variant, cudaGraphExec_t *exec) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < L; ++l) {
            if (variant == 0) chain_once(l);
            else if (variant == 1) paired_once(l);
            else if (variant == 2) dual_once(l);
            else pair1_once(l);
        }
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(graph));
        return cudaSuccess;
    };
    const char *names[4] = {"chain", "paired4", "dual", "pair1"};
    cudaGraphExec_t eg[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int v = 0; v < 4; ++v) if (capture(v, &eg[v]) != cudaSuccess) return 1;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto time_replay = [&](cudaGraphExec_t x, int reps) {
        for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(x, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaEventRecord(e0, stream));
        for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(x, stream));
        CK(cudaEventRecord(e1, stream));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
        return (double)ms / reps;
    };
    double vals[4][9];
    for (int r = 0; r < 9; ++r) {
        if (r % 2 == 0) {
            for (int v = 0; v < 4; ++v) vals[v][r] = time_replay(eg[v], 20);
        } else {
            for (int v = 3; v >= 0; --v) vals[v][r] = time_replay(eg[v], 20);
        }
    }
    printf("round,chain,paired4,dual,pair1\n");
    for (int r = 0; r < 9; ++r)
        printf("%d,%.5f,%.5f,%.5f,%.5f\n", r, vals[0][r], vals[1][r], vals[2][r], vals[3][r]);
    printf("medians");
    for (int v = 0; v < 4; ++v) {
        std::vector<double> x(vals[v], vals[v] + 9); std::sort(x.begin(), x.end());
        printf(",%.5f", x[4]);
    }
    printf("\n");
    return 0;
}
