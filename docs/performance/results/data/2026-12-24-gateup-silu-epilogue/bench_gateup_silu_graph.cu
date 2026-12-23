// 24 层 gate/up projection + SiLU-mul 的 CUDA Graph 段测量。
// chain: w8a16_matmul2_same_input_transposed(... -> gate,up) + silu_mul_inplace(gate,up)
// fused: w8a16_matmul2_silu_mul_same_input_permuted(... -> gate)
// 每层使用独立权重切片，避免小工作集反复命中 L2 而高估 bandwidth-bound 段。
#include "elementwise.cuh"
#include "w8a16_matmul.cuh"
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

    std::vector<half> h_input((size_t)M * K, __float2half(0.01f));
    std::vector<half> h_scales((size_t)L * N * SR, __float2half(0.01f));
    std::vector<int8_t> h_weight((size_t)L * N * K, 1);
    CK(cudaMemcpy(input, h_input.data(), h_input.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gate_scales, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(up_scales, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gate_weight, h_weight.data(), h_weight.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(up_weight, h_weight.data(), h_weight.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    auto chain_once = [&](int layer) {
        const size_t woff = (size_t)layer * N * K;
        const size_t soff = (size_t)layer * N * SR;
        if (!w8a16_matmul2_same_input_transposed(input, gate_weight + woff, gate_scales + soff,
                                                 gate, N, up_weight + woff, up_scales + soff, up,
                                                 N, M, K, GS, stream)) {
            fprintf(stderr, "baseline gate/up projection rejected production shape\n");
            exit(2);
        }
        silu_mul_inplace(gate, up, M * N, stream);
    };
    auto fused_once = [&](int layer) {
        const size_t woff = (size_t)layer * N * K;
        const size_t soff = (size_t)layer * N * SR;
        if (!w8a16_matmul2_silu_mul_same_input_permuted(input, gate_weight + woff,
                                                        gate_scales + soff, up_weight + woff,
                                                        up_scales + soff, gate, N, M, K, GS,
                                                        stream)) {
            fprintf(stderr, "gate/up SiLU epilogue rejected production shape\n");
            exit(2);
        }
    };
    auto capture = [&](bool fused, cudaGraphExec_t *exec) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < L; ++l) fused ? fused_once(l) : chain_once(l);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(graph));
        return cudaSuccess;
    };
    cudaGraphExec_t eg_chain = nullptr, eg_fused = nullptr;
    if (capture(false, &eg_chain) != cudaSuccess) return 1;
    if (capture(true, &eg_fused) != cudaSuccess) return 1;

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time_replay = [&](cudaGraphExec_t eg, int reps) {
        for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(eg, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaEventRecord(e0, stream));
        for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(eg, stream));
        CK(cudaEventRecord(e1, stream));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms) / reps;
    };
    std::vector<double> chain, fused;
    for (int round = 0; round < 9; ++round) {
        if (round % 2 == 0) {
            chain.push_back(time_replay(eg_chain, 20));
            fused.push_back(time_replay(eg_fused, 20));
        } else {
            fused.push_back(time_replay(eg_fused, 20));
            chain.push_back(time_replay(eg_chain, 20));
        }
    }
    auto med = [](std::vector<double> x) {
        std::sort(x.begin(), x.end());
        return x[x.size() / 2];
    };
    printf("round,chain_ms,fused_ms,ratio\n");
    for (size_t i = 0; i < chain.size(); ++i)
        printf("%zu,%.5f,%.5f,%.3f\n", i, chain[i], fused[i], chain[i] / fused[i]);
    printf("median,%.5f,%.5f,%.3f\n", med(chain), med(fused), med(chain) / med(fused));
    cudaGraphExecDestroy(eg_chain);
    cudaGraphExecDestroy(eg_fused);
    return 0;
}
