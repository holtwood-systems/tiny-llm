// 24 层 FFN down projection + residual 的 CUDA Graph 段测量。
// chain: w8a16_matmul_permuted(... -> tmp) + add_inplace(hidden,tmp)
// fused: w8a16_matmul_permuted_residual(... hidden)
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
    constexpr int M = 1, N = 896, K = 4864, GS = 128, L = 24;
    constexpr int SR = K / GS;
    half *input, *hidden, *tmp, *scales, *scales_t;
    int8_t *weight, *weight_p;
    CK(cudaMalloc(&input, (size_t)M * K * sizeof(half)));
    CK(cudaMalloc(&hidden, (size_t)M * N * sizeof(half)));
    CK(cudaMalloc(&tmp, (size_t)M * N * sizeof(half)));
    CK(cudaMalloc(&weight, (size_t)K * N));
    CK(cudaMalloc(&weight_p, (size_t)N * K));
    CK(cudaMalloc(&scales, (size_t)SR * N * sizeof(half)));
    CK(cudaMalloc(&scales_t, (size_t)N * SR * sizeof(half)));
    CK(cudaMemset(input, 0x20, (size_t)M * K * sizeof(half)));
    CK(cudaMemset(hidden, 0x21, (size_t)M * N * sizeof(half)));
    CK(cudaMemset(weight, 0x01, (size_t)K * N));
    CK(cudaMemset(weight_p, 0x01, (size_t)N * K));
    CK(cudaMemset(scales, 0x01, (size_t)SR * N * sizeof(half)));
    CK(cudaMemset(scales_t, 0x01, (size_t)N * SR * sizeof(half)));

    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    auto chain_once = [&] {
        w8a16_matmul_permuted(input, weight, scales, weight_p, scales_t, tmp, M, N, K, GS, stream);
        add_inplace(hidden, tmp, M * N, stream);
    };
    auto fused_once = [&] {
        if (!w8a16_matmul_permuted_residual(input, weight, scales, weight_p, scales_t, hidden, M,
                                            N, K, GS, stream)) {
            fprintf(stderr, "residual epilogue rejected production shape\n");
            exit(2);
        }
    };
    auto capture = [&](bool fused, cudaGraphExec_t *exec) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < L; ++l) fused ? fused_once() : chain_once();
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
        chain.push_back(time_replay(eg_chain, 20));
        fused.push_back(time_replay(eg_fused, 20));
    }
    auto med = [](std::vector<double> x) {
        std::sort(x.begin(), x.end());
        return x[x.size() / 2];
    };
    printf("graph 24-layer ffn-down-residual chain_ms fused_ms ratio (per round)\n");
    for (size_t i = 0; i < chain.size(); ++i)
        printf("%zu,%.5f,%.5f,%.3f\n", i, chain[i], fused[i], chain[i] / fused[i]);
    printf("median,%.5f,%.5f,%.3f\n", med(chain), med(fused), med(chain) / med(fused));
    cudaGraphExecDestroy(eg_chain);
    cudaGraphExecDestroy(eg_fused);
    return 0;
}
