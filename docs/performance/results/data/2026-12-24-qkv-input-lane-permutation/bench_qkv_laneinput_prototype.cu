#include "w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using tiny_llm::kernels::w8a16_matmul3_same_input_laneinput_permuted;
using tiny_llm::kernels::w8a16_matmul3_same_input_transposed;

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static double bench_graph(cudaGraphExec_t exec, cudaStream_t stream, int iters) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<float> times;
    for (int i = 0; i < iters; ++i) {
        ck(cudaEventRecord(a, stream), "event a");
        ck(cudaGraphLaunch(exec, stream), "graph launch");
        ck(cudaEventRecord(b, stream), "event b");
        ck(cudaEventSynchronize(b), "event sync");
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return times[times.size() / 2];
}

int main() {
#ifndef PROTO_M
#define PROTO_M 8
#endif
    constexpr int M = PROTO_M, N0 = 896, N1 = 128, N2 = 128, K = 896, GS = 128, LAYERS = 24;
    const int sr = K / GS;
    std::vector<half> x(M * K), xp(M * K);
    for (int i = 0; i < M * K; ++i)
        x[i] = __float2half(((i * 37) % 101 - 50) * 0.01f);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) {
            size_t r = (size_t)k;
            size_t pos = (r & ~(size_t)127) | ((r & 31) << 2) | ((r >> 5) & 3);
            xp[(size_t)m * K + pos] = x[(size_t)m * K + k];
        }

    half *dx = nullptr, *dxp = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr;
    ck(cudaMalloc(&dx, M * K * sizeof(half)), "malloc x");
    ck(cudaMalloc(&dxp, M * K * sizeof(half)), "malloc xp");
    ck(cudaMalloc(&dq, M * N0 * sizeof(half)), "malloc q");
    ck(cudaMalloc(&dk, M * N1 * sizeof(half)), "malloc k");
    ck(cudaMalloc(&dv, M * N2 * sizeof(half)), "malloc v");
    ck(cudaMemcpy(dx, x.data(), M * K * sizeof(half), cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemcpy(dxp, xp.data(), M * K * sizeof(half), cudaMemcpyHostToDevice), "copy xp");

    struct LayerBuf {
        int8_t *qw, *kw, *vw;
        half   *qs, *ks, *vs;
    };
    std::vector<LayerBuf> bufs(LAYERS);
    for (auto &b : bufs) {
        ck(cudaMalloc(&b.qw, (size_t)N0 * K), "malloc qw");
        ck(cudaMalloc(&b.kw, (size_t)N1 * K), "malloc kw");
        ck(cudaMalloc(&b.vw, (size_t)N2 * K), "malloc vw");
        ck(cudaMalloc(&b.qs, (size_t)N0 * sr * sizeof(half)), "malloc qs");
        ck(cudaMalloc(&b.ks, (size_t)N1 * sr * sizeof(half)), "malloc ks");
        ck(cudaMalloc(&b.vs, (size_t)N2 * sr * sizeof(half)), "malloc vs");
        ck(cudaMemset(b.qw, 0x11, (size_t)N0 * K), "memset qw");
        ck(cudaMemset(b.kw, 0x23, (size_t)N1 * K), "memset kw");
        ck(cudaMemset(b.vw, 0x35, (size_t)N2 * K), "memset vw");
        ck(cudaMemset(b.qs, 0x3c, (size_t)N0 * sr * sizeof(half)), "memset qs");
        ck(cudaMemset(b.ks, 0x3c, (size_t)N1 * sr * sizeof(half)), "memset ks");
        ck(cudaMemset(b.vs, 0x3c, (size_t)N2 * sr * sizeof(half)), "memset vs");
    }

    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    auto capture = [&](bool laneinput, cudaGraphExec_t *exec_out) {
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        for (auto &b : bufs) {
            bool ok = false;
            if (laneinput) {
                ok = w8a16_matmul3_same_input_laneinput_permuted(
                    dxp, b.qw, b.qs, dq, N0, b.kw, b.ks, dk, N1, b.vw, b.vs, dv, N2, M, K,
                    GS, stream);
            } else {
                ok = w8a16_matmul3_same_input_transposed(dx, b.qw, b.qs, dq, N0, b.kw, b.ks, dk,
                                                          N1, b.vw, b.vs, dv, N2, M, K, GS,
                                                          stream);
            }
            if (!ok) {
                std::fprintf(stderr, "launch rejected laneinput=%d\n", (int)laneinput);
                std::exit(2);
            }
        }
        cudaGraph_t captured = nullptr;
        ck(cudaStreamEndCapture(stream, &captured), "end capture");
        ck(cudaGraphInstantiate(exec_out, captured, nullptr, nullptr, 0), "instantiate");
        cudaGraphDestroy(captured);
    };

    cudaGraphExec_t base = nullptr, lane = nullptr;
    capture(false, &base);
    capture(true, &lane);
    for (int i = 0; i < 4; ++i) {
        ck(cudaGraphLaunch(base, stream), "warm base");
        ck(cudaGraphLaunch(lane, stream), "warm lane");
    }
    ck(cudaStreamSynchronize(stream), "warm sync");
    double tb = bench_graph(base, stream, 30);
    double tf = bench_graph(lane, stream, 30);
    double tb2 = bench_graph(base, stream, 30);
    double tf2 = bench_graph(lane, stream, 30);
    std::printf("standard_ms,%.6f,%.6f\nlaneinput_ms,%.6f,%.6f\nspeedup,%.4f,%.4f\n", tb,
                tb2, tf, tf2, tb / tf, tb2 / tf2);

    cudaGraphExecDestroy(base);
    cudaGraphExecDestroy(lane);
    for (auto &b : bufs) {
        cudaFree(b.qw);
        cudaFree(b.kw);
        cudaFree(b.vw);
        cudaFree(b.qs);
        cudaFree(b.ks);
        cudaFree(b.vs);
    }
    cudaFree(dx);
    cudaFree(dxp);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaStreamDestroy(stream);
    return 0;
}
