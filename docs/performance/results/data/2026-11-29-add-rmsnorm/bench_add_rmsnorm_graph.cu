#include "elementwise.cuh"
#include "rmsnorm.cuh"

#include <chrono>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using Clock = std::chrono::steady_clock;

static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

template <typename F>
static double bench_graph(F &&body, cudaStream_t stream, int warmup, int iters) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
    body();
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    for (int i = 0; i < warmup; ++i) check(cudaGraphLaunch(exec, stream), "warmup launch");
    check(cudaStreamSynchronize(stream), "sync before");
    auto start = Clock::now();
    for (int i = 0; i < iters; ++i) check(cudaGraphLaunch(exec, stream), "timed launch");
    check(cudaStreamSynchronize(stream), "sync after");
    auto end = Clock::now();
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return std::chrono::duration<double, std::milli>(end - start).count() / iters;
}

int main() {
    constexpr int hidden = 896;
    constexpr int batch = 1;
    constexpr int layers = 24;
    constexpr float eps = 1e-6f;
    const int n = batch * hidden;
    half *x = nullptr, *add = nullptr, *w = nullptr, *y = nullptr;
    check(cudaMalloc(&x, n * sizeof(half)), "malloc x");
    check(cudaMalloc(&add, n * sizeof(half)), "malloc add");
    check(cudaMalloc(&w, hidden * sizeof(half)), "malloc w");
    check(cudaMalloc(&y, n * sizeof(half)), "malloc y");
    check(cudaMemset(x, 0, n * sizeof(half)), "memset x");
    check(cudaMemset(add, 0, n * sizeof(half)), "memset add");
    check(cudaMemset(w, 0, hidden * sizeof(half)), "memset w");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "stream");

    auto separate24 = [&] {
        for (int i = 0; i < layers; ++i) {
            tiny_llm::kernels::add_inplace(x, add, n, stream);
            tiny_llm::kernels::rmsnorm(x, w, y, batch, hidden, eps, stream);
        }
    };
    auto fused24 = [&] {
        for (int i = 0; i < layers; ++i) {
            tiny_llm::kernels::add_rmsnorm_inplace(x, add, w, y, batch, hidden, eps, stream);
        }
    };

    const double separate_a = bench_graph(separate24, stream, 20, 200);
    const double fused_a = bench_graph(fused24, stream, 20, 200);
    const double fused_b = bench_graph(fused24, stream, 20, 200);
    const double separate_b = bench_graph(separate24, stream, 20, 200);
    const double separate_ms = (separate_a + separate_b) * 0.5;
    const double fused_ms = (fused_a + fused_b) * 0.5;
    std::printf("graph24 separate=%.5f fused=%.5f speedup=%.3fx saving_per_layer_us=%.3f\n",
                separate_ms, fused_ms, separate_ms / fused_ms,
                (separate_ms - fused_ms) * 1000.0 / layers);

    cudaStreamDestroy(stream);
    cudaFree(x);
    cudaFree(add);
    cudaFree(w);
    cudaFree(y);
    return 0;
}
