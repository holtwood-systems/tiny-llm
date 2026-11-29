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
static double bench(F &&f, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) f();
    check(cudaDeviceSynchronize(), "sync before timed loop");
    auto start = Clock::now();
    for (int i = 0; i < iters; ++i) f();
    check(cudaDeviceSynchronize(), "sync after timed loop");
    auto end = Clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count() / iters;
}

int main() {
    constexpr int hidden = 896;
    constexpr float eps = 1e-6f;
    for (int batch : {1, 4, 8, 64, 128}) {
        const int n = batch * hidden;
        half *x = nullptr, *add = nullptr, *w = nullptr, *y = nullptr;
        check(cudaMalloc(&x, n * sizeof(half)), "malloc x");
        check(cudaMalloc(&add, n * sizeof(half)), "malloc add");
        check(cudaMalloc(&w, hidden * sizeof(half)), "malloc w");
        check(cudaMalloc(&y, n * sizeof(half)), "malloc y");
        check(cudaMemset(x, 0, n * sizeof(half)), "memset x");
        check(cudaMemset(add, 0, n * sizeof(half)), "memset add");
        check(cudaMemset(w, 0, hidden * sizeof(half)), "memset w");

        auto separate = [&] {
            tiny_llm::kernels::add_inplace(x, add, n, 0);
            tiny_llm::kernels::rmsnorm(x, w, y, batch, hidden, eps, 0);
        };
        auto fused = [&] {
            tiny_llm::kernels::add_rmsnorm_inplace(x, add, w, y, batch, hidden, eps, 0);
        };

        const double separate_first = bench(separate, 20, 200);
        const double fused_first = bench(fused, 20, 200);
        const double fused_second = bench(fused, 20, 200);
        const double separate_second = bench(separate, 20, 200);
        const double separate_ms = (separate_first + separate_second) * 0.5;
        const double fused_ms = (fused_first + fused_second) * 0.5;
        std::printf("batch=%d separate=%.5f fused=%.5f speedup=%.3fx\n", batch, separate_ms,
                    fused_ms, separate_ms / fused_ms);

        cudaFree(x);
        cudaFree(add);
        cudaFree(w);
        cudaFree(y);
    }
    return 0;
}
