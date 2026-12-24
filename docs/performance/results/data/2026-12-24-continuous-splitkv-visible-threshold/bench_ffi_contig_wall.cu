#include "tiny_llm/ffi.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {
constexpr int kPromptLen = 448, kWarmup = 4;
struct HandleDeleter { void operator()(TinyLlmHandle *h) const { if (h) tinyllm_free(h); } };
using HandlePtr = std::unique_ptr<TinyLlmHandle, HandleDeleter>;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *model = argv[1];
    const int B = argc > 2 ? std::atoi(argv[2]) : 1;
    const int steps = argc > 3 ? std::atoi(argv[3]) : 30;
    if (B < 1 || B > 8 || steps <= 0) return 2;
    char err[512] = {0};
    TinyLlmConfig cfg = {0, 0, 0, 0, 0, 0, 16, 8, 0};
    HandlePtr h(tinyllm_load(model, &cfg, err, sizeof(err)));
    if (!h) { std::fprintf(stderr, "load failed: %s\n", err); return 2; }
    for (int s = 0; s < B; ++s) {
        if (tinyllm_allocate_sequence(h.get(), s, kPromptLen + kWarmup + steps + 2) != 0) return 3;
        int sid[] = {s}, sl[] = {kPromptLen}, nx = -1, st = -1;
        unsigned char pre[] = {1};
        std::vector<int> prompt(kPromptLen), pos(kPromptLen);
        for (int i = 0; i < kPromptLen; ++i) { prompt[i] = (i * 7 + s) % 32768; pos[i] = i; }
        if (tinyllm_step(h.get(), sid, prompt.data(), pos.data(), sl, nullptr, nullptr, pre, 1,
                         &nx, nullptr, 0, &st) != 0 || st != TLLM_SEQ_OK) return 3;
    }
    auto step_fn = [&](int step, unsigned long long *cs) {
        int sids[8], toks[8], pos[8], lens[8], next[8], st[8];
        unsigned char dec[8];
        for (int s = 0; s < B; ++s) {
            sids[s] = s; toks[s] = 7; pos[s] = kPromptLen + step; lens[s] = 1;
            dec[s] = 0; next[s] = -1; st[s] = -1;
        }
        int rc = tinyllm_step(h.get(), sids, toks, pos, lens, nullptr, nullptr, dec, B, next,
                              nullptr, 0, st);
        if (rc != 0) return rc;
        for (int s = 0; s < B; ++s) if (st[s] != TLLM_SEQ_OK) return 1000 + s;
        if (cs) {
            unsigned long long v = 1469598103934665603ull;
            for (int s = 0; s < B; ++s) { v ^= (unsigned)next[s]; v *= 1099511628211ull; }
            *cs = v;
        }
        return 0;
    };
    for (int i = 0; i < kWarmup; ++i) if (step_fn(i, nullptr) != 0) return 4;
    cudaDeviceSynchronize();
    std::printf("step,wall_ms,checksum\n");
    unsigned long long checksum = 1469598103934665603ull;
    for (int i = kWarmup; i < kWarmup + steps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        unsigned long long sc = 0;
        if (step_fn(i, &sc) != 0) return 5;
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        checksum ^= sc + (unsigned long long)i;
        checksum *= 1099511628211ull;
        std::printf("%d,%.6f,%llu\n", i - kWarmup, ms, sc);
    }
    std::printf("final_checksum,%llu\n", checksum);
    for (int s = 0; s < B; ++s) tinyllm_free_sequence(h.get(), s);
    return 0;
}
