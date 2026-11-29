// 真实 GGUF FFI batch decode benchmark。只测量 decode tinyllm_step 墙钟；
// prefill、模型加载和序列释放不计入。输出 CSV 便于多进程 A/B 拼接。
#include "tiny_llm/ffi.h"

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kB = 8;
constexpr int kPromptLen = 448;
constexpr int kBlockSize = 16;
constexpr int kMaxBlocksPerSeq = 35;
constexpr int kWarmup = 4;
constexpr int kMeasured = 4;

struct HandleDeleter {
    void operator()(TinyLlmHandle *h) const {
        if (h) tinyllm_free(h);
    }
};
using HandlePtr = std::unique_ptr<TinyLlmHandle, HandleDeleter>;

const char *envOrEmpty(const char *name) {
    const char *v = std::getenv(name);
    return v ? v : "";
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [label] [rounds]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *label = argc > 2 ? argv[2] : "run";
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 3;
    if (rounds <= 0) {
        std::fprintf(stderr, "rounds must be positive\n");
        return 2;
    }

    char err[512] = {0};
    TinyLlmConfig cfg = {0, 0, 0, 0, 0, 0, kBlockSize, kB, 512};
    TinyLlmHandle *raw = tinyllm_load(model_path, &cfg, err, sizeof(err));
    if (!raw) {
        std::fprintf(stderr, "tinyllm_load failed: %s\n", err);
        return 2;
    }
    HandlePtr h(raw);

    int seq_blocks[kB][kMaxBlocksPerSeq];
    for (int s = 0; s < kB; ++s)
        for (int b = 0; b < kMaxBlocksPerSeq; ++b) seq_blocks[s][b] = s * kMaxBlocksPerSeq + b;

    auto prefill_all = [&]() {
        for (int s = 0; s < kB; ++s) {
            if (tinyllm_allocate_sequence(h.get(), s, kPromptLen + kWarmup + kMeasured) != 0)
                return false;
            int sid[] = {s}, sl[] = {kPromptLen}, nx = -1, st = -1;
            unsigned char pre[] = {1};
            std::vector<int> prompt(kPromptLen), pos(kPromptLen);
            for (int i = 0; i < kPromptLen; ++i) {
                prompt[i] = (i * 7 + s) % 32768;
                pos[i] = i;
            }
            int nb = kPromptLen / kBlockSize;
            if (tinyllm_step(h.get(), sid, prompt.data(), pos.data(), sl, seq_blocks[s], &nb, pre,
                             1, &nx, nullptr, 0, &st) != 0 ||
                st != TLLM_SEQ_OK)
                return false;
        }
        return true;
    };
    auto free_all = [&]() {
        for (int s = 0; s < kB; ++s) tinyllm_free_sequence(h.get(), s);
    };
    auto batch_step = [&](int step, unsigned long long *step_checksum) {
        int sids[kB], toks[kB], pos[kB], lens[kB], nbs[kB], next[kB], st[kB];
        unsigned char dec[kB];
        std::vector<int> flat;
        flat.reserve(kB * kMaxBlocksPerSeq);
        for (int s = 0; s < kB; ++s) {
            sids[s] = s;
            toks[s] = 7;
            pos[s] = kPromptLen + step;
            lens[s] = 1;
            dec[s] = 0;
            nbs[s] = (pos[s] + 1 + kBlockSize - 1) / kBlockSize;
            for (int b = 0; b < nbs[s]; ++b) flat.push_back(seq_blocks[s][b]);
            next[s] = -1;
            st[s] = -1;
        }
        const int rc = tinyllm_step(h.get(), sids, toks, pos, lens, flat.data(), nbs, dec, kB,
                                    next, nullptr, 0, st);
        if (rc != 0) return rc;
        for (int s = 0; s < kB; ++s)
            if (st[s] != TLLM_SEQ_OK) return 1000 + s;
        if (step_checksum != nullptr) {
            unsigned long long hval = 1469598103934665603ull;
            for (int s = 0; s < kB; ++s) {
                hval ^= static_cast<unsigned long long>(static_cast<unsigned int>(next[s]));
                hval *= 1099511628211ull;
            }
            *step_checksum = hval;
        }
        return 0;
    };

    std::printf("label,round,steps,total_ms,ms_per_step,checksum,batch_decode,ffi_graphs,paged_attention,splitkv\n");
    for (int round = 0; round < rounds; ++round) {
        if (!prefill_all()) {
            std::fprintf(stderr, "prefill failed round=%d\n", round);
            return 3;
        }
        for (int i = 0; i < kWarmup; ++i) {
            const int rc = batch_step(i, nullptr);
            if (rc != 0) {
                std::fprintf(stderr, "warmup step %d failed rc=%d\n", i, rc);
                return 4;
            }
        }
        cudaDeviceSynchronize();
        cudaProfilerStart();
        const auto t0 = std::chrono::steady_clock::now();
        unsigned long long checksum = 1469598103934665603ull;
        for (int i = kWarmup; i < kWarmup + kMeasured; ++i) {
            unsigned long long step_checksum = 0;
            const int rc = batch_step(i, &step_checksum);
            if (rc != 0) {
                std::fprintf(stderr, "measured step %d failed rc=%d\n", i, rc);
                return 5;
            }
            checksum ^= step_checksum + static_cast<unsigned long long>(i);
            checksum *= 1099511628211ull;
        }
        cudaDeviceSynchronize();
        cudaProfilerStop();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("%s,%d,%d,%.6f,%.6f,%llu,%s,%s,%s,%s\n", label, round, kMeasured, ms,
                    ms / kMeasured, checksum, envOrEmpty("TLLM_BATCH_DECODE"),
                    envOrEmpty("TLLM_FFI_CUDA_GRAPHS"), envOrEmpty("TLLM_PAGED_ATTENTION"),
                    envOrEmpty("TLLM_ATTN_SPLITKV"));
        free_all();
    }
    return 0;
}
