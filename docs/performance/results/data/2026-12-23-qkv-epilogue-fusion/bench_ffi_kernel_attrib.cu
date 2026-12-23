// CUPTI kernel 归因 harness：真实 GGUF FFI decode，逐 step 采集 kernel 记录。
// 用法: bench_ffi_kernel_attrib MODEL.gguf OUT.csv [B] [steps]
// B ∈ {1,2,4,8}；graph on/off 由 TLLM_FFI_CUDA_GRAPHS 在 load 时决定。
// 输出 CSV 列: step,kernel,grid_x,block_x,start_ns,end_ns,dur_ns
// stdout 输出每 step 墙钟与 checksum canary。
#include "tiny_llm/ffi.h"

#include <cuda_runtime.h>
#include <cupti.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define CUPTI_CALL(call) do { \
    CUptiResult r_ = (call); \
    if (r_ != CUPTI_SUCCESS) { \
        const char *s_ = nullptr; cuptiGetResultString(r_, &s_); \
        std::fprintf(stderr, "CUPTI error %d line %d: %s\n", r_, __LINE__, s_ ? s_ : "?"); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int kPromptLen = 448;
constexpr int kBlockSize = 16;
constexpr int kMaxBlocksPerSeq = 35;
constexpr int kWarmup = 4;

struct HandleDeleter {
    void operator()(TinyLlmHandle *h) const { if (h) tinyllm_free(h); }
};
using HandlePtr = std::unique_ptr<TinyLlmHandle, HandleDeleter>;

struct KernelRec {
    std::string name;
    unsigned long long start, end;
    int grid_x, block_x;
};
std::vector<KernelRec> g_recs;

void CUPTIAPI bufferRequested(uint8_t **buffer, size_t *size, size_t *maxNumRecords) {
    *size = 4 << 20;
    *buffer = (uint8_t *)malloc(*size);
    *maxNumRecords = 0;
}

void CUPTIAPI bufferCompleted(CUcontext, uint32_t, uint8_t *buffer, size_t, size_t validSize) {
    CUpti_Activity *record = nullptr;
    while (validSize > 0 && cuptiActivityGetNextRecord(buffer, validSize, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            auto *k = reinterpret_cast<CUpti_ActivityKernel4 *>(record);
            g_recs.push_back({k->name, k->start, k->end, (int)k->gridX, (int)k->blockX});
        }
    }
    free(buffer);
}

const char *envOrEmpty(const char *name) {
    const char *v = std::getenv(name);
    return v ? v : "";
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf OUT.csv [B] [steps]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *out_csv = argv[2];
    const int B = argc > 3 ? std::atoi(argv[3]) : 8;
    const int kMeasured = argc > 4 ? std::atoi(argv[4]) : 6;
    if (B < 1 || B > 8 || kMeasured <= 0) {
        std::fprintf(stderr, "B must be 1..8, steps positive\n");
        return 2;
    }

    char err[512] = {0};
    TinyLlmConfig cfg = {0, 0, 0, 0, 0, 0, kBlockSize, 8, 512};
    TinyLlmHandle *raw = tinyllm_load(model_path, &cfg, err, sizeof(err));
    if (!raw) {
        std::fprintf(stderr, "tinyllm_load failed: %s\n", err);
        return 2;
    }
    HandlePtr h(raw);

    int seq_blocks[8][kMaxBlocksPerSeq];
    for (int s = 0; s < 8; ++s)
        for (int b = 0; b < kMaxBlocksPerSeq; ++b) seq_blocks[s][b] = s * kMaxBlocksPerSeq + b;

    // prefill B 条序列
    for (int s = 0; s < B; ++s) {
        if (tinyllm_allocate_sequence(h.get(), s, kPromptLen + kWarmup + kMeasured + 2) != 0) {
            std::fprintf(stderr, "allocate failed seq=%d\n", s);
            return 3;
        }
        int sid[] = {s}, sl[] = {kPromptLen}, nx = -1, st = -1;
        unsigned char pre[] = {1};
        std::vector<int> prompt(kPromptLen), pos(kPromptLen);
        for (int i = 0; i < kPromptLen; ++i) {
            prompt[i] = (i * 7 + s) % 32768;
            pos[i] = i;
        }
        int nb = kPromptLen / kBlockSize;
        if (tinyllm_step(h.get(), sid, prompt.data(), pos.data(), sl, seq_blocks[s], &nb, pre,
                         1, &nx, nullptr, 0, &st) != 0 || st != TLLM_SEQ_OK) {
            std::fprintf(stderr, "prefill failed seq=%d\n", s);
            return 3;
        }
    }

    auto batch_step = [&](int step, unsigned long long *step_checksum) {
        int sids[8], toks[8], pos[8], lens[8], nbs[8], next[8], st[8];
        unsigned char dec[8];
        std::vector<int> flat;
        flat.reserve(8 * kMaxBlocksPerSeq);
        for (int s = 0; s < B; ++s) {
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
        const int rc = tinyllm_step(h.get(), sids, toks, pos, lens, flat.data(), nbs, dec, B,
                                    next, nullptr, 0, st);
        if (rc != 0) return rc;
        for (int s = 0; s < B; ++s)
            if (st[s] != TLLM_SEQ_OK) return 1000 + s;
        if (step_checksum != nullptr) {
            unsigned long long hval = 1469598103934665603ull;
            for (int s = 0; s < B; ++s) {
                hval ^= static_cast<unsigned long long>(static_cast<unsigned int>(next[s]));
                hval *= 1099511628211ull;
            }
            *step_checksum = hval;
        }
        return 0;
    };

    // warmup（不开 tracing，同时触发 graph capture）
    for (int i = 0; i < kWarmup; ++i) {
        const int rc = batch_step(i, nullptr);
        if (rc != 0) {
            std::fprintf(stderr, "warmup step %d failed rc=%d\n", i, rc);
            return 4;
        }
    }
    cudaDeviceSynchronize();

    CUPTI_CALL(cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted));
    CUPTI_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL));

    FILE *out = std::fopen(out_csv, "w");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", out_csv);
        return 2;
    }
    std::fprintf(out, "step,kernel,grid_x,block_x,start_ns,end_ns,dur_ns\n");
    std::printf("step,wall_ms,kernels,checksum,ffi_graphs,batch_decode\n");

    unsigned long long checksum = 1469598103934665603ull;
    for (int i = kWarmup; i < kWarmup + kMeasured; ++i) {
        g_recs.clear();
        const auto t0 = std::chrono::steady_clock::now();
        unsigned long long step_checksum = 0;
        const int rc = batch_step(i, &step_checksum);
        if (rc != 0) {
            std::fprintf(stderr, "measured step %d failed rc=%d\n", i, rc);
            return 5;
        }
        cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        CUPTI_CALL(cuptiActivityFlushAll(0));
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        for (const auto &k : g_recs) {
            std::fprintf(out, "%d,\"%s\",%d,%d,%llu,%llu,%llu\n", i - kWarmup, k.name.c_str(),
                         k.grid_x, k.block_x, k.start, k.end,
                         (unsigned long long)(k.end - k.start));
        }
        checksum ^= step_checksum + static_cast<unsigned long long>(i);
        checksum *= 1099511628211ull;
        std::printf("%d,%.6f,%zu,%llu,%s,%s\n", i - kWarmup, ms, g_recs.size(), step_checksum,
                    envOrEmpty("TLLM_FFI_CUDA_GRAPHS"), envOrEmpty("TLLM_BATCH_DECODE"));
    }
    std::fclose(out);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_KERNEL);
    std::printf("final_checksum,%llu\n", checksum);
    for (int s = 0; s < B; ++s) tinyllm_free_sequence(h.get(), s);
    return 0;
}
