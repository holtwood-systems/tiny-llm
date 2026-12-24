// 分页 scalar-row production wall harness：真实 GGUF FFI strategy 1 batch decode，
// 使用默认 CUDA Graph 路径，逐 step 测量 wall 与 checksum。用法:
// bench_ffi_paged_batch_wall MODEL.gguf [B] [steps]
// B 固定为 1，强制走 scalar/row-wise paged 路径。输出 CSV 列: step,wall_ms,checksum。
#include "tiny_llm/ffi.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kBlockSize = 16;
constexpr int kWarmup = 4;

struct HandleDeleter {
    void operator()(TinyLlmHandle *h) const { if (h) tinyllm_free(h); }
};
using HandlePtr = std::unique_ptr<TinyLlmHandle, HandleDeleter>;

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [B] [steps] [prompt_len]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const int B = argc > 2 ? std::atoi(argv[2]) : 8;
    const int kMeasured = argc > 3 ? std::atoi(argv[3]) : 30;
    const int prompt_len = argc > 4 ? std::atoi(argv[4]) : 448;
    if (B != 1 || kMeasured <= 0 || prompt_len <= 0) {
        std::fprintf(stderr, "B must be 1 for scalar-row measurement; steps/prompt positive\n");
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

    // 每行使用互不重叠的静态块表。decode 可见长度随 step 增长，
    // 给每行 64 块（8×64 等于 max_num_blocks=512）避免测量后期块表不足。
    constexpr int kBlocksPerRow = 64;
    constexpr int kVisibleBlocks = 64;
    int block_tables[8 * kBlocksPerRow] = {0};
    int num_blocks[8] = {0};
    for (int s = 0; s < B; ++s) {
        num_blocks[s] = kVisibleBlocks;
        for (int b = 0; b < kBlocksPerRow; ++b) {
            block_tables[s * kBlocksPerRow + b] = s * kBlocksPerRow + b;
        }
    }

    // prefill B 条序列（一次混合 batch；分页 prefill 行内部仍逐序列执行）
    {
        int  sids[8], sl[8], nx[8], st[8];
        unsigned char pre[8];
        std::vector<int> prompt(static_cast<size_t>(B) * prompt_len);
        std::vector<int> pos(static_cast<size_t>(B) * prompt_len);
        for (int s = 0; s < B; ++s) {
            if (tinyllm_allocate_sequence(h.get(), s, prompt_len + kWarmup + kMeasured + 2) != 0) {
                std::fprintf(stderr, "allocate failed seq=%d\n", s);
                return 3;
            }
            sids[s] = s;
            sl[s] = prompt_len;
            nx[s] = -1;
            st[s] = -1;
            pre[s] = 1;
            for (int i = 0; i < prompt_len; ++i) {
                prompt[static_cast<size_t>(s) * prompt_len + i] = (i * 7 + s) % 32768;
                pos[static_cast<size_t>(s) * prompt_len + i] = i;
            }
        }
        if (tinyllm_step(h.get(), sids, prompt.data(), pos.data(), sl, block_tables, num_blocks,
                         pre, B, nx, nullptr, 0, st) != 0) {
            std::fprintf(stderr, "prefill batch call failed\n");
            return 3;
        }
        for (int s = 0; s < B; ++s) {
            if (st[s] != TLLM_SEQ_OK) {
                std::fprintf(stderr, "prefill failed seq=%d st=%d\n", s, st[s]);
                return 3;
            }
        }
    }

    auto batch_step = [&](int step, unsigned long long *step_checksum) {
        int sids[8], toks[8], pos[8], lens[8], next[8], st[8];
        unsigned char dec[8];
        for (int s = 0; s < B; ++s) {
            sids[s] = s;
            toks[s] = 7;
            pos[s] = prompt_len + step;
            lens[s] = 1;
            dec[s] = 0;
            next[s] = -1;
            st[s] = -1;
        }
        const int rc = tinyllm_step(h.get(), sids, toks, pos, lens, block_tables, num_blocks, dec,
                                    B, next, nullptr, 0, st);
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

    std::printf("step,wall_ms,checksum\n");

    unsigned long long checksum = 1469598103934665603ull;
    for (int i = kWarmup; i < kWarmup + kMeasured; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        unsigned long long step_checksum = 0;
        const int rc = batch_step(i, &step_checksum);
        if (rc != 0) {
            std::fprintf(stderr, "measured step %d failed rc=%d\n", i, rc);
            return 5;
        }
        cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        checksum ^= step_checksum + static_cast<unsigned long long>(i);
        checksum *= 1099511628211ull;
        std::printf("%d,%.6f,%llu\n", i - kWarmup, ms, step_checksum);
    }
    std::printf("final_checksum,%llu\n", checksum);
    for (int s = 0; s < B; ++s) tinyllm_free_sequence(h.get(), s);
    return 0;
}
