#include "attention.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define PROBE_CHECK(x)                                                                            \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s line %d: %s\n", #x, __LINE__,                    \
                         cudaGetErrorString(e_));                                                 \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

using tiny_llm::kernels::attention_decode;
using tiny_llm::kernels::attention_decode_paged;
using tiny_llm::kernels::attention_decode_paged_splitkv;
using tiny_llm::kernels::attention_decode_splitkv;
using tiny_llm::kernels::attention_prefill;

namespace {

float frand(unsigned *state, float scale) {
    *state = *state * 1664525u + 1013904223u;
    const float u = static_cast<float>((*state >> 8) & 0xffffffu) / 16777216.0f;
    return (u * 2.0f - 1.0f) * scale;
}

std::vector<half> random_half(size_t n, unsigned *state, float scale = 1.0f) {
    std::vector<half> out(n);
    for (auto &x : out) x = __float2half(frand(state, scale));
    return out;
}

template <typename T> T *alloc_copy(const std::vector<T> &h) {
    T *d = nullptr;
    PROBE_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    PROBE_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

void append_bytes(std::vector<unsigned char> &sink, const void *ptr, size_t bytes) {
    const auto *p = static_cast<const unsigned char *>(ptr);
    sink.insert(sink.end(), p, p + bytes);
}

void append_half_output(std::vector<unsigned char> &sink, const half *dout, size_t n) {
    std::vector<half> h(n);
    PROBE_CHECK(cudaMemcpy(h.data(), dout, n * sizeof(half), cudaMemcpyDeviceToHost));
    append_bytes(sink, h.data(), n * sizeof(half));
}

uint64_t fnv1a(const std::vector<unsigned char> &bytes) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : bytes) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

void run_decode_contiguous(std::vector<unsigned char> &sink, const half *q, const half *k,
                           const half *v, half *out, int *dlen, float *partial, int visible,
                           int splits) {
    PROBE_CHECK(cudaMemcpy(dlen, &visible, sizeof(int), cudaMemcpyHostToDevice));
    if (splits == 0) {
        attention_decode(q, k, v, out, 0.125f, 14, 2, dlen, 64, 0);
    } else {
        attention_decode_splitkv(q, k, v, out, 0.125f, 14, 2, dlen, 64, partial, splits, 0);
    }
    PROBE_CHECK(cudaDeviceSynchronize());
    append_half_output(sink, out, 14 * 64);
}

void run_decode_paged(std::vector<unsigned char> &sink, const half *q, const half *kpool,
                      const half *vpool, half *out, int *dlen, int *table, float *partial,
                      int visible, int splits, int table_len) {
    PROBE_CHECK(cudaMemcpy(dlen, &visible, sizeof(int), cudaMemcpyHostToDevice));
    if (splits == 0) {
        attention_decode_paged(q, kpool, vpool, table, out, 0.125f, 14, 2, 64, dlen, 16, 64,
                               table_len, 0);
    } else {
        attention_decode_paged_splitkv(q, kpool, vpool, table, out, 0.125f, 14, 2, 64, dlen, 16,
                                       64, table_len, partial, splits, 0);
    }
    PROBE_CHECK(cudaDeviceSynchronize());
    append_half_output(sink, out, 14 * 64);
}

} // namespace

int main(int argc, char **argv) {
    const char *out_path = argc > 1 ? argv[1] : "/tmp/attention_weight_probe.bin";
    constexpr int visible = 449;
    constexpr int hq = 14;
    constexpr int hkv = 2;
    constexpr int hd = 64;
    constexpr int max_splits = 32;

    unsigned rng = 20261224u;
    const auto hq_cpu = random_half(hq * hd, &rng);
    const auto hk_cpu = random_half(static_cast<size_t>(visible) * hkv * hd, &rng);
    const auto hv_cpu = random_half(static_cast<size_t>(visible) * hkv * hd, &rng);

    half *q = alloc_copy(hq_cpu);
    half *k = alloc_copy(hk_cpu);
    half *v = alloc_copy(hv_cpu);
    half *out = nullptr;
    PROBE_CHECK(cudaMalloc(&out, hq * hd * sizeof(half)));
    int *dlen = nullptr;
    PROBE_CHECK(cudaMalloc(&dlen, sizeof(int)));
    float *partial = nullptr;
    PROBE_CHECK(cudaMalloc(&partial, hq * max_splits * (2 + hd) * sizeof(float)));

    std::vector<int> table_cpu(64);
    for (int i = 0; i < 64; ++i) table_cpu[i] = i;
    int *table = alloc_copy(table_cpu);

    std::vector<unsigned char> bytes;
    for (int split : {0, 1, 4, 8, 16}) {
        run_decode_contiguous(bytes, q, k, v, out, dlen, partial, visible, split);
    }
    for (int split : {0, 1, 8}) {
        run_decode_paged(bytes, q, k, v, out, dlen, table, partial, visible, split, 32);
    }

    constexpr int seq = 131;
    const auto hpq = random_half(static_cast<size_t>(seq) * hq * hd, &rng);
    const auto hpk = random_half(static_cast<size_t>(seq) * hkv * hd, &rng);
    const auto hpv = random_half(static_cast<size_t>(seq) * hkv * hd, &rng);
    half *pq = alloc_copy(hpq);
    half *pk = alloc_copy(hpk);
    half *pv = alloc_copy(hpv);
    half *pout = nullptr;
    PROBE_CHECK(cudaMalloc(&pout, static_cast<size_t>(seq) * hq * hd * sizeof(half)));
    attention_prefill(pq, pk, pv, pout, 0.125f, hq, hkv, seq, hd, 0);
    PROBE_CHECK(cudaDeviceSynchronize());
    append_half_output(bytes, pout, static_cast<size_t>(seq) * hq * hd);

    std::ofstream os(out_path, std::ios::binary);
    os.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    os.close();
    std::printf("bytes=%zu fnv=%llu\n", bytes.size(),
                static_cast<unsigned long long>(fnv1a(bytes)));

    cudaFree(q);
    cudaFree(k);
    cudaFree(v);
    cudaFree(out);
    cudaFree(dlen);
    cudaFree(partial);
    cudaFree(table);
    cudaFree(pq);
    cudaFree(pk);
    cudaFree(pv);
    cudaFree(pout);
    return 0;
}
