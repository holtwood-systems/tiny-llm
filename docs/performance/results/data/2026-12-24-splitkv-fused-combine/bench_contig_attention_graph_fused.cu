// Continuous-KV decode attention CUDA Graph 微基准。
// 对每个 visible_len，捕获“24 次单层 attention 调用”的 graph，测 replay 时间并除以 24。
// variant 0 = 单遍 attention_decode；4/8/16 = attention_decode_splitkv 对应 split。
// 输出 CSV: visible_len,variant,median_us_per_layer,min_us_per_layer,max_abs_diff,bad_bits
#include "attention.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); \
        std::exit(1); \
    } \
} while (0)

using tiny_llm::kernels::attention_decode;
using tiny_llm::kernels::attention_decode_splitkv;
using tiny_llm::kernels::attention_decode_splitkv_fused;

namespace {

constexpr int kLayers = 24;
constexpr int kNumQHeads = 14;
constexpr int kNumKVHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kMaxVisible = 2048;
constexpr int kMaxSplits = 32;

float frand01(unsigned *state) {
    *state = *state * 1664525u + 1013904223u;
    return static_cast<float>((*state >> 8) & 0xffffff) / 16777216.0f;
}

void launch_variant(const half *q, const half *k, const half *v, half *out,
                    const int *dlen, float *partial, unsigned int *counters, int variant,
                    cudaStream_t stream, int layer = 0) {
    const size_t layer_elems = static_cast<size_t>(kMaxVisible) * kNumKVHeads * kHeadDim;
    const half  *kl = k + static_cast<size_t>(layer) * layer_elems;
    const half  *vl = v + static_cast<size_t>(layer) * layer_elems;
    if (variant == 0) {
        attention_decode(q, kl, vl, out, 0.125f, kNumQHeads, kNumKVHeads, dlen,
                         kHeadDim, stream);
    } else {
        attention_decode_splitkv_fused(q, kl, vl, out, 0.125f, kNumQHeads, kNumKVHeads, dlen,
                                       kHeadDim, partial, counters, variant, stream);
    }
}

} // namespace

int main(int argc, char **argv) {
    const char *out_path = argc > 1 ? argv[1] : "/tmp/contig_attention_graph.csv";
    const std::vector<int> visible_lens{32, 128, 448, 1024, 2048};
    const std::vector<int> variants{8};

    half *q=nullptr,*k=nullptr,*v=nullptr,*out=nullptr,*ref=nullptr;
    float *partial=nullptr;
    int *dlen=nullptr;
    CUDA_CHECK(cudaMalloc(&q, sizeof(half)*kNumQHeads*kHeadDim));
    CUDA_CHECK(cudaMalloc(&k, sizeof(half)*kLayers*kMaxVisible*kNumKVHeads*kHeadDim));
    CUDA_CHECK(cudaMalloc(&v, sizeof(half)*kLayers*kMaxVisible*kNumKVHeads*kHeadDim));
    CUDA_CHECK(cudaMalloc(&out, sizeof(half)*kNumQHeads*kHeadDim));
    CUDA_CHECK(cudaMalloc(&ref, sizeof(half)*kNumQHeads*kHeadDim));
    CUDA_CHECK(cudaMalloc(&partial, sizeof(float)*kNumQHeads*kMaxSplits*(2+kHeadDim)));
    unsigned int *counters=nullptr;
    CUDA_CHECK(cudaMalloc(&counters, sizeof(unsigned int)*kNumQHeads));
    CUDA_CHECK(cudaMemset(counters, 0, sizeof(unsigned int)*kNumQHeads));
    CUDA_CHECK(cudaMalloc(&dlen, sizeof(int)));

    std::vector<half> hq(kNumQHeads*kHeadDim), hk(static_cast<size_t>(kLayers)*kMaxVisible*kNumKVHeads*kHeadDim), hv(static_cast<size_t>(kLayers)*kMaxVisible*kNumKVHeads*kHeadDim);
    unsigned rng = 123456789u;
    for (auto &x : hq) x = __float2half(frand01(&rng)*2.0f-1.0f);
    for (auto &x : hk) x = __float2half(frand01(&rng)*2.0f-1.0f);
    for (auto &x : hv) x = __float2half(frand01(&rng)*2.0f-1.0f);
    CUDA_CHECK(cudaMemcpy(q,hq.data(),sizeof(half)*hq.size(),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(k,hk.data(),sizeof(half)*hk.size(),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v,hv.data(),sizeof(half)*hv.size(),cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    FILE *fp = std::fopen(out_path, "w");
    if (!fp) { std::fprintf(stderr, "open %s failed\n", out_path); return 2; }
    std::fprintf(fp, "visible_len,variant,median_us_per_layer,min_us_per_layer,max_abs_diff,bad_bits,post_fnv\n");

    std::vector<half> hout(kNumQHeads*kHeadDim), href(kNumQHeads*kHeadDim);
    for (int visible : visible_lens) {
        CUDA_CHECK(cudaMemcpyAsync(dlen, &visible, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // eager correctness reference: 单遍。
        launch_variant(q,k,v,ref,dlen,partial,counters,0,stream,0);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(href.data(),ref,sizeof(half)*href.size(),cudaMemcpyDeviceToHost));

        for (int variant : variants) {
            launch_variant(q,k,v,out,dlen,partial,counters,variant,stream,0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(hout.data(),out,sizeof(half)*hout.size(),cudaMemcpyDeviceToHost));
            double maxdiff = 0.0;
            int bad_bits = 0;
            for (size_t i=0;i<hout.size();++i) {
                maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(__half2float(hout[i]) - __half2float(href[i]))));
                if (std::memcmp(&hout[i], &href[i], sizeof(half)) != 0) ++bad_bits;
            }

            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int layer=0; layer<kLayers; ++layer) {
                launch_variant(q,k,v,out,dlen,partial,counters,variant,stream,layer);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            constexpr int kWarmupReplays = 10;
            constexpr int kReplaysPerRound = 50;
            constexpr int kRounds = 5;
            for (int i=0;i<kWarmupReplays;++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> samples;
            for (int round=0; round<kRounds; ++round) {
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int i=0;i<kReplaysPerRound;++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                float ms=0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                samples.push_back(ms * 1000.0f / (kReplaysPerRound * kLayers));
            }
            std::sort(samples.begin(), samples.end());
            CUDA_CHECK(cudaMemcpy(hout.data(),out,sizeof(half)*hout.size(),cudaMemcpyDeviceToHost));
            uint64_t post_fnv = 1469598103934665603ull;
            for (size_t i=0;i<hout.size();++i) {
                const unsigned char *bytes = reinterpret_cast<const unsigned char *>(&hout[i]);
                for (size_t j=0;j<sizeof(half);++j) {
                    post_fnv = (post_fnv ^ bytes[j]) * 1099511628211ull;
                }
            }
            std::fprintf(fp, "%d,%d,%.6f,%.6f,%.8g,%d,%llu\n", visible, variant,
                         samples[samples.size()/2], samples[0], maxdiff, bad_bits,
                         static_cast<unsigned long long>(post_fnv));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
    std::fclose(fp);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(stream);
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(out); cudaFree(ref); cudaFree(partial); cudaFree(counters); cudaFree(dlen);
    return 0;
}
