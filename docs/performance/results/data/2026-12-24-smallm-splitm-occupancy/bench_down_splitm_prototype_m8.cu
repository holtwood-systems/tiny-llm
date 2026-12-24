#include "w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using tiny_llm::kernels::w8a16_matmul_pairinput_permuted_residual;

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
__device__ __forceinline__ float redsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int MVAL, int WARPS_PER_COL>
__global__ void down_pair_splitm_kernel(const half *__restrict__ input_pw,
                                        const int8_t *__restrict__ weight_p,
                                        const half *__restrict__ scales_t,
                                        half *__restrict__ hidden, int M, int N, int K,
                                        int group_size) {
    const int block_warps = blockDim.x / 32;
    const int cols_per_block = block_warps / WARPS_PER_COL;
    const int warp_in_block = threadIdx.x / 32;
    const int col = blockIdx.x * cols_per_block + warp_in_block / WARPS_PER_COL;
    if (col >= N) return;
    const int row_base = (warp_in_block % WARPS_PER_COL) * MVAL;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half *srow = scales_t + (size_t)col * scale_rows;
    const int npairs = K / 256;
    for (int p = 0; p < npairs; ++p) {
        const int g0 = 2 * p, g1 = g0 + 1;
        const uint32_t wq0 = wrow[(size_t)g0 * 32 + lane];
        const uint32_t wq1 = wrow[(size_t)g1 * 32 + lane];
        const float s0 = __half2float(srow[(128 * g0) / group_size]);
        const float s1 = __half2float(srow[(128 * g1) / group_size]);
        float wf0[4], wf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = static_cast<float>(static_cast<int8_t>((wq0 >> (8 * j)) & 0xff)) * s0;
            wf1[j] = static_cast<float>(static_cast<int8_t>((wq1 >> (8 * j)) & 0xff)) * s1;
        }
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_pw + (size_t)(row_base + m) * K + 256 * p + 8 * lane;
            const uint4 xv = *reinterpret_cast<const uint4 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            const half2 x45 = *reinterpret_cast<const half2 *>(&xv.z);
            const half2 x67 = *reinterpret_cast<const half2 *>(&xv.w);
            acc[m] += __half2float(x01.x) * wf0[0];
            acc[m] += __half2float(x01.y) * wf0[1];
            acc[m] += __half2float(x23.x) * wf0[2];
            acc[m] += __half2float(x23.y) * wf0[3];
            acc[m] += __half2float(x45.x) * wf1[0];
            acc[m] += __half2float(x45.y) * wf1[1];
            acc[m] += __half2float(x67.x) * wf1[2];
            acc[m] += __half2float(x67.y) * wf1[3];
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const int row = row_base + m;
        if (row >= M) continue;
        const float sum = redsum(acc[m]);
        if (lane == 0) {
            const size_t idx = (size_t)row * N + col;
            const half projected = __float2half(sum);
            const float updated = __fadd_rn(__half2float(hidden[idx]), __half2float(projected));
            hidden[idx] = __float2half(updated);
        }
    }
}

static size_t pair_pos(size_t r) {
    return (r & ~static_cast<size_t>(255)) | ((r & 31) << 3) | (((r >> 7) & 1) << 2) | ((r >> 5) & 3);
}

int main() {
    constexpr int M = 8, N = 896, K = 4864, GS = 128, LAYERS = 24;
    const int sr = K / GS;
    std::mt19937 gen(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> wd(-127, 127);
    std::vector<half> x(M * K), xp(M * K), h0(M * N);
    for (auto &v : x) v = __float2half(dist(gen));
    for (auto &v : h0) v = __float2half(dist(gen));
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            xp[(size_t)m * K + pair_pos(k)] = x[(size_t)m * K + k];
    half *dx = nullptr, *dxp = nullptr, *dh = nullptr;
    ck(cudaMalloc(&dx, M * K * sizeof(half)), "malloc x");
    ck(cudaMalloc(&dxp, M * K * sizeof(half)), "malloc xp");
    ck(cudaMalloc(&dh, M * N * sizeof(half)), "malloc h");
    ck(cudaMemcpy(dxp, xp.data(), xp.size() * sizeof(half), cudaMemcpyHostToDevice), "copy xp");

    struct LayerBuf { int8_t *w; half *s; };
    std::vector<LayerBuf> bufs(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        auto &b = bufs[l];
        ck(cudaMalloc(&b.w, (size_t)N * K), "malloc w");
        ck(cudaMalloc(&b.s, (size_t)N * sr * sizeof(half)), "malloc s");
        if (l == 0) {
            std::vector<int8_t> w((size_t)N * K);
            std::vector<half> s((size_t)N * sr);
            for (auto &v : w) v = static_cast<int8_t>(wd(gen));
            for (auto &v : s) v = __float2half(0.005f + 0.02f * (float)(gen() % 100) / 100.0f);
            ck(cudaMemcpy(b.w, w.data(), w.size(), cudaMemcpyHostToDevice), "copy w0");
            ck(cudaMemcpy(b.s, s.data(), s.size() * sizeof(half), cudaMemcpyHostToDevice), "copy s0");
        } else {
            ck(cudaMemset(b.w, 0x11, (size_t)N * K), "memset w");
            ck(cudaMemset(b.s, 0x3c, (size_t)N * sr * sizeof(half)), "memset s");
        }
    }
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");

    // bitwise verify layer0
    ck(cudaMemcpy(dh, h0.data(), h0.size() * sizeof(half), cudaMemcpyHostToDevice), "copy h a");
    bool ok = w8a16_matmul_pairinput_permuted_residual(
        dxp, bufs[0].w, bufs[0].s, bufs[0].w, bufs[0].s, dh, M, N, K, GS, stream);
    if (!ok) { std::fprintf(stderr, "baseline rejected\n"); return 2; }
    half *dh_b = nullptr;
    ck(cudaMalloc(&dh_b, M * N * sizeof(half)), "malloc h_b");
    ck(cudaMemcpy(dh_b, h0.data(), h0.size() * sizeof(half), cudaMemcpyHostToDevice), "copy h b");
    dim3 blk4(128), grid_split2((N + 1) / 2), grid_split4(N);
    down_pair_splitm_kernel<4, 2><<<grid_split2, blk4, 0, stream>>>(
        dxp, bufs[0].w, bufs[0].s, dh_b, M, N, K, GS);
    ck(cudaGetLastError(), "split2 launch");
    ck(cudaStreamSynchronize(stream), "verify sync");
    std::vector<half> ha(M * N), hb(M * N);
    ck(cudaMemcpy(ha.data(), dh, ha.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy ha");
    ck(cudaMemcpy(hb.data(), dh_b, hb.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy hb");
    size_t bad = 0;
    for (size_t i = 0; i < ha.size(); ++i)
        if (std::memcmp(&ha[i], &hb[i], sizeof(half)) != 0) ++bad;
    std::printf("verify,split2,bad_bits,%zu\n", bad);
    // verify split4
    ck(cudaMemcpy(dh_b, h0.data(), h0.size() * sizeof(half), cudaMemcpyHostToDevice), "copy h b2");
    down_pair_splitm_kernel<2, 4><<<grid_split4, blk4, 0, stream>>>(
        dxp, bufs[0].w, bufs[0].s, dh_b, M, N, K, GS);
    ck(cudaGetLastError(), "split4 launch");
    ck(cudaStreamSynchronize(stream), "verify sync2");
    ck(cudaMemcpy(hb.data(), dh_b, hb.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy hb2");
    bad = 0;
    for (size_t i = 0; i < ha.size(); ++i)
        if (std::memcmp(&ha[i], &hb[i], sizeof(half)) != 0) ++bad;
    std::printf("verify,split4,bad_bits,%zu\n", bad);

    auto capture = [&](int variant, cudaGraphExec_t *exec_out) {
        cudaGraph_t graph;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        for (int l = 0; l < LAYERS; ++l) {
            auto &b = bufs[l];
            if (variant == 0) {
                bool launched = w8a16_matmul_pairinput_permuted_residual(
                    dxp, b.w, b.s, b.w, b.s, dh, M, N, K, GS, stream);
                if (!launched) { std::fprintf(stderr, "base capture rejected\n"); std::exit(2); }
            } else if (variant == 1) {
                down_pair_splitm_kernel<4, 2><<<grid_split2, blk4, 0, stream>>>(
                    dxp, b.w, b.s, dh_b, M, N, K, GS);
            } else if (variant == 2) {
                down_pair_splitm_kernel<2, 4><<<grid_split4, blk4, 0, stream>>>(
                    dxp, b.w, b.s, dh_b, M, N, K, GS);
            } else if (variant == 3) {
                dim3 blk8(256), grid4((N + 3) / 4);
                down_pair_splitm_kernel<4, 2><<<grid4, blk8, 0, stream>>>(
                    dxp, b.w, b.s, dh_b, M, N, K, GS);
            }
        }
        ck(cudaStreamEndCapture(stream, &graph), "end capture");
        ck(cudaGraphInstantiate(exec_out, graph, nullptr, nullptr, 0), "instantiate");
        cudaGraphDestroy(graph);
    };
    const char *names[] = {"baseline", "split2_b4", "split4_b4", "split2_b8"};
    cudaGraphExec_t execs[4] = {};
    for (int v = 0; v < 4; ++v) capture(v, &execs[v]);
    for (int i = 0; i < 3; ++i) for (int v = 0; v < 4; ++v) ck(cudaGraphLaunch(execs[v], stream), "warm");
    ck(cudaStreamSynchronize(stream), "warm sync");
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
    std::vector<float> times[4];
    for (int round = 0; round < 8; ++round) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int vi = 0; vi < 4; ++vi) {
                int v = (round % 2 == 0) ? vi : 3 - vi;
                if (round == 0 && pass == 0) continue;
                ck(cudaEventRecord(ev0, stream), "rec0");
                ck(cudaGraphLaunch(execs[v], stream), "launch");
                ck(cudaEventRecord(ev1, stream), "rec1");
                ck(cudaEventSynchronize(ev1), "sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                times[v].push_back(ms);
            }
        }
    }
    for (int v = 0; v < 4; ++v) {
        std::sort(times[v].begin(), times[v].end());
        std::printf("%s,median_ms,%.6f,min,%.6f,max,%.6f\n", names[v],
                    times[v][times[v].size() / 2], times[v].front(), times[v].back());
    }
    for (int v = 0; v < 4; ++v) cudaGraphExecDestroy(execs[v]);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (auto &b : bufs) { cudaFree(b.w); cudaFree(b.s); }
    cudaFree(dx); cudaFree(dxp); cudaFree(dh); cudaFree(dh_b);
    cudaStreamDestroy(stream);
    return 0;
}
