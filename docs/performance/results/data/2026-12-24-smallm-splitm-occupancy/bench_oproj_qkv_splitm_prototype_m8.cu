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

using tiny_llm::kernels::w8a16_matmul3_same_input_laneinput_permuted;
using tiny_llm::kernels::w8a16_matmul_laneinput_permuted;

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
__device__ __forceinline__ float redsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int MVAL, int WARPS_PER_COL>
__global__ void oproj_lane_splitm_kernel(const half *__restrict__ input_p,
                                         const int8_t *__restrict__ weight_p,
                                         const half *__restrict__ scales_t,
                                         half *__restrict__ output, int M, int N, int K,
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
    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float s = __half2float(srow[(128 * g) / group_size]);
        float wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wf[j] = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_p + (size_t)(row_base + m) * K + 128 * g + 4 * lane;
            const uint2 xv = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            acc[m] += __half2float(x01.x) * wf[0];
            acc[m] += __half2float(x01.y) * wf[1];
            acc[m] += __half2float(x23.x) * wf[2];
            acc[m] += __half2float(x23.y) * wf[3];
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const int row = row_base + m;
        if (row >= M) continue;
        const float sum = redsum(acc[m]);
        if (lane == 0) output[(size_t)row * N + col] = __float2half(sum);
    }
}

struct Op { const int8_t *w; const half *s; half *out; int n; };
struct Ops3 { Op ops[3]; };

template <int MVAL, int WARPS_PER_COL>
__global__ void qkv_lane_splitm_kernel(const half *__restrict__ input_p, Ops3 ops,
                                       int total_n, int M, int K, int group_size) {
    const int block_warps = blockDim.x / 32;
    const int cols_per_block = block_warps / WARPS_PER_COL;
    const int warp_in_block = threadIdx.x / 32;
    const int flat_col = blockIdx.x * cols_per_block + warp_in_block / WARPS_PER_COL;
    if (flat_col >= total_n) return;
    const int row_base = (warp_in_block % WARPS_PER_COL) * MVAL;
    int base = 0, col = 0, out_n = 0;
    const int8_t *wp = nullptr; const half *sp = nullptr; half *out = nullptr;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int end = base + ops.ops[p].n;
        if (flat_col < end && out == nullptr) {
            col = flat_col - base; out_n = ops.ops[p].n; wp = ops.ops[p].w; sp = ops.ops[p].s; out = ops.ops[p].out;
        }
        base = end;
    }
    if (out == nullptr) return;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float acc[MVAL];
#pragma unroll
    for (int m = 0; m < MVAL; ++m) acc[m] = 0.0f;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(wp + (size_t)col * K);
    const half *srow = sp + (size_t)col * scale_rows;
    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float s = __half2float(srow[(128 * g) / group_size]);
        float wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wf[j] = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
#pragma unroll
        for (int m = 0; m < MVAL; ++m) {
            const half *xbase = input_p + (size_t)(row_base + m) * K + 128 * g + 4 * lane;
            const uint2 xv = *reinterpret_cast<const uint2 *>(xbase);
            const half2 x01 = *reinterpret_cast<const half2 *>(&xv.x);
            const half2 x23 = *reinterpret_cast<const half2 *>(&xv.y);
            acc[m] += __half2float(x01.x) * wf[0];
            acc[m] += __half2float(x01.y) * wf[1];
            acc[m] += __half2float(x23.x) * wf[2];
            acc[m] += __half2float(x23.y) * wf[3];
        }
    }
#pragma unroll
    for (int m = 0; m < MVAL; ++m) {
        const int row = row_base + m;
        if (row >= M) continue;
        const float sum = redsum(acc[m]);
        if (lane == 0) out[(size_t)row * out_n + col] = __float2half(sum);
    }
}

static size_t lane_pos(size_t r) {
    return (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
}

int main() {
    constexpr int M = 8, K = 896, GS = 128, LAYERS = 24;
    const int sr = K / GS;
    std::mt19937 gen(321);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> wd(-127, 127);
    std::vector<half> x(M * K), xp(M * K);
    for (auto &v : x) v = __float2half(dist(gen));
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) xp[(size_t)m * K + lane_pos(k)] = x[(size_t)m * K + k];
    half *dxp = nullptr;
    ck(cudaMalloc(&dxp, xp.size() * sizeof(half)), "malloc xp");
    ck(cudaMemcpy(dxp, xp.data(), xp.size() * sizeof(half), cudaMemcpyHostToDevice), "copy xp");
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");

    // ---------------- oproj ----------------
    constexpr int ON = 896;
    std::vector<int8_t *> ow(LAYERS); std::vector<half *> os(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        ck(cudaMalloc(&ow[l], (size_t)ON * K), "malloc ow");
        ck(cudaMalloc(&os[l], (size_t)ON * sr * sizeof(half)), "malloc os");
        if (l == 0) {
            std::vector<int8_t> w((size_t)ON * K); std::vector<half> s((size_t)ON * sr);
            for (auto &v : w) v = static_cast<int8_t>(wd(gen));
            for (auto &v : s) v = __float2half(0.005f + 0.02f * (float)(gen() % 100) / 100.0f);
            ck(cudaMemcpy(ow[l], w.data(), w.size(), cudaMemcpyHostToDevice), "copy ow0");
            ck(cudaMemcpy(os[l], s.data(), s.size() * sizeof(half), cudaMemcpyHostToDevice), "copy os0");
        } else {
            ck(cudaMemset(ow[l], 0x11, (size_t)ON * K), "memset ow");
            ck(cudaMemset(os[l], 0x3c, (size_t)ON * sr * sizeof(half)), "memset os");
        }
    }
    half *oa = nullptr, *ob = nullptr;
    ck(cudaMalloc(&oa, M * ON * sizeof(half)), "malloc oa");
    ck(cudaMalloc(&ob, M * ON * sizeof(half)), "malloc ob");
    if (!w8a16_matmul_laneinput_permuted(dxp, ow[0], os[0], ow[0], os[0], oa, M, ON, K, GS, stream)) {
        std::fprintf(stderr, "oproj baseline rejected\n"); return 2;
    }
    dim3 blk(128);
    oproj_lane_splitm_kernel<4, 2><<<(ON + 1) / 2, blk, 0, stream>>>(dxp, ow[0], os[0], ob, M, ON, K, GS);
    ck(cudaGetLastError(), "oproj split launch");
    ck(cudaStreamSynchronize(stream), "oproj verify sync");
    std::vector<half> ha(M * ON), hb(M * ON);
    ck(cudaMemcpy(ha.data(), oa, ha.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy oa");
    ck(cudaMemcpy(hb.data(), ob, hb.size() * sizeof(half), cudaMemcpyDeviceToHost), "copy ob");
    size_t bad = 0; for (size_t i = 0; i < ha.size(); ++i) if (std::memcmp(&ha[i], &hb[i], 2) != 0) ++bad;
    std::printf("verify,oproj_split2,bad_bits,%zu\n", bad);

    auto cap_oproj = [&](bool split, cudaGraphExec_t *exec_out) {
        cudaGraph_t graph;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin cap");
        for (int l = 0; l < LAYERS; ++l) {
            if (split) {
                oproj_lane_splitm_kernel<4, 2><<<(ON + 1) / 2, blk, 0, stream>>>(
                    dxp, ow[l], os[l], ob, M, ON, K, GS);
            } else {
                if (!w8a16_matmul_laneinput_permuted(dxp, ow[l], os[l], ow[l], os[l], oa, M, ON, K, GS, stream)) {
                    std::fprintf(stderr, "oproj cap rejected\n"); std::exit(2);
                }
            }
        }
        ck(cudaStreamEndCapture(stream, &graph), "end cap");
        ck(cudaGraphInstantiate(exec_out, graph, nullptr, nullptr, 0), "inst");
        cudaGraphDestroy(graph);
    };
    cudaGraphExec_t obase = nullptr, osplit = nullptr;
    cap_oproj(false, &obase); cap_oproj(true, &osplit);
    for (int i = 0; i < 3; ++i) { ck(cudaGraphLaunch(obase, stream), "warm ob"); ck(cudaGraphLaunch(osplit, stream), "warm os"); }
    ck(cudaStreamSynchronize(stream), "warm os sync");
    std::vector<float> tb, tp;
    for (int round = 0; round < 8; ++round) {
        for (int pass = 0; pass < 2; ++pass) {
            bool base = (round % 2 == 0) ? (pass == 0) : (pass == 1);
            if (round == 0 && pass == 0) continue;
            ck(cudaEventRecord(ev0, stream), "r0");
            ck(cudaGraphLaunch(base ? obase : osplit, stream), "l");
            ck(cudaEventRecord(ev1, stream), "r1");
            ck(cudaEventSynchronize(ev1), "s");
            float ms = 0; ck(cudaEventElapsedTime(&ms, ev0, ev1), "e");
            (base ? tb : tp).push_back(ms);
        }
    }
    std::sort(tb.begin(), tb.end()); std::sort(tp.begin(), tp.end());
    std::printf("oproj,lane_ms,%.6f,split2_ms,%.6f,ratio,%.4f\n", tb[tb.size()/2], tp[tp.size()/2], tb[tb.size()/2]/tp[tp.size()/2]);
    cudaGraphExecDestroy(obase); cudaGraphExecDestroy(osplit);

    // ---------------- qkv ----------------
    const int qn = 896, kn = 128, vn = 128, total_n = qn + kn + vn;
    std::vector<int8_t *> qw(LAYERS), kw(LAYERS), vw(LAYERS);
    std::vector<half *> qs(LAYERS), ks(LAYERS), vs(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        ck(cudaMalloc(&qw[l], (size_t)qn * K), "qw"); ck(cudaMalloc(&kw[l], (size_t)kn * K), "kw"); ck(cudaMalloc(&vw[l], (size_t)vn * K), "vw");
        ck(cudaMalloc(&qs[l], (size_t)qn * sr * 2), "qs"); ck(cudaMalloc(&ks[l], (size_t)kn * sr * 2), "ks"); ck(cudaMalloc(&vs[l], (size_t)vn * sr * 2), "vs");
        if (l == 0) {
            for (auto *ptr : {qw[l], kw[l], vw[l]}) {
                size_t bytes = (ptr == qw[l]) ? (size_t)qn * K : (ptr == kw[l] ? (size_t)kn * K : (size_t)vn * K);
                std::vector<int8_t> w(bytes); for (auto &v : w) v = static_cast<int8_t>(wd(gen));
                ck(cudaMemcpy(ptr, w.data(), w.size(), cudaMemcpyHostToDevice), "copy qkv w");
            }
            for (auto *ptr : {qs[l], ks[l], vs[l]}) {
                size_t n = (ptr == qs[l]) ? (size_t)qn * sr : (ptr == ks[l] ? (size_t)kn * sr : (size_t)vn * sr);
                std::vector<half> s(n); for (auto &v : s) v = __float2half(0.005f + 0.02f * (float)(gen() % 100) / 100.0f);
                ck(cudaMemcpy(ptr, s.data(), s.size() * 2, cudaMemcpyHostToDevice), "copy qkv s");
            }
        } else {
            ck(cudaMemset(qw[l], 0x11, (size_t)qn * K), "mq"); ck(cudaMemset(kw[l], 0x23, (size_t)kn * K), "mk"); ck(cudaMemset(vw[l], 0x31, (size_t)vn * K), "mv");
            ck(cudaMemset(qs[l], 0x3c, (size_t)qn * sr * 2), "mqs"); ck(cudaMemset(ks[l], 0x3c, (size_t)kn * sr * 2), "mks"); ck(cudaMemset(vs[l], 0x3c, (size_t)vn * sr * 2), "mvs");
        }
    }
    half *q0a = nullptr, *k0a = nullptr, *v0a = nullptr, *q0b = nullptr, *k0b = nullptr, *v0b = nullptr;
    ck(cudaMalloc(&q0a, M * qn * 2), "q0a"); ck(cudaMalloc(&k0a, M * kn * 2), "k0a"); ck(cudaMalloc(&v0a, M * vn * 2), "v0a");
    ck(cudaMalloc(&q0b, M * qn * 2), "q0b"); ck(cudaMalloc(&k0b, M * kn * 2), "k0b"); ck(cudaMalloc(&v0b, M * vn * 2), "v0b");
    if (!w8a16_matmul3_same_input_laneinput_permuted(dxp, qw[0], qs[0], q0a, qn, kw[0], ks[0], k0a, kn, vw[0], vs[0], v0a, vn, M, K, GS, stream)) {
        std::fprintf(stderr, "qkv baseline rejected\n"); return 2;
    }
    Ops3 ops0{{ {qw[0], qs[0], q0b, qn}, {kw[0], ks[0], k0b, kn}, {vw[0], vs[0], v0b, vn} }};
    qkv_lane_splitm_kernel<4, 2><<<(total_n + 1) / 2, blk, 0, stream>>>(dxp, ops0, total_n, M, K, GS);
    ck(cudaGetLastError(), "qkv split launch");
    ck(cudaStreamSynchronize(stream), "qkv verify sync");
    auto check_bad = [&](half *a, half *b, size_t n) {
        std::vector<half> xa(n), xb(n);
        ck(cudaMemcpy(xa.data(), a, n * 2, cudaMemcpyDeviceToHost), "ca");
        ck(cudaMemcpy(xb.data(), b, n * 2, cudaMemcpyDeviceToHost), "cb");
        size_t bad = 0; for (size_t i = 0; i < n; ++i) if (std::memcmp(&xa[i], &xb[i], 2) != 0) ++bad;
        return bad;
    };
    std::printf("verify,qkv_split2,bad_q,%zu,bad_k,%zu,bad_v,%zu\n",
                check_bad(q0a, q0b, M * qn), check_bad(k0a, k0b, M * kn), check_bad(v0a, v0b, M * vn));

    auto cap_qkv = [&](bool split, cudaGraphExec_t *exec_out) {
        cudaGraph_t graph;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin cap q");
        for (int l = 0; l < LAYERS; ++l) {
            if (split) {
                Ops3 ops{{ {qw[l], qs[l], q0b, qn}, {kw[l], ks[l], k0b, kn}, {vw[l], vs[l], v0b, vn} }};
                qkv_lane_splitm_kernel<4, 2><<<(total_n + 1) / 2, blk, 0, stream>>>(dxp, ops, total_n, M, K, GS);
            } else {
                if (!w8a16_matmul3_same_input_laneinput_permuted(dxp, qw[l], qs[l], q0a, qn, kw[l], ks[l], k0a, kn, vw[l], vs[l], v0a, vn, M, K, GS, stream)) {
                    std::fprintf(stderr, "qkv cap rejected\n"); std::exit(2);
                }
            }
        }
        ck(cudaStreamEndCapture(stream, &graph), "end cap q");
        ck(cudaGraphInstantiate(exec_out, graph, nullptr, nullptr, 0), "inst q");
        cudaGraphDestroy(graph);
    };
    cudaGraphExec_t qbase = nullptr, qsplit = nullptr;
    cap_qkv(false, &qbase); cap_qkv(true, &qsplit);
    for (int i = 0; i < 3; ++i) { ck(cudaGraphLaunch(qbase, stream), "warm qb"); ck(cudaGraphLaunch(qsplit, stream), "warm qs"); }
    ck(cudaStreamSynchronize(stream), "warm q sync");
    tb.clear(); tp.clear();
    for (int round = 0; round < 8; ++round) {
        for (int pass = 0; pass < 2; ++pass) {
            bool base = (round % 2 == 0) ? (pass == 0) : (pass == 1);
            if (round == 0 && pass == 0) continue;
            ck(cudaEventRecord(ev0, stream), "r0");
            ck(cudaGraphLaunch(base ? qbase : qsplit, stream), "l");
            ck(cudaEventRecord(ev1, stream), "r1");
            ck(cudaEventSynchronize(ev1), "s");
            float ms = 0; ck(cudaEventElapsedTime(&ms, ev0, ev1), "e");
            (base ? tb : tp).push_back(ms);
        }
    }
    std::sort(tb.begin(), tb.end()); std::sort(tp.begin(), tp.end());
    std::printf("qkv,lane_ms,%.6f,split2_ms,%.6f,ratio,%.4f\n", tb[tb.size()/2], tp[tp.size()/2], tb[tb.size()/2]/tp[tp.size()/2]);
    cudaGraphExecDestroy(qbase); cudaGraphExecDestroy(qsplit);
    for (int l = 0; l < LAYERS; ++l) { cudaFree(ow[l]); cudaFree(os[l]); cudaFree(qw[l]); cudaFree(kw[l]); cudaFree(vw[l]); cudaFree(qs[l]); cudaFree(ks[l]); cudaFree(vs[l]); }
    cudaFree(oa); cudaFree(ob); cudaFree(q0a); cudaFree(k0a); cudaFree(v0a); cudaFree(q0b); cudaFree(k0b); cudaFree(v0b);
    cudaFree(dxp); cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(stream);
    return 0;
}
