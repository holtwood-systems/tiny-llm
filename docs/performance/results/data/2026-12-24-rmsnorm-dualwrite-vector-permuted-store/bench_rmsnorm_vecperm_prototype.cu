#include "rmsnorm.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using tiny_llm::kernels::add_rmsnorm_inplace_dualwrite;
using tiny_llm::kernels::rmsnorm_dualwrite;

static void ck(cudaError_t e, const char *w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
static __device__ __forceinline__ size_t inv_lane_pos(size_t p) {
    return (p & ~static_cast<size_t>(127)) | ((p >> 2) & 31) | ((p & 3) << 5);
}

__global__ void rmsnorm_dualwrite_vecperm_kernel(const half *__restrict__ input,
                                                   const half *__restrict__ weight,
                                                   half *__restrict__ output,
                                                   half *__restrict__ output_permuted,
                                                   int hidden_dim, float eps) {
    int row = blockIdx.x, tid = threadIdx.x, block_size = blockDim.x;
    const half *x = input + row * hidden_dim;
    half *y = output + row * hidden_dim;
    half *yp = output_permuted + row * hidden_dim;
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float val = __half2float(x[i]);
        sum_sq += val * val;
    }
    __shared__ float shared_mem[32];
    sum_sq = wsum(sum_sq);
    int lane = tid % 32, warp_id = tid / 32;
    if (lane == 0) shared_mem[warp_id] = sum_sq;
    __syncthreads();
    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = wsum(sum_sq);
    }
    __shared__ float rms_inv;
    if (tid == 0) rms_inv = rsqrtf(sum_sq / hidden_dim + eps);
    __syncthreads();
    const int ngroups = hidden_dim / 128;
    for (int g = warp_id; g < ngroups; g += num_warps) {
        half vals[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = g * 128 + lane + 32 * j;
            float val = __half2float(x[i]);
            float w = __half2float(weight[i]);
            vals[j] = __float2half(val * rms_inv * w);
            y[i] = vals[j];
        }
        uint2 packed;
        packed.x = static_cast<unsigned>(__half_as_ushort(vals[0])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[1])) << 16);
        packed.y = static_cast<unsigned>(__half_as_ushort(vals[2])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[3])) << 16);
        *reinterpret_cast<uint2 *>(yp + g * 128 + 4 * lane) = packed;
    }
}

__global__ void add_rmsnorm_inplace_dualwrite_vecperm_kernel(
    half *__restrict__ x, const half *__restrict__ add, const half *__restrict__ weight,
    half *__restrict__ output, half *__restrict__ output_permuted, int hidden_dim, float eps) {
    int row = blockIdx.x, tid = threadIdx.x, block_size = blockDim.x;
    half *data = x + row * hidden_dim;
    const half *residual = add + row * hidden_dim;
    half *y = output + row * hidden_dim;
    half *yp = output_permuted + row * hidden_dim;
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += block_size) {
        float a = __half2float(data[i]);
        float b = __half2float(residual[i]);
        half updated = __float2half(a + b);
        data[i] = updated;
        float val = __half2float(updated);
        sum_sq += val * val;
    }
    __shared__ float shared_mem[32];
    sum_sq = wsum(sum_sq);
    int lane = tid % 32, warp_id = tid / 32;
    if (lane == 0) shared_mem[warp_id] = sum_sq;
    __syncthreads();
    int num_warps = (block_size + 31) / 32;
    if (warp_id == 0) {
        sum_sq = (lane < num_warps) ? shared_mem[lane] : 0.0f;
        sum_sq = wsum(sum_sq);
    }
    __shared__ float rms_inv;
    if (tid == 0) rms_inv = rsqrtf(sum_sq / hidden_dim + eps);
    __syncthreads();
    const int ngroups = hidden_dim / 128;
    for (int g = warp_id; g < ngroups; g += num_warps) {
        half vals[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = g * 128 + lane + 32 * j;
            float val = __half2float(data[i]);
            float w = __half2float(weight[i]);
            vals[j] = __float2half(val * rms_inv * w);
            y[i] = vals[j];
        }
        uint2 packed;
        packed.x = static_cast<unsigned>(__half_as_ushort(vals[0])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[1])) << 16);
        packed.y = static_cast<unsigned>(__half_as_ushort(vals[2])) |
                   (static_cast<unsigned>(__half_as_ushort(vals[3])) << 16);
        *reinterpret_cast<uint2 *>(yp + g * 128 + 4 * lane) = packed;
    }
}

int main() {
    constexpr int B = 8, H = 896, L = 24;
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<half> hx(B * H), hw(H), hz(B * H, __float2half(0.0f));
    for (auto &v : hx) v = __float2half(dist(gen));
    for (auto &v : hw) v = __float2half(0.5f + dist(gen) * 0.2f);
    struct Bufs {
        half *x, *a, *w, *y, *yp;
        half *ax, *aa, *aw, *ay, *ayp;
    };
    std::vector<Bufs> bs(L);
    for (auto &b : bs) {
        ck(cudaMalloc(&b.x, B * H * 2), "x"); ck(cudaMalloc(&b.a, B * H * 2), "a");
        ck(cudaMalloc(&b.w, H * 2), "w"); ck(cudaMalloc(&b.y, B * H * 2), "y");
        ck(cudaMalloc(&b.yp, B * H * 2), "yp");
        ck(cudaMalloc(&b.ax, B * H * 2), "ax"); ck(cudaMalloc(&b.aa, B * H * 2), "aa");
        ck(cudaMalloc(&b.aw, H * 2), "aw"); ck(cudaMalloc(&b.ay, B * H * 2), "ay");
        ck(cudaMalloc(&b.ayp, B * H * 2), "ayp");
        ck(cudaMemcpy(b.x, hx.data(), B * H * 2, cudaMemcpyHostToDevice), "cx");
        ck(cudaMemcpy(b.a, hz.data(), B * H * 2, cudaMemcpyHostToDevice), "ca");
        ck(cudaMemcpy(b.w, hw.data(), H * 2, cudaMemcpyHostToDevice), "cw");
        ck(cudaMemcpy(b.ax, hx.data(), B * H * 2, cudaMemcpyHostToDevice), "cax");
        ck(cudaMemcpy(b.aa, hz.data(), B * H * 2, cudaMemcpyHostToDevice), "caa");
        ck(cudaMemcpy(b.aw, hw.data(), H * 2, cudaMemcpyHostToDevice), "caw");
    }
    cudaStream_t st; ck(cudaStreamCreate(&st), "st");
    const float eps = 1e-5f;
    // verify on layer0
    ck(rmsnorm_dualwrite(bs[0].x, bs[0].w, bs[0].y, bs[0].yp, B, H, eps, st) ? cudaSuccess : cudaErrorInvalidValue, "base plain");
    rmsnorm_dualwrite_vecperm_kernel<<<B, 256, 0, st>>>(bs[0].x, bs[0].w, bs[0].ay, bs[0].ayp, H, eps);
    ck(cudaGetLastError(), "new plain");
    ck(add_rmsnorm_inplace_dualwrite(bs[0].ax, bs[0].aa, bs[0].aw, bs[0].ay, bs[0].ayp, B, H, eps, st) ? cudaSuccess : cudaErrorInvalidValue, "base add");
    // need separate outputs for add baseline vs new
    half *bout = nullptr, *bperm = nullptr, *nout = nullptr, *nperm = nullptr;
    ck(cudaMalloc(&bout, B * H * 2), "bo"); ck(cudaMalloc(&bperm, B * H * 2), "bp");
    ck(cudaMalloc(&nout, B * H * 2), "no"); ck(cudaMalloc(&nperm, B * H * 2), "np");
    // reset ax for verify
    ck(cudaMemcpy(bs[0].ax, hx.data(), B * H * 2, cudaMemcpyHostToDevice), "cax2");
    ck(add_rmsnorm_inplace_dualwrite(bs[0].ax, bs[0].aa, bs[0].aw, bout, bperm, B, H, eps, st) ? cudaSuccess : cudaErrorInvalidValue, "base add2");
    ck(cudaMemcpy(bs[0].ax, hx.data(), B * H * 2, cudaMemcpyHostToDevice), "cax3");
    add_rmsnorm_inplace_dualwrite_vecperm_kernel<<<B, 256, 0, st>>>(bs[0].ax, bs[0].aa, bs[0].aw, nout, nperm, H, eps);
    ck(cudaGetLastError(), "new add");
    ck(cudaStreamSynchronize(st), "vsync");
    std::vector<half> py(B * H), pp(B * H), p2(B * H), p2p(B * H), ay(B * H), ap(B * H), a2(B * H), a2p(B * H);
    ck(cudaMemcpy(py.data(), bs[0].y, B * H * 2, cudaMemcpyDeviceToHost), "cy");
    ck(cudaMemcpy(pp.data(), bs[0].yp, B * H * 2, cudaMemcpyDeviceToHost), "cyp");
    ck(cudaMemcpy(p2.data(), bs[0].ay, B * H * 2, cudaMemcpyDeviceToHost), "cy2");
    ck(cudaMemcpy(p2p.data(), bs[0].ayp, B * H * 2, cudaMemcpyDeviceToHost), "cyp2");
    ck(cudaMemcpy(ay.data(), bout, B * H * 2, cudaMemcpyDeviceToHost), "cay");
    ck(cudaMemcpy(ap.data(), bperm, B * H * 2, cudaMemcpyDeviceToHost), "cap");
    ck(cudaMemcpy(a2.data(), nout, B * H * 2, cudaMemcpyDeviceToHost), "ca2");
    ck(cudaMemcpy(a2p.data(), nperm, B * H * 2, cudaMemcpyDeviceToHost), "ca2p");
    auto bad = [](const std::vector<half> &a, const std::vector<half> &b) {
        size_t n = 0; for (size_t i = 0; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], 2) != 0) ++n; return n;
    };
    std::printf("verify,plain_y_bad,%zu,plain_perm_bad,%zu,add_y_bad,%zu,add_perm_bad,%zu\n",
                bad(py, p2), bad(pp, p2p), bad(ay, a2), bad(ap, a2p));
    auto capture = [&](bool use_new, cudaGraphExec_t *out) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin");
        for (int l = 0; l < L; ++l) {
            auto &b = bs[l];
            if (!use_new) {
                bool ok1 = rmsnorm_dualwrite(b.x, b.w, b.y, b.yp, B, H, eps, st);
                bool ok2 = add_rmsnorm_inplace_dualwrite(b.ax, b.aa, b.aw, b.ay, b.ayp, B, H, eps, st);
                if (!ok1 || !ok2) { std::fprintf(stderr, "base rejected\n"); std::exit(2); }
            } else {
                rmsnorm_dualwrite_vecperm_kernel<<<B, 256, 0, st>>>(b.x, b.w, b.y, b.yp, H, eps);
                add_rmsnorm_inplace_dualwrite_vecperm_kernel<<<B, 256, 0, st>>>(b.ax, b.aa, b.aw, b.ay, b.ayp, H, eps);
            }
        }
        ck(cudaStreamEndCapture(st, &g), "end");
        ck(cudaGraphInstantiate(out, g, nullptr, nullptr, 0), "inst");
        cudaGraphDestroy(g);
    };
    cudaGraphExec_t base = nullptr, nw = nullptr;
    capture(false, &base); capture(true, &nw);
    for (int i = 0; i < 4; ++i) { ck(cudaGraphLaunch(base, st), "wb"); ck(cudaGraphLaunch(nw, st), "wn"); }
    ck(cudaStreamSynchronize(st), "ws");
    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
    std::vector<float> tb, tn;
    for (int round = 0; round < 8; ++round) {
        for (int pass = 0; pass < 2; ++pass) {
            bool is_base = (round % 2 == 0) ? (pass == 0) : (pass == 1);
            if (round == 0 && pass == 0) continue;
            ck(cudaEventRecord(e0, st), "r0");
            ck(cudaGraphLaunch(is_base ? base : nw, st), "l");
            ck(cudaEventRecord(e1, st), "r1");
            ck(cudaEventSynchronize(e1), "s");
            float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            (is_base ? tb : tn).push_back(ms);
        }
    }
    std::sort(tb.begin(), tb.end()); std::sort(tn.begin(), tn.end());
    std::printf("base_ms,%.6f,new_ms,%.6f,ratio,%.4f\n", tb[tb.size()/2], tn[tn.size()/2], tb[tb.size()/2]/tn[tn.size()/2]);
    std::printf("base_range,%.6f,%.6f,new_range,%.6f,%.6f\n", tb.front(), tb.back(), tn.front(), tn.back());
    cudaGraphExecDestroy(base); cudaGraphExecDestroy(nw);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (auto &b : bs) { cudaFree(b.x); cudaFree(b.a); cudaFree(b.w); cudaFree(b.y); cudaFree(b.yp); cudaFree(b.ax); cudaFree(b.aa); cudaFree(b.aw); cudaFree(b.ay); cudaFree(b.ayp); }
    cudaFree(bout); cudaFree(bperm); cudaFree(nout); cudaFree(nperm); cudaStreamDestroy(st);
    return 0;
}
