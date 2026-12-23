// MLP-deepening probe for w8a16 GEMV kernels (bitwise-safe load pipelining).
// Hypothesis: per-lane accumulation order preserved => bitwise identical,
// while multiple group-loads in flight raise memory-level parallelism.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "cuda error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// ---- current production kernel (verbatim logic) ----
__global__ void m1_perm_base(const half *__restrict__ input,
                             const int8_t *__restrict__ weight_p,
                             const half *__restrict__ scales_t,
                             half *__restrict__ output, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float sum = 0.0f;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half *srow = scales_t + (size_t)col * scale_rows;
    const int ngroups = K / 128;
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float s = __half2float(srow[(128 * g) / group_size]);
        const int k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            sum += __half2float(input[k0 + 32 * j]) * w;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) output[col] = __float2half(sum);
}

// ---- pipelined variant: P group-loads in flight, same per-lane accumulation order ----
template <int P>
__global__ void m1_perm_pipe(const half *__restrict__ input,
                             const int8_t *__restrict__ weight_p,
                             const half *__restrict__ scales_t,
                             half *__restrict__ output, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float sum = 0.0f;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half *srow = scales_t + (size_t)col * scale_rows;
    const int ngroups = K / 128;

    uint32_t wbuf[P];
    float    sbuf[P];
    // prologue: issue first P group loads (weights and scales)
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if (p < ngroups) {
            wbuf[p] = wrow[(size_t)p * 32 + lane];
            sbuf[p] = __half2float(srow[(128 * p) / group_size]);
        }
    }
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wbuf[g % P];
        const float    s  = sbuf[g % P];
        // prefetch group g+P into the slot we just consumed-free (after use below)
        const int k0 = lane + 128 * g;
        // consume in the exact original order
        float acc_part[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            acc_part[j] = __half2float(input[k0 + 32 * j]) * w;
        }
        // issue next load BEFORE accumulating (more overlap), same slot
        const int gn = g + P;
        if (gn < ngroups) {
            wbuf[g % P] = wrow[(size_t)gn * 32 + lane];
            sbuf[g % P] = __half2float(srow[(128 * gn) / group_size]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sum += acc_part[j];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) output[col] = __float2half(sum);
}


// ---- V1: pragma-unroll the outer loop ----
template <int U>
__global__ void m1_perm_unroll(const half *__restrict__ input,
                               const int8_t *__restrict__ weight_p,
                               const half *__restrict__ scales_t,
                               half *__restrict__ output, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float sum = 0.0f;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half *srow = scales_t + (size_t)col * scale_rows;
    const int ngroups = K / 128;
#pragma unroll
    for (int g = 0; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float s = __half2float(srow[(128 * g) / group_size]);
        const int k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            sum += __half2float(input[k0 + 32 * j]) * w;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) output[col] = __float2half(sum);
}

// ---- V2: named-register chunk pipeline, 4 groups per chunk, same accumulation order ----
__global__ void m1_perm_chunk4(const half *__restrict__ input,
                               const int8_t *__restrict__ weight_p,
                               const half *__restrict__ scales_t,
                               half *__restrict__ output, int N, int K, int group_size) {
    const int warps_per_block = blockDim.x / 32;
    const int col = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (col >= N) return;
    const int lane = threadIdx.x & 31;
    const int scale_rows = (K + group_size - 1) / group_size;
    float sum = 0.0f;
    const uint32_t *wrow = reinterpret_cast<const uint32_t *>(weight_p + (size_t)col * K);
    const half *srow = scales_t + (size_t)col * scale_rows;
    const int ngroups = K / 128;
    int g = 0;
    for (; g + 4 <= ngroups; g += 4) {
        // named registers: issue 4 independent weight+scale loads
        const uint32_t w0 = wrow[(size_t)(g + 0) * 32 + lane];
        const uint32_t w1 = wrow[(size_t)(g + 1) * 32 + lane];
        const uint32_t w2 = wrow[(size_t)(g + 2) * 32 + lane];
        const uint32_t w3 = wrow[(size_t)(g + 3) * 32 + lane];
        const float s0 = __half2float(srow[(128 * (g + 0)) / group_size]);
        const float s1 = __half2float(srow[(128 * (g + 1)) / group_size]);
        const float s2 = __half2float(srow[(128 * (g + 2)) / group_size]);
        const float s3 = __half2float(srow[(128 * (g + 3)) / group_size]);
        // consume in the exact original per-lane order: g ascending, j ascending
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t wq = u == 0 ? w0 : u == 1 ? w1 : u == 2 ? w2 : w3;
            const float    s  = u == 0 ? s0 : u == 1 ? s1 : u == 2 ? s2 : s3;
            const int k0 = lane + 128 * (g + u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
                sum += __half2float(input[k0 + 32 * j]) * w;
            }
        }
    }
    for (; g < ngroups; ++g) {
        const uint32_t wq = wrow[(size_t)g * 32 + lane];
        const float s = __half2float(srow[(128 * g) / group_size]);
        const int k0 = lane + 128 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = static_cast<float>(static_cast<int8_t>((wq >> (8 * j)) & 0xff)) * s;
            sum += __half2float(input[k0 + 32 * j]) * w;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) output[col] = __float2half(sum);
}

// ---------------- harness ----------------
struct Shape { int N, K, gs; const char *name; };

template <typename KernT>
float time_kernel(KernT kern, dim3 grid, dim3 block, const half *in, const int8_t *w,
                  const half *sc, half *out, int N, int K, int gs, size_t wstride,
                  size_t sstride, int copies, int iters) {
    cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    // warmup
    for (int i = 0; i < 8; ++i)
        kern<<<grid, block>>>(in, w + (size_t)(i % copies) * wstride, sc + (size_t)(i % copies) * sstride, out, N, K, gs);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        kern<<<grid, block>>>(in, w + (size_t)(i % copies) * wstride, sc + (size_t)(i % copies) * sstride, out, N, K, gs);
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms; CK(cudaEventElapsedTime(&ms, ev0, ev1));
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return ms / iters;
}

int main() {
    Shape shapes[] = {
        {896, 4864, 128, "down"},   // ngroups 38
        {896,  896, 128, "o"},      // ngroups 7
        {1152, 896, 128, "qkv"},    // fused qkv column space
    };
    std::mt19937 rng(7);
    for (auto &sh : shapes) {
        const int N = sh.N, K = sh.K, gs = sh.gs;
        const int srows = K / gs;
        // cold-weight rotation: enough copies to blow past L2 (~48MB)
        const size_t wbytes = (size_t)N * K;
        int copies = (int)(96 * 1024 * 1024 / wbytes) + 1;
        if (copies > 64) copies = 64;
        const size_t sbytes = (size_t)N * srows;
        std::vector<int8_t> hw(wbytes * copies);
        std::vector<half>   hs(sbytes * copies);
        std::vector<half>   hin(K);
        for (auto &x : hw) x = (int8_t)(rng() & 0xff);
        for (auto &x : hs) x = __float2half(0.5f);
        for (auto &x : hin) x = __float2half((float)((rng() % 100) - 50) / 100.0f);
        int8_t *dw; half *ds, *din, *dout_base, *dout_pipe;
        CK(cudaMalloc(&dw, wbytes * copies));
        CK(cudaMalloc(&ds, sbytes * copies * sizeof(half)));
        CK(cudaMalloc(&din, K * sizeof(half)));
        CK(cudaMalloc(&dout_base, N * sizeof(half)));
        CK(cudaMalloc(&dout_pipe, N * sizeof(half)));
        CK(cudaMemcpy(dw, hw.data(), wbytes * copies, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, hs.data(), sbytes * copies * sizeof(half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(din, hin.data(), K * sizeof(half), cudaMemcpyHostToDevice));

        const int wpb = 4; // 128 threads / 32 = 4 warps per block like production
        dim3 block(128), grid((N + wpb - 1) / wpb);

        // bitwise check: base vs pipe<P> on copy 0
        auto check = [&](auto kern, const char *tag) {
            kern<<<grid, block>>>(din, dw, ds, dout_base, N, K, gs);
            m1_perm_pipe<4><<<grid, block>>>(din, dw, ds, dout_pipe, N, K, gs);
            CK(cudaDeviceSynchronize());
            std::vector<half> a(N), b(N);
            CK(cudaMemcpy(a.data(), dout_base, N * sizeof(half), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dout_pipe, N * sizeof(half), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int i = 0; i < N; ++i)
                if (memcmp(&a[i], &b[i], sizeof(half)) != 0) ++bad;
            printf("verify,%s,%s,bad_bits,%d,of,%d\n", sh.name, tag, bad, N);
        };
        check(m1_perm_base, "pipe4");
        // chunk4 bitwise vs base
        m1_perm_base<<<grid, block>>>(din, dw, ds, dout_base, N, K, gs);
        m1_perm_chunk4<<<grid, block>>>(din, dw, ds, dout_pipe, N, K, gs);
        CK(cudaDeviceSynchronize());
        {
            std::vector<half> a(N), b(N);
            CK(cudaMemcpy(a.data(), dout_base, N * sizeof(half), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dout_pipe, N * sizeof(half), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int i = 0; i < N; ++i)
                if (memcmp(&a[i], &b[i], sizeof(half)) != 0) ++bad;
            printf("verify,%s,%s,bad_bits,%d,of,%d\n", sh.name, "chunk4", bad, N);
        }

        // paired alternating timing, 6 rounds
        const int iters = 200;
        float mb = 0, mp2 = 0, mp4 = 0, mp8 = 0, mu = 0, mc = 0;
        double rb2 = 0, rb4 = 0, rb8 = 0, ru = 0, rc = 0;
        for (int r = 0; r < 6; ++r) {
            float tb = time_kernel(m1_perm_base, grid, block, din, dw, ds, dout_base, N, K, gs, wbytes, srows * (size_t)0 + (size_t)N * srows, copies, iters);
            float t2 = time_kernel(m1_perm_pipe<2>, grid, block, din, dw, ds, dout_pipe, N, K, gs, wbytes, (size_t)N * srows, copies, iters);
            float t4 = time_kernel(m1_perm_pipe<4>, grid, block, din, dw, ds, dout_pipe, N, K, gs, wbytes, (size_t)N * srows, copies, iters);
            float t8 = time_kernel(m1_perm_pipe<8>, grid, block, din, dw, ds, dout_pipe, N, K, gs, wbytes, (size_t)N * srows, copies, iters);
            float tu = time_kernel(m1_perm_unroll<4>, grid, block, din, dw, ds, dout_pipe, N, K, gs, wbytes, (size_t)N * srows, copies, iters);
            float tc = time_kernel(m1_perm_chunk4, grid, block, din, dw, ds, dout_pipe, N, K, gs, wbytes, (size_t)N * srows, copies, iters);
            rb2 += tb / t2; rb4 += tb / t4; rb8 += tb / t8;
            ru += tb / tu; rc += tb / tc;
            mb = tb; mp2 = t2; mp4 = t4; mp8 = t8; mu = tu; mc = tc;
        }
        double traffic = (double)N * K + (double)N * srows * 2;
        printf("perf,%s,base,%.4fms,pipe2,%.4f,pipe4,%.4f,pipe8,%.4f,unroll4,%.4f,chunk4,%.4f,ratio4,%.3f,ratioU,%.3f,ratioC,%.3f,bwbase,%.0fGBps,floor_us,%.2f\n",
               sh.name, mb, mp2, mp4, mp8, mu, mc, rb4 / 6, ru / 6, rc / 6,
               traffic / (mb * 1e-3) / 1e9, traffic / 896e9 * 1e6);
        cudaFree(dw); cudaFree(ds); cudaFree(din); cudaFree(dout_base); cudaFree(dout_pipe);
    }
    return 0;
}
