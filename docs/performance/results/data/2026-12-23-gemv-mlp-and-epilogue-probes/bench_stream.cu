// Pure streaming-read probe: isolate achievable bandwidth vs warp count,
// same per-warp row-streaming pattern as w8a16 GEMV (warp reads a contiguous row).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);} } while(0)

// each warp streams `bytes_per_warp` contiguous bytes as uint4, checksum to prevent DCE
__global__ void stream_rows(const uint4 *__restrict__ data, size_t rowlen_u4, int nrows,
                            uint4 *__restrict__ sink) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= nrows) return;
    const int lane = threadIdx.x & 31;
    const uint4 *p = data + (size_t)row * rowlen_u4;
    uint4 acc = make_uint4(0,0,0,0);
    for (size_t i = lane; i < rowlen_u4; i += 32) {
        uint4 v = p[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) sink[row] = acc; // never true, prevents DCE
}

int main() {
    // total buffer ~ weight sizes in play: use 512MB rotating region for cold streaming
    const size_t total = 512ull << 20;
    uint4 *d; CK(cudaMalloc(&d, total));
    CK(cudaMemset(d, 1, total));
    uint4 *sink; CK(cudaMalloc(&sink, 4096 * sizeof(uint4)));
    struct Case { int nrows; size_t rowbytes; const char *name; };
    Case cases[] = {
        {896,   4864, "down-like rows (896w)"},
        {896,   896,  "o-like rows (896w)"},
        {1152,  896,  "qkv-like rows (1152w)"},
        {9728,  896,  "gateup-like rows (9728w)"},
        {151936,1792, "lmhead-like rows (152kw)"},
    };
    for (auto &c : cases) {
        size_t rowlen_u4 = c.rowbytes / 16;
        size_t need = (size_t)c.nrows * c.rowbytes;
        // repeat passes over disjoint windows of the big buffer to stay cold-ish
        dim3 block(128); int wpb = 4;
        dim3 grid((c.nrows + wpb - 1) / wpb);
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int i = 0; i < 5; ++i) stream_rows<<<grid, block>>>(d, rowlen_u4, c.nrows, sink);
        CK(cudaDeviceSynchronize());
        const int iters = 100;
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) {
            // offset each pass by a rotating window to avoid L2 hits (window stride = need rounded up)
            size_t maxoff = total - need;
            size_t off = ((size_t)i * need) % (maxoff + 1);
            off &= ~255ull;
            stream_rows<<<grid, block>>>(reinterpret_cast<uint4*>(reinterpret_cast<char*>(d) + off), rowlen_u4, c.nrows, sink);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        double t = ms / iters / 1000.0;
        printf("%s: %.4f ms  %.0f GB/s  (traffic %.2f MB, warps %d)\n",
               c.name, ms / iters, need / t / 1e9 / 1000, need / 1e6, c.nrows);
    }
    return 0;
}
