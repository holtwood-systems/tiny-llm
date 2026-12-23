#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
// minimal repro: does bias-then-rope in one kernel match two sequential kernels bitwise?
__global__ void bias_only(half *q, const half *qb, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = __float2half(__half2float(q[i]) + __half2float(qb[i]));
}
__global__ void rope_only(half *q, const float *cos, const float *sin, int half_d, int pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= half_d) return;
    float cv = cos[pos * half_d + idx], sv = sin[pos * half_d + idx];
    float x1 = __half2float(q[idx]);
    float x2 = __half2float(q[idx + half_d]);
    q[idx] = __float2half(x1 * cv - x2 * sv);
    q[idx + half_d] = __float2half(x1 * sv + x2 * cv);
}
__global__ void fused(half *q, const half *qb, const float *cos, const float *sin, int half_d, int pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= half_d) return;
    float x1 = __half2float(q[idx]) + __half2float(qb[idx]);
    float x2 = __half2float(q[idx + half_d]) + __half2float(qb[idx + half_d]);
    half h1 = __float2half(x1), h2 = __float2half(x2);
    x1 = __half2float(h1); x2 = __half2float(h2);
    float cv = cos[pos * half_d + idx], sv = sin[pos * half_d + idx];
    q[idx] = __float2half(x1 * cv - x2 * sv);
    q[idx + half_d] = __float2half(x1 * sv + x2 * cv);
}
int main() {
    const int half_d = 32, n = 64, pos = 7;
    half hq[64], hq2[64], hqb[64];
    float hc[2048], hs[2048];
    srand(1);
    for (int i = 0; i < 64; ++i) { hq[i] = __float2half((rand()%100-50)/25.0f); hq2[i]=hq[i]; hqb[i] = __float2half(0.02f); }
    for (int i = 0; i < 2048; ++i) { hc[i] = (rand()%100-50)/100.0f; hs[i] = (rand()%100-50)/100.0f; }
    half *dq, *dq2, *dqb; float *dc, *ds;
    cudaMalloc(&dq, 128); cudaMalloc(&dq2, 128); cudaMalloc(&dqb, 128);
    cudaMalloc(&dc, 8192); cudaMalloc(&ds, 8192);
    cudaMemcpy(dq, hq, 128, cudaMemcpyHostToDevice);
    cudaMemcpy(dq2, hq2, 128, cudaMemcpyHostToDevice);
    cudaMemcpy(dqb, hqb, 128, cudaMemcpyHostToDevice);
    cudaMemcpy(dc, hc, 8192, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, hs, 8192, cudaMemcpyHostToDevice);
    bias_only<<<1, 64>>>(dq, dqb, 64);
    rope_only<<<1, 32>>>(dq, dc, ds, half_d, pos);
    fused<<<1, 32>>>(dq2, dqb, dc, ds, half_d, pos);
    cudaDeviceSynchronize();
    half r1[64], r2[64];
    cudaMemcpy(r1, dq, 128, cudaMemcpyDeviceToHost);
    cudaMemcpy(r2, dq2, 128, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < 64; ++i) {
        if (memcmp(&r1[i], &r2[i], 2)) {
            if (bad < 4) printf("elem %d: ref %04x (%f) fused %04x (%f)\n", i,
                *(unsigned short*)&r1[i], __half2float(r1[i]), *(unsigned short*)&r2[i], __half2float(r2[i]));
            ++bad;
        }
    }
    printf("bad %d of 64\n", bad);
    return 0;
}
