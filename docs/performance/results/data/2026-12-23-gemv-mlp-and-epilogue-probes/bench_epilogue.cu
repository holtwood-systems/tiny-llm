// Epilogue fusion probe: bias+rope+scatter 3 kernels vs 1 fused kernel.
// Qwen2.5-0.5B layer geometry: Hq=14, Hkv=2, D=64, q=896 elems, kv=128 elems each.
// Chain measured back-to-back as in production decode (24 layers worth repeated).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);} } while(0)

// ---- existing three kernels (verbatim logic) ----
__global__ void bias_kernel(half *__restrict__ q, const half *__restrict__ q_bias,
                            half *__restrict__ k, const half *__restrict__ k_bias,
                            half *__restrict__ v, const half *__restrict__ v_bias,
                            int rows, int q_cols, int kv_cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int q_total = rows * q_cols;
    const int kv_total = rows * kv_cols;
    if (idx < q_total) {
        const int col = idx % q_cols;
        q[idx] = __float2half(__half2float(q[idx]) + __half2float(q_bias[col]));
        return;
    }
    const int k_idx = idx - q_total;
    if (k_idx < kv_total) {
        const int col = k_idx % kv_cols;
        k[k_idx] = __float2half(__half2float(k[k_idx]) + __half2float(k_bias[col]));
        return;
    }
    const int v_idx = k_idx - kv_total;
    if (v_idx < kv_total) {
        const int col = v_idx % kv_cols;
        v[v_idx] = __float2half(__half2float(v[v_idx]) + __half2float(v_bias[col]));
    }
}

__global__ void rope_kernel(half *q, half *k, const float *cos, const float *sin,
                            int num_tokens, const int *device_positions,
                            int num_q_heads, int num_kv_heads, int head_dim) {
    int start_position = *device_positions;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_d = head_dim / 2;
    int q_total = num_tokens * num_q_heads * half_d;
    if (idx < q_total) {
        int d = idx % half_d;
        int remaining = idx / half_d;
        int h = remaining % num_q_heads;
        int s = remaining / num_q_heads;
        int pos = start_position + s;
        int q_offset = (s * num_q_heads + h) * head_dim;
        float cos_val = cos[pos * half_d + d];
        float sin_val = sin[pos * half_d + d];
        float x1 = __half2float(q[q_offset + d]);
        float x2 = __half2float(q[q_offset + d + half_d]);
        q[q_offset + d] = __float2half(x1 * cos_val - x2 * sin_val);
        q[q_offset + d + half_d] = __float2half(x1 * sin_val + x2 * cos_val);
        return;
    }
    int k_total = num_tokens * num_kv_heads * half_d;
    int k_idx = idx - q_total;
    if (k_idx < k_total) {
        int d = k_idx % half_d;
        int remaining = idx / half_d;
        int kh = remaining % num_kv_heads;
        int s = remaining / num_kv_heads;
        int pos = start_position + s;
        int k_offset = (s * num_kv_heads + kh) * head_dim;
        float cos_val = cos[pos * half_d + d];
        float sin_val = sin[pos * half_d + d];
        float x1 = __half2float(k[k_offset + d]);
        float x2 = __half2float(k[k_offset + d + half_d]);
        k[k_offset + d] = __float2half(x1 * cos_val - x2 * sin_val);
        k[k_offset + d + half_d] = __float2half(x1 * sin_val + x2 * cos_val);
    }
}

__global__ void scatter_kernel(const half *__restrict__ src_k, half *__restrict__ pool_k,
                               const half *__restrict__ src_v, half *__restrict__ pool_v,
                               const int *__restrict__ block_table, int num_tokens,
                               const int *__restrict__ position_dev, int block_size,
                               int chunk_dim, int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * chunk_dim;
    if (idx >= total) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int abs = (*position_dev) + t;
    int b = abs / block_size;
    int block_id = block_table[b];
    if (block_id < 0 || block_id >= max_num_blocks) return;
    int within = abs - b * block_size;
    const size_t dst = ((size_t)block_id * block_size + within) * chunk_dim + c;
    pool_k[dst] = src_k[idx];
    pool_v[dst] = src_v[idx];
}

// ---- fused epilogue: one kernel, zero cross-thread deps ----
// thread space: [q pairs: Hq*half_d] [k pairs: Hkv*half_d] [v elems: kv_cols]
// each q/k thread owns pair (d, d+half_d): bias -> rope -> write (q to buf, k direct to pool)
// each v thread: bias -> write direct to pool
__global__ void epilogue_fused_kernel(half *__restrict__ q,
                                      const half *__restrict__ q_bias,
                                      const half *__restrict__ k_src, const half *__restrict__ k_bias,
                                      const half *__restrict__ v_src, const half *__restrict__ v_bias,
                                      const float *__restrict__ cos, const float *__restrict__ sin,
                                      const int *__restrict__ position_dev,
                                      half *__restrict__ pool_k, half *__restrict__ pool_v,
                                      const int *__restrict__ block_table,
                                      int num_q_heads, int num_kv_heads, int head_dim,
                                      int block_size, int max_num_blocks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_d = head_dim / 2;
    const int pos = *position_dev;
    const int kv_cols = num_kv_heads * head_dim;
    const int q_pairs = num_q_heads * half_d;
    const int k_pairs = num_kv_heads * half_d;

    if (idx < q_pairs) {
        // q: bias + rope, stays in q buffer (attention reads it)
        const int d = idx % half_d;
        const int h = idx / half_d;
        const int qoff = h * head_dim;
        float x1 = __half2float(q[qoff + d]) + __half2float(q_bias[qoff + d]);
        float x2 = __half2float(q[qoff + d + half_d]) + __half2float(q_bias[qoff + d + half_d]);
        // bias rounding happens at half store in the original; original rope reads the
        // ROUNDED halves. emulate exactly: round-trip through half first.
        half x1h = __float2half(x1), x2h = __float2half(x2);
        asm volatile("" : "+h"(*(unsigned short *)&x1h));
        asm volatile("" : "+h"(*(unsigned short *)&x2h));
        x1 = __half2float(x1h); x2 = __half2float(x2h);
        const float cv = cos[pos * half_d + d], sv = sin[pos * half_d + d];
        q[qoff + d] = __float2half(x1 * cv - x2 * sv);
        q[qoff + d + half_d] = __float2half(x1 * sv + x2 * cv);
        return;
    }
    const int kvi = idx - q_pairs;
    const int b = pos / block_size;
    const int block_id = block_table[b];
    if (kvi < k_pairs) {
        if (block_id < 0 || block_id >= max_num_blocks) return;
        const int d = kvi % half_d;
        const int kh = kvi / half_d;
        const int koff = kh * head_dim;
        float x1 = __half2float(k_src[koff + d]) + __half2float(k_bias[koff + d]);
        float x2 = __half2float(k_src[koff + d + half_d]) + __half2float(k_bias[koff + d + half_d]);
        half x1h = __float2half(x1), x2h = __float2half(x2);
        asm volatile("" : "+h"(*(unsigned short *)&x1h));
        asm volatile("" : "+h"(*(unsigned short *)&x2h));
        x1 = __half2float(x1h); x2 = __half2float(x2h);
        const float cv = cos[pos * half_d + d], sv = sin[pos * half_d + d];
        const half o1 = __float2half(x1 * cv - x2 * sv);
        const half o2 = __float2half(x1 * sv + x2 * cv);
        const int within = pos - b * block_size;
        const size_t base = ((size_t)block_id * block_size + within) * kv_cols + koff;
        pool_k[base + d] = o1;
        pool_k[base + d + half_d] = o2;
        return;
    }
    const int vi = kvi - k_pairs;
    if (vi < kv_cols) {
        if (block_id < 0 || block_id >= max_num_blocks) return;
        const half out = __float2half(__half2float(v_src[vi]) + __half2float(v_bias[vi]));
        const int within = pos - b * block_size;
        const size_t base = ((size_t)block_id * block_size + within) * kv_cols;
        pool_v[base + vi] = out;
    }
}

// ---------------- harness ----------------
int main() {
    const int Hq = 14, Hkv = 2, D = 64, half_d = D / 2;
    const int q_cols = Hq * D, kv_cols = Hkv * D;
    const int block_size = 16, max_blocks = 64;
    std::mt19937 rng(3);
    auto rndh = [&]() { return __float2half((float)((int)(rng() % 200) - 100) / 50.0f); };
    std::vector<half> hq(q_cols), hk(kv_cols), hv(kv_cols), hqb(q_cols), hkb(kv_cols), hvb(kv_cols);
    for (auto &x : hq) x = rndh(); for (auto &x : hk) x = rndh(); for (auto &x : hv) x = rndh();
    for (auto &x : hqb) x = __float2half(0.01f); for (auto &x : hkb) x = __float2half(0.01f); for (auto &x : hvb) x = __float2half(0.01f);
    std::vector<float> hcos(4096 * half_d), hsin(4096 * half_d);
    for (auto &x : hcos) x = (float)((int)(rng() % 100) - 50) / 100.0f;
    for (auto &x : hsin) x = (float)((int)(rng() % 100) - 50) / 100.0f;
    std::vector<int> hbt(max_blocks);
    for (int i = 0; i < max_blocks; ++i) hbt[i] = (i * 7 + 3) % max_blocks; // shuffled valid ids

    half *dq, *dk, *dv, *dqb, *dkb, *dvb, *dpk, *dpv;
    float *dcos, *dsin; int *dpos, *dbt;
    CK(cudaMalloc(&dq, q_cols * 2)); CK(cudaMalloc(&dk, kv_cols * 2)); CK(cudaMalloc(&dv, kv_cols * 2));
    CK(cudaMalloc(&dqb, q_cols * 2)); CK(cudaMalloc(&dkb, kv_cols * 2)); CK(cudaMalloc(&dvb, kv_cols * 2));
    CK(cudaMalloc(&dpk, (size_t)max_blocks * block_size * kv_cols * 2));
    CK(cudaMalloc(&dpv, (size_t)max_blocks * block_size * kv_cols * 2));
    CK(cudaMalloc(&dcos, hcos.size() * 4)); CK(cudaMalloc(&dsin, hsin.size() * 4));
    CK(cudaMalloc(&dpos, 4)); CK(cudaMalloc(&dbt, max_blocks * 4));
    CK(cudaMemcpy(dqb, hqb.data(), q_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dkb, hkb.data(), kv_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvb, hvb.data(), kv_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dcos, hcos.data(), hcos.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsin, hsin.data(), hsin.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbt, hbt.data(), max_blocks * 4, cudaMemcpyHostToDevice));
    const int pos0 = 37;
    CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));

    // ---- correctness: reference 3-kernel chain vs fused ----
    auto run3 = [&](half *q, half *k, half *v, cudaStream_t st = 0) {
        bias_kernel<<<16, 128, 0, st>>>(q, dqb, k, dkb, v, dvb, 1, q_cols, kv_cols);
        rope_kernel<<<8, 128, 0, st>>>(q, k, dcos, dsin, 1, dpos, Hq, Hkv, D);
        scatter_kernel<<<2, 128, 0, st>>>(k, dpk, v, dpv, dbt, 1, dpos, block_size, kv_cols, max_blocks);
    };
    half *dq2, *dk2, *dv2;
    CK(cudaMalloc(&dq2, q_cols * 2)); CK(cudaMalloc(&dk2, kv_cols * 2)); CK(cudaMalloc(&dv2, kv_cols * 2));
    CK(cudaMemcpy(dq, hq.data(), q_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq2, hq.data(), q_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, hk.data(), kv_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk2, hk.data(), kv_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), kv_cols * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv2, hv.data(), kv_cols * 2, cudaMemcpyHostToDevice));
    // reference: uses dpk/dpv region A; fused: region B (offset half the pool)
    CK(cudaMemset(dpk, 0, (size_t)max_blocks * block_size * kv_cols * 2));
    CK(cudaMemset(dpv, 0, (size_t)max_blocks * block_size * kv_cols * 2));
    run3(dq, dk, dv);
    CK(cudaDeviceSynchronize());
    // copy pool aside, zero, run fused into same pool then compare
    size_t poolbytes = (size_t)max_blocks * block_size * kv_cols * 2;
    std::vector<half> refk(poolbytes / 2), refv(poolbytes / 2);
    CK(cudaMemcpy(refk.data(), dpk, poolbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(refv.data(), dpv, poolbytes, cudaMemcpyDeviceToHost));
    std::vector<half> refq(q_cols);
    CK(cudaMemcpy(refq.data(), dq, q_cols * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemset(dpk, 0, poolbytes)); CK(cudaMemset(dpv, 0, poolbytes));
    epilogue_fused_kernel<<<5, 128>>>(dq2, dqb, dk2, dkb, dv2, dvb, dcos, dsin, dpos,
                                      dpk, dpv, dbt, Hq, Hkv, D, block_size, max_blocks);
    CK(cudaDeviceSynchronize());
    std::vector<half> newk(poolbytes / 2), newv(poolbytes / 2), newq(q_cols);
    CK(cudaMemcpy(newk.data(), dpk, poolbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(newv.data(), dpv, poolbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(newq.data(), dq2, q_cols * 2, cudaMemcpyDeviceToHost));
    int badq = 0, badk = 0, badv = 0;
    for (int i = 0; i < q_cols; ++i) if (memcmp(&refq[i], &newq[i], 2)) ++badq;
    for (size_t i = 0; i < refk.size(); ++i) if (memcmp(&refk[i], &newk[i], 2)) ++badk;
    for (size_t i = 0; i < refv.size(); ++i) if (memcmp(&refv[i], &newv[i], 2)) ++badv;
    printf("verify,q,bad_bits,%d,of,%d\n", badq, q_cols);
    int shown = 0;
    for (int i = 0; i < q_cols && shown < 5; ++i)
        if (memcmp(&refq[i], &newq[i], 2)) {
            printf("  q[%d] ref %04x fused %04x (head %d d %d)\n", i,
                   *(unsigned short*)&refq[i], *(unsigned short*)&newq[i], i / 64, i % 64);
            ++shown;
        }
    // also check which pool row positions differ
    int rowdiff = 0;
    for (int c = 0; c < 128 && rowdiff < 3; ++c) {
        // position 37 -> block 37/16=2 within 5
        int block_id = hbt[2];
        size_t base = ((size_t)block_id * block_size + 5) * kv_cols + c;
        if (memcmp(&refk[base], &newk[base], 2)) {
            printf("  poolk row37 c%d ref %04x fused %04x\n", c,
                   *(unsigned short*)&refk[base], *(unsigned short*)&newk[base]);
            ++rowdiff;
        }
    }
    printf("verify,pool_k,bad_bits,%d,of,%zu\n", badk, refk.size());
    printf("verify,pool_v,bad_bits,%d,of,%zu\n", badv, refv.size());

    // ---- chain timing via CUDA graph replay (production-representative) ----
    cudaStream_t cs; CK(cudaStreamCreate(&cs));
    auto chain3 = [&](int layers) {
        for (int i = 0; i < layers; ++i) run3(dq, dk, dv, cs);
    };
    auto chain1 = [&](int layers) {
        for (int i = 0; i < layers; ++i)
            epilogue_fused_kernel<<<5, 128, 0, cs>>>(dq2, dqb, dk2, dkb, dv2, dvb, dcos, dsin, dpos,
                                              dpk, dpv, dbt, Hq, Hkv, D, block_size, max_blocks);
    };
    cudaGraph_t g3, g1; cudaGraphExec_t ge3, ge1;
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
    chain3(24);
    CK(cudaStreamEndCapture(cs, &g3));
    CK(cudaGraphInstantiate(&ge3, g3, nullptr, nullptr, 0));
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
    chain1(24);
    CK(cudaStreamEndCapture(cs, &g1));
    CK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timerg = [&](cudaGraphExec_t ge) {
        for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, cs));
        CK(cudaStreamSynchronize(cs));
        CK(cudaEventRecord(e0, cs));
        for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge, cs));
        CK(cudaEventRecord(e1, cs));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / 20;
    };
    double rsum = 0; float last3 = 0, last1 = 0;
    for (int r = 0; r < 8; ++r) {
        float t3 = timerg(ge3), t1 = timerg(ge1);
        rsum += t3 / t1; last3 = t3; last1 = t1;
        printf("round,%d,graph_chain3x24,%.4fms,graph_fused1x24,%.4f,ratio,%.3f\n", r, t3, t1, t3 / t1);
    }
    printf("summary,graph_chain3x24,%.4f,graph_fused1x24,%.4f,meanratio,%.3f,perlayer_save_us,%.2f\n",
           last3, last1, rsum / 8, (last3 - last1) * 1000.0 / 24.0);
    return 0;
}
