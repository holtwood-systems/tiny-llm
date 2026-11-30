// attention splitkv graph 口径取证：真实成本 + num_splits 敏感度 + KV 读取带宽地板。
// 生产参数（Qwen2.5-0.5b）：14 q_heads、2 kv_heads（GQA group=7）、head_dim 64、
// block_size 16、seq 460 tokens/row、24 层独立 KV pool 段（冷流工作集 ~54MB）。
// 用法: bench_attn_attrib B [num_splits] —— 输出 graph replay us/step（24 层）
#include "attention.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace tiny_llm::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "cuda error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while(0)

// KV 读取带宽地板 kernel：每 block 读一段 KV（与 splitkv 相同访存足迹），不做计算。
__global__ void kv_memonly_kernel(const half *__restrict__ k_pool, const half *__restrict__ v_pool,
                                  int blocks_per_seq, int block_size, int kv_dim, int num_splits,
                                  float *__restrict__ sink) {
    const int row = blockIdx.z;
    const int split = blockIdx.y;
    const int chunk = (blocks_per_seq + num_splits - 1) / num_splits;
    const int begin = split * chunk;
    const int end = (begin + chunk < blocks_per_seq) ? (begin + chunk) : blocks_per_seq;
    float acc = 0.f;
    const size_t seq_blocks = (size_t)gridDim.z * blocks_per_seq; // 不用，占位
    (void)seq_blocks;
    // 每 row 的块在 pool 中间隔 max_num_blocks 排列：简化——连续 row 段
    const size_t base = (size_t)row * blocks_per_seq * block_size * kv_dim;
    for (int b = begin; b < end; ++b) {
        const half *kp = k_pool + base + (size_t)b * block_size * kv_dim;
        const half *vp = v_pool + base + (size_t)b * block_size * kv_dim;
        for (int i = threadIdx.x; i < block_size * kv_dim; i += blockDim.x) {
            acc += __half2float(kp[i]) + __half2float(vp[i]);
        }
    }
    if (acc == 1e30f) sink[0] = acc; // 永不成立，防消除
}

int main(int argc, char **argv) {
    const int B = argc > 1 ? atoi(argv[1]) : 8;
    const int num_splits = argc > 2 ? atoi(argv[2]) : 8;
    const int num_q_heads = 14, num_kv_heads = 2, head_dim = 64;
    const int kv_dim = num_kv_heads * head_dim; // 128
    const int q_dim = num_q_heads * head_dim;   // 896
    const int block_size = 16;
    const int seq_len = 460;
    const int blocks_per_seq = (seq_len + block_size - 1) / block_size; // 29
    const int max_num_blocks = 35 * 8; // 与 FFI harness 相同 pool 容量
    const int table_stride = 35;
    const int LAYERS = 24;
    const float scale = 0.125f;

    // 24 层独立 pool 段（layer_stride 与生产一致）
    const size_t layer_stride = (size_t)max_num_blocks * block_size * kv_dim;
    half *k_pool, *v_pool;
    CK(cudaMalloc(&k_pool, (size_t)LAYERS * layer_stride * 2));
    CK(cudaMalloc(&v_pool, (size_t)LAYERS * layer_stride * 2));
    CK(cudaMemset(k_pool, 0x3c, (size_t)LAYERS * layer_stride * 2));
    CK(cudaMemset(v_pool, 0x3c, (size_t)LAYERS * layer_stride * 2));
    std::fprintf(stderr, "kv pool working set: %.1f MB\n",
                 2.0 * LAYERS * layer_stride * 2 / 1e6);

    half *q_buf, *attn_out;
    CK(cudaMalloc(&q_buf, (size_t)B * q_dim * 2));
    CK(cudaMalloc(&attn_out, (size_t)B * q_dim * 2));
    CK(cudaMemset(q_buf, 0x3c, (size_t)B * q_dim * 2));

    // block table：连续布局（同 FFI harness：seq s 块 = s*35+b）
    std::vector<int> h_bt(B * table_stride);
    for (int s = 0; s < B; ++s)
        for (int b = 0; b < table_stride; ++b) h_bt[s * table_stride + b] = s * 35 + b;
    int *block_table;
    CK(cudaMalloc(&block_table, B * table_stride * sizeof(int)));
    CK(cudaMemcpy(block_table, h_bt.data(), B * table_stride * sizeof(int), cudaMemcpyHostToDevice));

    // decode_len / visible tokens
    std::vector<int> h_len(B, seq_len);
    int *decode_len;
    CK(cudaMalloc(&decode_len, B * sizeof(int)));
    CK(cudaMemcpy(decode_len, h_len.data(), B * sizeof(int), cudaMemcpyHostToDevice));

    // partial workspace：row × q_heads × splits × (2+head_dim)
    float *partial;
    CK(cudaMalloc(&partial, (size_t)B * num_q_heads * num_splits * (2 + head_dim) * 4));

    float *sink;
    CK(cudaMalloc(&sink, 4));

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    auto one_step = [&]() {
        for (int l = 0; l < LAYERS; ++l) {
            attention_decode_paged_splitkv_batch(
                q_buf, k_pool + l * layer_stride, v_pool + l * layer_stride, block_table,
                attn_out, scale, B, num_q_heads, num_kv_heads, head_dim, decode_len, block_size,
                max_num_blocks, blocks_per_seq, table_stride, partial, num_splits, st);
        }
    };

    // 预热 + graph capture
    one_step();
    CK(cudaDeviceSynchronize());
    cudaGraph_t graph;
    cudaGraphExec_t gexec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    one_step();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(gexec, st));
    CK(cudaDeviceSynchronize());

    const int REPS = 30;
    CK(cudaEventRecord(ev0, st));
    for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(gexec, st));
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    const double attn_us = ms * 1000.0 / REPS;

    // memonly 对照（同 split 网格足迹）：grid(kv_heads? 简化为 q_heads 同构) —— 按总 KV 读量设计：
    // 真实读取足迹 = B rows × 29 blocks × 16 × 128 × 2B × 2(KV) × 24层，每 row 一次（理想）
    // 生产 kernel 每个 q_head 重复读（14 q_heads 同一 kv）——memonly 按 row 读一次 = 下限
    dim3 mgrid(1, num_splits, B);
    auto mem_step = [&]() {
        for (int l = 0; l < LAYERS; ++l) {
            kv_memonly_kernel<<<mgrid, 128, 0, st>>>(k_pool + l * layer_stride,
                                                     v_pool + l * layer_stride, blocks_per_seq,
                                                     block_size, kv_dim, num_splits, sink);
        }
    };
    mem_step();
    CK(cudaDeviceSynchronize());
    cudaGraph_t g2;
    cudaGraphExec_t ge2;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    mem_step();
    CK(cudaStreamEndCapture(st, &g2));
    CK(cudaGraphInstantiate(&ge2, g2, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge2, st));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(ev0, st));
    for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(ge2, st));
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ms2 = 0;
    CK(cudaEventElapsedTime(&ms2, ev0, ev1));

    std::printf("B=%d splits=%d attn_splitkv+combine=%.1fus/step memonly_row_once=%.1fus/step\n", B,
                num_splits, attn_us, ms2 * 1000.0 / REPS);
    return 0;
}
