// elementwise 小 kernel 群 graph 口径真实成本取证。
// 方法：用生产 kernel 入口与生产参数（Qwen2.5-0.5b：hidden896/inter4864/
// heads14/kv_heads2/head_dim64）构造 24 层 decode step 的 6 类 kernel 序列，
// 对比 eager 连发 wall 与 CUDA graph capture+replay 时间。
// 输出：每模式 us/step（24 层），B 由 argv 指定。
// kernels 头在仓内 kernels/ 目录（非 install include），用相对包含由 -I 控制
#include "elementwise.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace tiny_llm::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "cuda error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while(0)

int main(int argc, char **argv) {
    const int B = argc > 1 ? atoi(argv[1]) : 1;
    const int hidden = 896, inter = 4864;
    const int num_heads = 14, kv_heads = 2, head_dim = 64;
    const int q_cols = num_heads * head_dim;   // 896
    const int kv_cols = kv_heads * head_dim;   // 128
    const int LAYERS = 24;
    const float eps = 1e-6f;

    // dummy buffers（数值无关，只要求尺寸与生产一致）
    half *hidden_states, *attn_out, *norm_out, *ffn_out, *gate, *up;
    half *q, *k, *v, *qb, *kb, *vb, *rms_w;
    float *rope_cos, *rope_sin;
    int *rope_pos;
    CK(cudaMalloc(&hidden_states, (size_t)B * hidden * 2));
    CK(cudaMalloc(&attn_out, (size_t)B * hidden * 2));
    CK(cudaMalloc(&norm_out, (size_t)B * hidden * 2));
    CK(cudaMalloc(&ffn_out, (size_t)B * hidden * 2));
    CK(cudaMalloc(&gate, (size_t)B * inter * 2));
    CK(cudaMalloc(&up, (size_t)B * inter * 2));
    CK(cudaMalloc(&q, (size_t)B * q_cols * 2));
    CK(cudaMalloc(&k, (size_t)B * kv_cols * 2));
    CK(cudaMalloc(&v, (size_t)B * kv_cols * 2));
    CK(cudaMalloc(&qb, q_cols * 2));
    CK(cudaMalloc(&kb, kv_cols * 2));
    CK(cudaMalloc(&vb, kv_cols * 2));
    CK(cudaMalloc(&rms_w, hidden * 2));
    CK(cudaMalloc(&rope_cos, 4096 * (head_dim / 2) * sizeof(float)));
    CK(cudaMalloc(&rope_sin, 4096 * (head_dim / 2) * sizeof(float)));
    CK(cudaMalloc(&rope_pos, sizeof(int)));
    CK(cudaMemset(hidden_states, 0x3c, (size_t)B * hidden * 2));
    CK(cudaMemset(rope_pos, 0, sizeof(int)));

    cudaStream_t st;
    CK(cudaStreamCreate(&st));

    // 生产一层 decode 的 elementwise/norm kernel 序列（顺序照 transformer.cpp）
    auto layer_seq = [&]() {
        rmsnorm(hidden_states, rms_w, norm_out, B, hidden, eps, st);
        add_bias_qkv_inplace(q, qb, k, kb, v, vb, B, q_cols, kv_cols, st);
        apply_rope_inplace(q, k, rope_cos, rope_sin, B, rope_pos, num_heads, kv_heads, head_dim, st);
        add_rmsnorm_inplace(hidden_states, attn_out, rms_w, norm_out, B, hidden, eps, st);
        silu_mul_inplace(gate, up, B * inter, st);
        add_inplace(hidden_states, ffn_out, B * hidden, st);
    };

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    // 预热
    for (int i = 0; i < 3; ++i)
        for (int l = 0; l < LAYERS; ++l) layer_seq();
    CK(cudaDeviceSynchronize());

    // 模式 A：eager 连发（含 CPU launch 开销的 wall）
    const int REPS = 20;
    CK(cudaEventRecord(ev0, st));
    for (int r = 0; r < REPS; ++r)
        for (int l = 0; l < LAYERS; ++l) layer_seq();
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float eager_ms = 0;
    CK(cudaEventElapsedTime(&eager_ms, ev0, ev1));
    const double eager_us = eager_ms * 1000.0 / REPS;

    // 模式 B：graph capture + replay
    cudaGraph_t graph;
    cudaGraphExec_t gexec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < LAYERS; ++l) layer_seq();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    // 预热 replay
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(gexec, st));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(ev0, st));
    for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(gexec, st));
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float graph_ms = 0;
    CK(cudaEventElapsedTime(&graph_ms, ev0, ev1));
    const double graph_us = graph_ms * 1000.0 / REPS;

    // 交替再测一轮（时钟稳定性）
    CK(cudaEventRecord(ev0, st));
    for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(gexec, st));
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float graph2_ms = 0;
    CK(cudaEventElapsedTime(&graph2_ms, ev0, ev1));

    std::printf("B=%d eager_us_per_step=%.1f graph_us_per_step=%.1f graph_recheck=%.1f kernels_per_step=%d\n",
                B, eager_us, graph_us, graph2_ms * 1000.0 / REPS, LAYERS * 6);
    return 0;
}
