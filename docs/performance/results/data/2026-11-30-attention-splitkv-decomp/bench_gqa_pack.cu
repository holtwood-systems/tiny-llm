// GQA-packed split-KV attention 原型验证：每 block 处理一个 kv_head，
// K/V tile 预载 smem 一次，服务 group 内全部 q_head（数学独立、bitwise 设计）。
// 对比：生产 attention_decode_paged_splitkv_batch（libtiny_llm）输出逐位一致 +
// graph 口径性能对比。
#include "attention.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace tiny_llm::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "cuda error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while(0)

constexpr int TILE = 128; // 与生产 ATTEND_TILE 一致（tile 边界一致是 bitwise 前提）

// block 归约（与生产 block_reduce_max_dyn/sum_dyn 同构的 warp+smem 树形归约）
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// GQA-packed kernel：grid(kv_heads, splits, batch)，block 128 线程。
// group 内 q_heads = kv_head*group + [0,group)。每 head 独立 online softmax，
// 归约逐 head 串行 block 归约（与生产同一原语结构，保持 fp32 加法顺序）。
template <int GROUP>
__global__ void attention_splitkv_gqa_packed_kernel(
    const half *__restrict__ query, const half *__restrict__ k_pool_layer,
    const half *__restrict__ v_pool_layer, const int *__restrict__ block_tables,
    float scale, int num_q_heads, int head_dim, const int *__restrict__ visible_tokens_arr,
    int block_size, int max_num_blocks, int table_len, int table_stride,
    float *__restrict__ partial, int num_splits) {
    const int row = blockIdx.z;
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x; // 128
    const int visible_tokens = visible_tokens_arr[row];
    const int kv_dim = 2 * head_dim; // num_kv_heads=2 固定（原型）
    const int q_stride = num_q_heads * head_dim;

    extern __shared__ float smem[];
    // 布局：scores[GROUP][TILE] | red[8] | out_acc[GROUP][64] | q[GROUP][64](half) |
    //       k_tile[TILE][64](half) | v_tile[TILE][64](half) | row_elem[TILE](int)
    float *scores = smem;                                  // GROUP*TILE floats
    float *red = scores + GROUP * TILE;                    // 8
    float *out_acc = red + 8;                              // GROUP*64
    half  *q_smem = reinterpret_cast<half *>(out_acc + GROUP * 64);   // GROUP*64 half
    half  *k_tile = q_smem + GROUP * 64;                   // TILE*64 half
    half  *v_tile = k_tile + TILE * 64;                    // TILE*64 half
    int   *row_elem = reinterpret_cast<int *>(v_tile + TILE * 64);    // TILE int

    const int *btable = block_tables + (size_t)row * table_stride;
    const half *k_base = k_pool_layer + kv_head * head_dim;
    const half *v_base = v_pool_layer + kv_head * head_dim;

    // 载 q（group 个 head）与初始化 out_acc
    for (int idx = tid; idx < GROUP * head_dim; idx += nthreads) {
        const int g = idx / head_dim;
        const int d = idx - g * head_dim;
        const int q_head = kv_head * GROUP + g;
        q_smem[idx] = (q_head < num_q_heads)
                          ? query[(size_t)row * q_stride + q_head * head_dim + d]
                          : __float2half(0.0f);
        out_acc[idx] = 0.0f;
    }
    __syncthreads();

    const int chunk = (visible_tokens + num_splits - 1) / num_splits;
    const int begin = split * chunk;
    const int end = (begin + chunk < visible_tokens) ? (begin + chunk) : visible_tokens;

    float running_max[GROUP];
    float running_sum[GROUP];
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
        running_max[g] = -FLT_MAX;
        running_sum[g] = 0.0f;
    }

    for (int tile_start = begin; tile_start < end; tile_start += TILE) {
        const int tile_size = min(TILE, end - tile_start);
        // 行偏移索引 + K/V tile 预载（协作，128 线程）
        for (int i = tid; i < tile_size; i += nthreads) {
            const int pos = tile_start + i;
            const int b = pos / block_size;
            const int r = pos - b * block_size;
            const int p = (b < table_len) ? btable[b] : -1;
            row_elem[i] = (p < 0 || p >= max_num_blocks)
                              ? -1
                              : (int)(((size_t)p * block_size + r) * kv_dim);
        }
        __syncthreads();
        for (int idx = tid; idx < tile_size * head_dim; idx += nthreads) {
            const int i = idx / head_dim;
            const int d = idx - i * head_dim;
            const int e = row_elem[i];
            k_tile[i * head_dim + d] = (e < 0) ? __float2half(0.0f) : k_base[e + d];
            v_tile[i * head_dim + d] = (e < 0) ? __float2half(0.0f) : v_base[e + d];
        }
        __syncthreads();

        // step1 scores：(token, head) 对分配，每对的 d 循环顺序与生产一致
        for (int pair = tid; pair < tile_size * GROUP; pair += nthreads) {
            const int i = pair % tile_size;
            const int g = pair / tile_size;
            float score = 0.0f;
#pragma unroll 4
            for (int d = 0; d < head_dim; ++d) {
                score += __half2float(q_smem[g * head_dim + d]) *
                         __half2float(k_tile[i * head_dim + d]);
            }
            scores[g * TILE + i] = score * scale;
        }
        __syncthreads();

        // step2/3/4：逐 head 串行（归约原语与生产同构，保持 fp32 加法顺序）
#pragma unroll
        for (int g = 0; g < GROUP; ++g) {
            const float *srow = scores + g * TILE;
            float m_tile = -FLT_MAX;
            for (int i = tid; i < tile_size; i += nthreads) m_tile = fmaxf(m_tile, srow[i]);
            // block reduce max（warp 归约 + smem 跨 warp，与生产结构相同）
            m_tile = warp_max(m_tile);
            __shared__ float red_m[4];
            __shared__ float red_s[4];
            const int warp_id = tid / 32, lane = tid % 32;
            if (lane == 0) red_m[warp_id] = m_tile;
            __syncthreads();
            if (tid == 0) {
                float v = -FLT_MAX;
                for (int w = 0; w < 4; ++w) v = fmaxf(v, red_m[w]);
                red_m[0] = v;
            }
            __syncthreads();
            m_tile = red_m[0];

            const float m_new = fmaxf(running_max[g], m_tile);
            const float old_rescale = __expf(running_max[g] - m_new);

            float sum_tile = 0.0f;
            for (int i = tid; i < tile_size; i += nthreads) sum_tile += __expf(srow[i] - m_new);
            sum_tile = warp_sum(sum_tile);
            if (lane == 0) red_s[warp_id] = sum_tile;
            __syncthreads();
            if (tid == 0) red_s[0] = red_s[0] + red_s[1] + red_s[2] + red_s[3];
            __syncthreads();
            sum_tile = red_s[0];

            running_sum[g] = running_sum[g] * old_rescale + sum_tile;

            // step4：(d) 维分配，token 扫描顺序与生产一致
            for (int d = tid; d < head_dim; d += nthreads) {
                float acc = 0.0f;
                for (int i = 0; i < tile_size; ++i) {
                    acc += __expf(srow[i] - m_new) * __half2float(v_tile[i * head_dim + d]);
                }
                out_acc[g * head_dim + d] = out_acc[g * head_dim + d] * old_rescale + acc;
            }
            running_max[g] = m_new;
            __syncthreads();
        }
    }

    // 写 partial（每 head 独立，布局与生产相同：row, q_head, split, stride）
    const int stride = 2 + head_dim;
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
        const int q_head = kv_head * GROUP + g;
        if (q_head >= num_q_heads) break;
        float *pb = partial + (size_t)row * num_q_heads * num_splits * stride +
                    ((size_t)q_head * num_splits + split) * stride;
        if (tid == 0) {
            pb[0] = running_max[g];
            pb[1] = running_sum[g];
        }
        for (int d = tid; d < head_dim; d += nthreads) {
            pb[2 + d] = out_acc[g * head_dim + d];
        }
    }
}

int main(int argc, char **argv) {
    const int B = argc > 1 ? atoi(argv[1]) : 8;
    const int num_splits = argc > 2 ? atoi(argv[2]) : 8;
    const int num_q_heads = 14, num_kv_heads = 2, head_dim = 64;
    const int kv_dim = num_kv_heads * head_dim;
    const int q_dim = num_q_heads * head_dim;
    const int block_size = 16;
    const int seq_len = 460;
    const int blocks_per_seq = (seq_len + block_size - 1) / block_size;
    const int max_num_blocks = 35 * 8;
    const int table_stride = 35;
    const int LAYERS = 24;
    const float scale = 0.125f;
    constexpr int GROUP = 7;

    const size_t layer_stride = (size_t)max_num_blocks * block_size * kv_dim;
    half *k_pool, *v_pool;
    CK(cudaMalloc(&k_pool, (size_t)LAYERS * layer_stride * 2));
    CK(cudaMalloc(&v_pool, (size_t)LAYERS * layer_stride * 2));
    // 随机填充（非 memset 常数，避免分值全同的退化 softmax）
    {
        std::vector<half> h(layer_stride, __float2half(0.f));
        for (int l = 0; l < LAYERS; ++l) {
            for (auto &x : h) x = __float2half((rand() % 200 - 100) / 500.0f);
            CK(cudaMemcpy(k_pool + l * layer_stride, h.data(), layer_stride * 2, cudaMemcpyHostToDevice));
            for (auto &x : h) x = __float2half((rand() % 200 - 100) / 500.0f);
            CK(cudaMemcpy(v_pool + l * layer_stride, h.data(), layer_stride * 2, cudaMemcpyHostToDevice));
        }
    }
    half *q_buf, *out_ref, *out_pack;
    CK(cudaMalloc(&q_buf, (size_t)B * q_dim * 2));
    CK(cudaMalloc(&out_ref, (size_t)B * q_dim * 2));
    CK(cudaMalloc(&out_pack, (size_t)B * q_dim * 2));
    {
        std::vector<half> h((size_t)B * q_dim);
        for (auto &x : h) x = __float2half((rand() % 200 - 100) / 200.0f);
        CK(cudaMemcpy(q_buf, h.data(), (size_t)B * q_dim * 2, cudaMemcpyHostToDevice));
    }
    std::vector<int> h_bt(B * table_stride);
    for (int s = 0; s < B; ++s)
        for (int b = 0; b < table_stride; ++b) h_bt[s * table_stride + b] = s * 35 + b;
    int *block_table;
    CK(cudaMalloc(&block_table, B * table_stride * sizeof(int)));
    CK(cudaMemcpy(block_table, h_bt.data(), B * table_stride * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<int> h_len(B, seq_len);
    int *decode_len;
    CK(cudaMalloc(&decode_len, B * sizeof(int)));
    CK(cudaMemcpy(decode_len, h_len.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    float *partial;
    CK(cudaMalloc(&partial, (size_t)B * num_q_heads * num_splits * (2 + head_dim) * 4));

    cudaStream_t st;
    CK(cudaStreamCreate(&st));

    // ── bitwise 验证：partial 直接对比（combine 不变，splitkv kernel 本体输出）──
    float *partial_ref;
    CK(cudaMalloc(&partial_ref, (size_t)B * num_q_heads * num_splits * (2 + head_dim) * 4));
    attention_decode_paged_splitkv_batch(
        q_buf, k_pool, v_pool, block_table, out_ref, scale, B, num_q_heads, num_kv_heads,
        head_dim, decode_len, block_size, max_num_blocks, blocks_per_seq, table_stride,
        partial_ref, num_splits, st);
    CK(cudaDeviceSynchronize());

    dim3 grid(num_kv_heads, num_splits, B);
    const size_t smem_bytes =
        (GROUP * TILE + 8 + GROUP * 64) * 4 + (GROUP * 64 + 2 * TILE * 64) * 2 + TILE * 4;
    attention_splitkv_gqa_packed_kernel<GROUP><<<grid, 128, smem_bytes, st>>>(
        q_buf, k_pool, v_pool, block_table, scale, num_q_heads, head_dim, decode_len,
        block_size, max_num_blocks, blocks_per_seq, table_stride, partial, num_splits);
    CK(cudaDeviceSynchronize());
    cudaError_t lerr = cudaGetLastError();
    if (lerr != cudaSuccess) {
        std::fprintf(stderr, "packed kernel error: %s\n", cudaGetErrorString(lerr));
        return 1;
    }

    const size_t pn = (size_t)B * num_q_heads * num_splits * (2 + head_dim);
    std::vector<float> h_ref(pn), h_pack(pn);
    CK(cudaMemcpy(h_ref.data(), partial_ref, pn * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_pack.data(), partial, pn * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    float maxdiff = 0.f;
    for (size_t i = 0; i < pn; ++i) {
        if (memcmp(&h_ref[i], &h_pack[i], 4) != 0) {
            if (bad < 4)
                std::fprintf(stderr, "bitwise mismatch at %zu: ref=%g pack=%g\n", i, h_ref[i], h_pack[i]);
            ++bad;
        }
        float d = fabsf(h_ref[i] - h_pack[i]);
        if (d > maxdiff) maxdiff = d;
    }
    std::printf("bitwise: bad=%d/%zu maxabsdiff=%g\n", bad, pn, maxdiff);

    // ── 性能：graph capture+replay 24 层序列，生产 vs packed 交替 ──
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const int REPS = 30;

    auto time_graph = [&](int which, const char *tag) {
        cudaGraph_t graph;
        cudaGraphExec_t gexec;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < LAYERS; ++l) {
            if (which == 0) {
                attention_decode_paged_splitkv_batch(
                    q_buf, k_pool + l * layer_stride, v_pool + l * layer_stride, block_table,
                    out_ref, scale, B, num_q_heads, num_kv_heads, head_dim, decode_len,
                    block_size, max_num_blocks, blocks_per_seq, table_stride, partial_ref,
                    num_splits, st);
            } else {
                attention_splitkv_gqa_packed_kernel<GROUP>
                    <<<grid, 128, smem_bytes, st>>>(q_buf, k_pool + l * layer_stride,
                                                    v_pool + l * layer_stride, block_table, scale,
                                                    num_q_heads, head_dim, decode_len, block_size,
                                                    max_num_blocks, blocks_per_seq, table_stride,
                                                    partial, num_splits);
            }
        }
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(gexec, st));
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(ev0, st));
        for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(gexec, st));
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        std::printf("B=%d splits=%d %s %.1fus/step\n", B, num_splits, tag, ms * 1000.0 / REPS);
        CK(cudaGraphExecDestroy(gexec));
        CK(cudaGraphDestroy(graph));
    };

    // 交替两轮
    for (int round = 0; round < 2; ++round) {
        time_graph(0, "prod_splitkv_only");
        time_graph(1, "packed_splitkv_only");
    }
    return 0;
}
