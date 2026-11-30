// split-KV attention K 行向量加载原型（不接入生产）。
// 对比对象：生产 attention_decode_paged_splitkv_batch（partial+combine）。
// 原型只改变 QK 阶段每个 token 的 K 行读取宽度；d 升序 FP32 累加顺序不变。
//
// RTX 4090 构建示例（仓库根目录）：
//   nvcc -O3 -std=c++17 -arch=sm_89 \
//     -Iinclude -Ikernels \
//     docs/performance/results/data/2026-11-30-splitkv-krow-vector/bench_krow_vec.cu \
//     kernels/attention.cu -o /tmp/bench_krow_vec
// 运行：/tmp/bench_krow_vec 8 8
#include "attention.cuh"
#include "warp_utils.cuh"

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>

using namespace tiny_llm::kernels;

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "cuda error %s line %d\n", cudaGetErrorString(e_), __LINE__);     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr int TILE = 128; // 与生产 ATTEND_TILE 一致
constexpr int HEAD_DIM = 64;

struct ProtoSmemLayout {
    __host__ __device__ constexpr int scores_offset() const { return 0; }
    __host__ __device__ constexpr int red_offset() const { return TILE; }
    __host__ __device__ constexpr int out_acc_offset() const { return TILE + 8; }
    __host__ __device__ constexpr int q_offset_bytes() const { return (TILE + 8 + HEAD_DIM) * 4; }
    __host__ __device__ constexpr int total_bytes() const {
        return q_offset_bytes() + HEAD_DIM * 2;
    }
};

// 与生产 attention.cu 的 block_reduce_max_dyn/sum_dyn 同构：warp shuffle + red 数组广播，
// 并保留收尾屏障。combine/partial 的 bitwise 对照依赖这些归约顺序。
__device__ __forceinline__ float proto_block_reduce_max(float val, float *red, int nthreads) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) red[wid] = val;
    __syncthreads();
    const int nwarps = (nthreads + 31) >> 5;
    if (wid == 0) {
        val = (lane < nwarps) ? red[lane] : -FLT_MAX;
        val = warp_reduce_max(val);
        if (lane == 0) red[0] = val;
    }
    __syncthreads();
    val = red[0];
    __syncthreads();
    return val;
}

__device__ __forceinline__ float proto_block_reduce_sum(float val, float *red, int nthreads) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) red[wid] = val;
    __syncthreads();
    const int nwarps = (nthreads + 31) >> 5;
    if (wid == 0) {
        val = (lane < nwarps) ? red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) red[0] = val;
    }
    __syncthreads();
    val = red[0];
    __syncthreads();
    return val;
}

__device__ __forceinline__ float proto_low_float(uint32_t x) {
    const half2 h = *reinterpret_cast<const half2 *>(&x);
    return __low2float(h);
}

__device__ __forceinline__ float proto_high_float(uint32_t x) {
    const half2 h = *reinterpret_cast<const half2 *>(&x);
    return __high2float(h);
}

// 一次 16B 加载 8 个 half，但累加仍按原 d 升序逐个进行。
// 调用前提：p 16B 对齐。本原型只用于 Qwen head_dim=64 / kv_dim=128 的生产几何。
__device__ __forceinline__ float proto_qk_dot_vec8(const half *q_smem, const half *k_pos,
                                                   int head_dim) {
    float score = 0.0f;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; d += 8) {
        const uint4 u = *reinterpret_cast<const uint4 *>(k_pos + d);
        score += __half2float(q_smem[d + 0]) * proto_low_float(u.x);
        score += __half2float(q_smem[d + 1]) * proto_high_float(u.x);
        score += __half2float(q_smem[d + 2]) * proto_low_float(u.y);
        score += __half2float(q_smem[d + 3]) * proto_high_float(u.y);
        score += __half2float(q_smem[d + 4]) * proto_low_float(u.z);
        score += __half2float(q_smem[d + 5]) * proto_high_float(u.z);
        score += __half2float(q_smem[d + 6]) * proto_low_float(u.w);
        score += __half2float(q_smem[d + 7]) * proto_high_float(u.w);
    }
    (void)head_dim;
    return score;
}

__device__ __forceinline__ float proto_qk_dot_scalar(const half *q_smem, const half *k_pos,
                                                     int head_dim) {
    float score = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        score += __half2float(q_smem[d]) * __half2float(k_pos[d]);
    }
    return score;
}

// 与生产 batch split-KV partial kernel 同结构；唯一有意差异是 step1 的 K 行向量加载。
__global__ void attention_decode_paged_splitkv_batch_kvec_kernel(
    const half *__restrict__ query, const half *__restrict__ k_pool_layer,
    const half *__restrict__ v_pool_layer, const int *__restrict__ block_tables,
    half *__restrict__ output, float scale, int num_q_heads, int num_kv_heads, int head_dim,
    const int *__restrict__ device_visible_tokens, int block_size, int max_num_blocks,
    int table_len, int table_stride, float *__restrict__ partial, int num_splits) {
    const int   row = blockIdx.z;
    const int   visible_tokens = device_visible_tokens[row];
    const int   q_head = blockIdx.x;
    const int   split = blockIdx.y;
    const int   tid = threadIdx.x;
    const int   nthreads = blockDim.x;
    const int   group_size = num_q_heads / num_kv_heads;
    const int   kv_head = q_head / group_size;
    const int   kv_dim = num_kv_heads * head_dim;
    const int   q_stride = num_q_heads * head_dim;
    const half *k_base = k_pool_layer + kv_head * head_dim;
    const half *v_base = v_pool_layer + kv_head * head_dim;
    half       *o = output + static_cast<size_t>(row) * q_stride + q_head * head_dim;
    (void)o; // partial kernel 不写最终 output；保留签名便于与生产对照

    extern __shared__ float smem[];
    ProtoSmemLayout         layout{};
    float                  *scores = smem + layout.scores_offset();
    float                  *red = smem + layout.red_offset();
    float                  *out_acc = smem + layout.out_acc_offset();
    half                   *q_smem =
        reinterpret_cast<half *>(reinterpret_cast<char *>(smem) + layout.q_offset_bytes());
    char *tail = reinterpret_cast<char *>(smem) + layout.total_bytes();
    int  *row_elem = reinterpret_cast<int *>(tail);
    half *zero_row = reinterpret_cast<half *>(tail + TILE * sizeof(int));

    for (int d = tid; d < head_dim; d += nthreads) {
        q_smem[d] = query[static_cast<size_t>(row) * q_stride + q_head * head_dim + d];
        out_acc[d] = 0.0f;
        zero_row[d] = __float2half(0.0f);
    }
    __syncthreads();

    const int    chunk = (visible_tokens + num_splits - 1) / num_splits;
    const int    begin = split * chunk;
    const int    end = (begin + chunk < visible_tokens) ? (begin + chunk) : visible_tokens;
    const int    stride = 2 + head_dim;
    const size_t row_base = static_cast<size_t>(row) * num_q_heads * num_splits * stride;
    float *pb = partial + row_base + (static_cast<size_t>(q_head) * num_splits + split) * stride;

    float running_max = -FLT_MAX;
    float running_sum = 0.0f;

    for (int tile_start = begin; tile_start < end; tile_start += TILE) {
        const int tile_size = min(TILE, end - tile_start);

        // 与生产 PagedRows::begin_tile 相同的页表映射。
        for (int i = tid; i < tile_size; i += nthreads) {
            const int pos = tile_start + i;
            const int b = pos / block_size;
            const int r = pos - b * block_size;
            const int p =
                (b < table_len) ? block_tables[static_cast<size_t>(row) * table_stride + b] : -1;
            row_elem[i] =
                (p < 0 || p >= max_num_blocks)
                    ? -1
                    : static_cast<int>((static_cast<size_t>(p) * block_size + r) * kv_dim);
        }
        __syncthreads();

        // Step 1: scores。生产是逐 half 标量 load；本原型只对齐 16B 向量 load，
        // 解包后仍按 d 升序累加，因此每个 token 的 FP32 操作顺序不变。
        for (int i = tid; i < tile_size; i += nthreads) {
            const int   e = row_elem[i];
            const half *k_pos = (e < 0) ? zero_row : k_base + e;
            float       score;
            if (head_dim == HEAD_DIM) {
                score = proto_qk_dot_vec8(q_smem, k_pos, head_dim);
            } else {
                score = proto_qk_dot_scalar(q_smem, k_pos, head_dim);
            }
            scores[i] = score * scale;
        }
        __syncthreads();

        float m_tile = -FLT_MAX;
        for (int i = tid; i < tile_size; i += nthreads) {
            m_tile = fmaxf(m_tile, scores[i]);
        }
        m_tile = proto_block_reduce_max(m_tile, red, nthreads);

        const float m_new = fmaxf(running_max, m_tile);
        const float old_rescale = __expf(running_max - m_new);

        float sum_tile = 0.0f;
        for (int i = tid; i < tile_size; i += nthreads) {
            sum_tile += __expf(scores[i] - m_new);
        }
        sum_tile = proto_block_reduce_sum(sum_tile, red, nthreads);

        running_sum = running_sum * old_rescale + sum_tile;

        // Step 4 完全保留生产标量 V 路径，避免把两个变量混进第一轮原型。
        for (int d = tid; d < head_dim; d += nthreads) {
            float partial_acc = 0.0f;
            for (int i = 0; i < tile_size; ++i) {
                const int   e = row_elem[i];
                const half *v_pos = (e < 0) ? zero_row : v_base + e;
                partial_acc += __expf(scores[i] - m_new) * __half2float(v_pos[d]);
            }
            out_acc[d] = out_acc[d] * old_rescale + partial_acc;
        }

        running_max = m_new;
        __syncthreads();
    }

    if (tid == 0) {
        pb[0] = running_max;
        pb[1] = running_sum;
    }
    for (int d = tid; d < head_dim; d += nthreads) {
        pb[2 + d] = out_acc[d];
    }
}

// combine 与生产 attention_splitkv_combine_batch_kernel 同构，复制仅为让原型可独立运行。
__global__ void proto_splitkv_combine_batch_kernel(const float *__restrict__ partial,
                                                   half *__restrict__ output, int head_dim,
                                                   int num_splits) {
    const int    row = blockIdx.y;
    const int    q_head = blockIdx.x;
    const int    tid = threadIdx.x;
    const int    nthreads = blockDim.x;
    const int    stride = 2 + head_dim;
    const float *base = partial + (static_cast<size_t>(row) * gridDim.x * num_splits +
                                   static_cast<size_t>(q_head) * num_splits) *
                                      stride;
    float M = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s)
        M = fmaxf(M, base[static_cast<size_t>(s) * stride]);
    float L = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float m = base[static_cast<size_t>(s) * stride];
        const float w = (m == M) ? 1.0f : __expf(m - M);
        L += base[static_cast<size_t>(s) * stride + 1] * w;
    }
    const float inv_sum = 1.0f / (L + 1e-9f);
    half       *o = output + (static_cast<size_t>(row) * gridDim.x + q_head) * head_dim;
    for (int d = tid; d < head_dim; d += nthreads) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float m = base[static_cast<size_t>(s) * stride];
            const float w = (m == M) ? 1.0f : __expf(m - M);
            acc += base[static_cast<size_t>(s) * stride + 2 + d] * w;
        }
        o[d] = __float2half(acc * inv_sum);
    }
}

void proto_attention_decode_paged_splitkv_batch(
    const half *query, const half *k_pool_layer, const half *v_pool_layer, const int *block_tables,
    half *output, float scale, int batch, int num_q_heads, int num_kv_heads, int head_dim,
    const int *device_visible_tokens, int block_size, int max_num_blocks, int table_len,
    int table_stride, float *partial_workspace, int num_splits, cudaStream_t stream) {
    ProtoSmemLayout layout{};
    const size_t    shared_size = static_cast<size_t>(layout.total_bytes()) + TILE * sizeof(int) +
                               static_cast<size_t>(head_dim) * sizeof(half);
    dim3 grid(static_cast<unsigned>(num_q_heads), static_cast<unsigned>(num_splits),
              static_cast<unsigned>(batch));
    attention_decode_paged_splitkv_batch_kvec_kernel<<<grid, 128, shared_size, stream>>>(
        query, k_pool_layer, v_pool_layer, block_tables, output, scale, num_q_heads, num_kv_heads,
        head_dim, device_visible_tokens, block_size, max_num_blocks, table_len, table_stride,
        partial_workspace, num_splits);
    dim3 cgrid(static_cast<unsigned>(num_q_heads), static_cast<unsigned>(batch));
    proto_splitkv_combine_batch_kernel<<<cgrid, 128, 0, stream>>>(partial_workspace, output,
                                                                  head_dim, num_splits);
}

struct BenchState {
    int          B;
    int          num_splits;
    int          num_q_heads = 14;
    int          num_kv_heads = 2;
    int          head_dim = HEAD_DIM;
    int          kv_dim = 2 * HEAD_DIM;
    int          q_dim = 14 * HEAD_DIM;
    int          block_size = 16;
    int          seq_len = 460;
    int          blocks_per_seq = (460 + 15) / 16;
    int          max_num_blocks = 35 * 8;
    int          table_stride = 35;
    int          LAYERS = 24;
    float        scale = 0.125f;
    size_t       layer_stride;
    half        *k_pool = nullptr;
    half        *v_pool = nullptr;
    half        *q_buf = nullptr;
    half        *out_prod = nullptr;
    half        *out_vec = nullptr;
    int         *block_table = nullptr;
    int         *decode_len = nullptr;
    float       *partial_prod = nullptr;
    float       *partial_vec = nullptr;
    cudaStream_t stream = nullptr;

    BenchState(int b, int splits) : B(b), num_splits(splits) {
        layer_stride = static_cast<size_t>(max_num_blocks) * block_size * kv_dim;
        CK(cudaMalloc(&k_pool, static_cast<size_t>(LAYERS) * layer_stride * sizeof(half)));
        CK(cudaMalloc(&v_pool, static_cast<size_t>(LAYERS) * layer_stride * sizeof(half)));
        CK(cudaMalloc(&q_buf, static_cast<size_t>(B) * q_dim * sizeof(half)));
        CK(cudaMalloc(&out_prod, static_cast<size_t>(B) * q_dim * sizeof(half)));
        CK(cudaMalloc(&out_vec, static_cast<size_t>(B) * q_dim * sizeof(half)));
        CK(cudaMalloc(&block_table, static_cast<size_t>(B) * table_stride * sizeof(int)));
        CK(cudaMalloc(&decode_len, static_cast<size_t>(B) * sizeof(int)));
        const size_t partial_floats =
            static_cast<size_t>(B) * num_q_heads * num_splits * (2 + head_dim);
        CK(cudaMalloc(&partial_prod, partial_floats * sizeof(float)));
        CK(cudaMalloc(&partial_vec, partial_floats * sizeof(float)));
        CK(cudaStreamCreate(&stream));
    }

    ~BenchState() {
        cudaFree(k_pool);
        cudaFree(v_pool);
        cudaFree(q_buf);
        cudaFree(out_prod);
        cudaFree(out_vec);
        cudaFree(block_table);
        cudaFree(decode_len);
        cudaFree(partial_prod);
        cudaFree(partial_vec);
        if (stream) cudaStreamDestroy(stream);
    }

    void fill() {
        std::srand(20261130);
        std::vector<half> h(layer_stride);
        for (int l = 0; l < LAYERS; ++l) {
            for (auto &x : h)
                x = __float2half((std::rand() % 200 - 100) / 500.0f);
            CK(cudaMemcpy(k_pool + static_cast<size_t>(l) * layer_stride, h.data(),
                          layer_stride * sizeof(half), cudaMemcpyHostToDevice));
            for (auto &x : h)
                x = __float2half((std::rand() % 200 - 100) / 500.0f);
            CK(cudaMemcpy(v_pool + static_cast<size_t>(l) * layer_stride, h.data(),
                          layer_stride * sizeof(half), cudaMemcpyHostToDevice));
        }
        std::vector<half> hq(static_cast<size_t>(B) * q_dim);
        for (auto &x : hq)
            x = __float2half((std::rand() % 200 - 100) / 500.0f);
        CK(cudaMemcpy(q_buf, hq.data(), hq.size() * sizeof(half), cudaMemcpyHostToDevice));

        std::vector<int> h_bt(static_cast<size_t>(B) * table_stride);
        for (int s = 0; s < B; ++s) {
            for (int b = 0; b < table_stride; ++b)
                h_bt[s * table_stride + b] = s * 35 + b;
        }
        CK(cudaMemcpy(block_table, h_bt.data(), h_bt.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int> h_len(B, seq_len);
        CK(cudaMemcpy(decode_len, h_len.data(), h_len.size() * sizeof(int),
                      cudaMemcpyHostToDevice));
    }

    void run_prod_layer(int layer, cudaStream_t st) {
        attention_decode_paged_splitkv_batch(
            q_buf, k_pool + static_cast<size_t>(layer) * layer_stride,
            v_pool + static_cast<size_t>(layer) * layer_stride, block_table, out_prod, scale, B,
            num_q_heads, num_kv_heads, head_dim, decode_len, block_size, max_num_blocks,
            blocks_per_seq, table_stride, partial_prod, num_splits, st);
    }

    void run_vec_layer(int layer, cudaStream_t st) {
        proto_attention_decode_paged_splitkv_batch(
            q_buf, k_pool + static_cast<size_t>(layer) * layer_stride,
            v_pool + static_cast<size_t>(layer) * layer_stride, block_table, out_vec, scale, B,
            num_q_heads, num_kv_heads, head_dim, decode_len, block_size, max_num_blocks,
            blocks_per_seq, table_stride, partial_vec, num_splits, st);
    }

    void run_prod_step() {
        for (int l = 0; l < LAYERS; ++l)
            run_prod_layer(l, stream);
    }

    void run_vec_step() {
        for (int l = 0; l < LAYERS; ++l)
            run_vec_layer(l, stream);
    }
};

float time_graph(cudaGraphExec_t gexec, cudaStream_t stream, int reps) {
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (int i = 0; i < 3; ++i)
        CK(cudaGraphLaunch(gexec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < reps; ++i)
        CK(cudaGraphLaunch(gexec, stream));
    CK(cudaEventRecord(ev1, stream));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    return ms * 1000.0f / reps;
}

int main(int argc, char **argv) {
    const int  B = argc > 1 ? std::atoi(argv[1]) : 8;
    const int  num_splits = argc > 2 ? std::atoi(argv[2]) : 8;
    BenchState s(B, num_splits);
    s.fill();

    // bitwise：先各跑一层，同时对照 partial 与最终 output。partial 是中间三元组，
    // 若它逐位相同，最终 output 相同不是偶然容差命中。
    s.run_prod_layer(0, s.stream);
    s.run_vec_layer(0, s.stream);
    CK(cudaStreamSynchronize(s.stream));
    const size_t partial_floats =
        static_cast<size_t>(B) * s.num_q_heads * num_splits * (2 + s.head_dim);
    std::vector<float> hp(partial_floats), hv(partial_floats);
    CK(cudaMemcpy(hp.data(), s.partial_prod, partial_floats * sizeof(float),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), s.partial_vec, partial_floats * sizeof(float),
                  cudaMemcpyDeviceToHost));
    int   bad_bits = 0;
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < partial_floats; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &hp[i], sizeof(float));
        std::memcpy(&b, &hv[i], sizeof(float));
        if (a != b) ++bad_bits;
        const float d = hp[i] > hv[i] ? hp[i] - hv[i] : hv[i] - hp[i];
        if (d > max_abs_diff) max_abs_diff = d;
    }
    std::vector<half> ho_p(static_cast<size_t>(B) * s.q_dim),
        ho_v(static_cast<size_t>(B) * s.q_dim);
    CK(cudaMemcpy(ho_p.data(), s.out_prod, ho_p.size() * sizeof(half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_v.data(), s.out_vec, ho_v.size() * sizeof(half), cudaMemcpyDeviceToHost));
    int bad_out = 0;
    for (size_t i = 0; i < ho_p.size(); ++i) {
        if (std::memcmp(&ho_p[i], &ho_v[i], sizeof(half)) != 0) ++bad_out;
    }
    std::printf("bitwise partial bad=%d/%zu maxabsdiff=%g output_bad=%d/%zu\n", bad_bits,
                partial_floats, max_abs_diff, bad_out, ho_p.size());

    // CUDA Graph capture：两臂各自 capture 24 层 step，交替计时。
    s.run_prod_step();
    s.run_vec_step();
    CK(cudaStreamSynchronize(s.stream));

    cudaGraph_t     graph_prod, graph_vec;
    cudaGraphExec_t ge_prod, ge_vec;
    CK(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeGlobal));
    s.run_prod_step();
    CK(cudaStreamEndCapture(s.stream, &graph_prod));
    CK(cudaGraphInstantiate(&ge_prod, graph_prod, nullptr, nullptr, 0));

    CK(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeGlobal));
    s.run_vec_step();
    CK(cudaStreamEndCapture(s.stream, &graph_vec));
    CK(cudaGraphInstantiate(&ge_vec, graph_vec, nullptr, nullptr, 0));

    const int reps = 30;
    for (int round = 0; round < 4; ++round) {
        const float prod_us = time_graph(ge_prod, s.stream, reps);
        const float vec_us = time_graph(ge_vec, s.stream, reps);
        std::printf("round%d prod=%.1fus vec8=%.1fus delta=%+.2f%%\n", round, prod_us, vec_us,
                    100.0 * (vec_us - prod_us) / prod_us);
    }
    for (int round = 0; round < 2; ++round) {
        const float vec_us = time_graph(ge_vec, s.stream, reps);
        const float prod_us = time_graph(ge_prod, s.stream, reps);
        std::printf("reverse%d vec8=%.1fus prod=%.1fus delta=%+.2f%%\n", round, vec_us, prod_us,
                    100.0 * (vec_us - prod_us) / prod_us);
    }

    CK(cudaGraphExecDestroy(ge_prod));
    CK(cudaGraphExecDestroy(ge_vec));
    CK(cudaGraphDestroy(graph_prod));
    CK(cudaGraphDestroy(graph_vec));
    return bad_bits == 0 ? 0 : 2;
}
