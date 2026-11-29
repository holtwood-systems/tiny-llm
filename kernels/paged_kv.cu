#include "paged_kv.cuh"

namespace tiny_llm {
namespace kernels {

namespace {

// 把连续 [num_tokens, chunk_dim] 的 src 按块表散布到 pool。
// 绝对位置 = position + t；块内偏移 = abs % block_size；
// pool 传入的是"本层"指针（调用方负责 layer 偏移）。
__global__ void paged_scatter_blocks_kernel(const half *__restrict__ src, half *__restrict__ pool,
                                            const int *__restrict__ block_table, int num_tokens,
                                            int position, int block_size, int chunk_dim,
                                            int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * chunk_dim;
    if (idx >= total) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int abs = position + t;
    int b = abs / block_size;
    int block_id = block_table[b];
    // 块 id 值域防护：坏块表（调用方 bug/恶意输入）不得越界写 pool
    if (block_id < 0 || block_id >= max_num_blocks) return;
    int within = abs - b * block_size;
    pool[((size_t)block_id * block_size + within) * chunk_dim + c] = src[idx];
}

// 从块表把 [visible_tokens, chunk_dim] 连续读回 dst。
__global__ void paged_gather_blocks_kernel(half *__restrict__ dst, const half *__restrict__ pool,
                                           const int *__restrict__ block_table, int visible_tokens,
                                           int block_size, int chunk_dim, int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = visible_tokens * chunk_dim;
    if (idx >= total) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int b = t / block_size;
    int block_id = block_table[b];
    // 块 id 值域防护：越界读会触发 illegal address 毒化整个上下文，写 0 兜底
    if (block_id < 0 || block_id >= max_num_blocks) {
        dst[idx] = __float2half(0.0f);
        return;
    }
    int within = t - b * block_size;
    dst[idx] = pool[((size_t)block_id * block_size + within) * chunk_dim + c];
}

// ── device 参数变体（CUDA Graph 可重放）──────────────────────────────
// 位置/可见长度从 device int 读取：graph 捕获固化的是指针而非数值，
// 重放时每步的新值经 H2D 更新生效。launch grid 按 max_visible_tokens
// 满配发射，kernel 内按 *visible_dev 早退，多余的线程块空转返回。

__global__ void paged_scatter_blocks_dev_kernel(const half *__restrict__ src,
                                                half *__restrict__ pool,
                                                const int *__restrict__ block_table, int num_tokens,
                                                const int *__restrict__ position_dev,
                                                int block_size, int chunk_dim, int max_num_blocks) {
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
    pool[((size_t)block_id * block_size + within) * chunk_dim + c] = src[idx];
}

__global__ void paged_gather_blocks_dev_kernel(half *__restrict__ dst,
                                               const half *__restrict__ pool,
                                               const int *__restrict__ block_table,
                                               const int *__restrict__ visible_dev, int block_size,
                                               int chunk_dim, int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // grid 按 max_visible_tokens 满配发射；实际可见长度从 device 读。
    if (idx >= (*visible_dev) * chunk_dim) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int b = t / block_size;
    int block_id = block_table[b];
    if (block_id < 0 || block_id >= max_num_blocks) {
        dst[idx] = __float2half(0.0f);
        return;
    }
    int within = t - b * block_size;
    dst[idx] = pool[((size_t)block_id * block_size + within) * chunk_dim + c];
}

__global__ void paged_scatter_blocks_kv_kernel(const half *__restrict__ src_k,
                                               half *__restrict__ pool_k,
                                               const half *__restrict__ src_v,
                                               half *__restrict__ pool_v,
                                               const int *__restrict__ block_table,
                                               int num_tokens, int position, int block_size,
                                               int chunk_dim, int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * chunk_dim;
    if (idx >= total) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int abs = position + t;
    int b = abs / block_size;
    int block_id = block_table[b];
    if (block_id < 0 || block_id >= max_num_blocks) return;
    int within = abs - b * block_size;
    const size_t dst = ((size_t)block_id * block_size + within) * chunk_dim + c;
    pool_k[dst] = src_k[idx];
    pool_v[dst] = src_v[idx];
}

__global__ void paged_scatter_blocks_kv_dev_kernel(const half *__restrict__ src_k,
                                                   half *__restrict__ pool_k,
                                                   const half *__restrict__ src_v,
                                                   half *__restrict__ pool_v,
                                                   const int *__restrict__ block_table,
                                                   int num_tokens,
                                                   const int *__restrict__ position_dev,
                                                   int block_size, int chunk_dim,
                                                   int max_num_blocks) {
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


__global__ void paged_scatter_blocks_kv_batch_dev_kernel(
    const half *__restrict__ src_k, half *__restrict__ pool_k, const half *__restrict__ src_v,
    half *__restrict__ pool_v, const int *__restrict__ block_tables, int batch,
    int block_table_stride, const int *__restrict__ positions_dev, int block_size, int chunk_dim,
    int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * chunk_dim) return;
    int r = idx / chunk_dim;
    int c = idx - r * chunk_dim;
    int abs = positions_dev[r];
    int b = abs / block_size;
    int block_id = block_tables[static_cast<size_t>(r) * block_table_stride + b];
    if (block_id < 0 || block_id >= max_num_blocks) return;
    int within = abs - b * block_size;
    const size_t dst = ((size_t)block_id * block_size + within) * chunk_dim + c;
    pool_k[dst] = src_k[idx];
    pool_v[dst] = src_v[idx];
}

__global__ void paged_gather_blocks_kv_kernel(half *__restrict__ dst_k,
                                              const half *__restrict__ pool_k,
                                              half *__restrict__ dst_v,
                                              const half *__restrict__ pool_v,
                                              const int *__restrict__ block_table,
                                              int visible_tokens, int block_size, int chunk_dim,
                                              int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= visible_tokens * chunk_dim) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int b = t / block_size;
    int block_id = block_table[b];
    if (block_id < 0 || block_id >= max_num_blocks) {
        dst_k[idx] = __float2half(0.0f);
        dst_v[idx] = __float2half(0.0f);
        return;
    }
    int within = t - b * block_size;
    const size_t src = ((size_t)block_id * block_size + within) * chunk_dim + c;
    dst_k[idx] = pool_k[src];
    dst_v[idx] = pool_v[src];
}

__global__ void paged_gather_blocks_kv_dev_kernel(half *__restrict__ dst_k,
                                                  const half *__restrict__ pool_k,
                                                  half *__restrict__ dst_v,
                                                  const half *__restrict__ pool_v,
                                                  const int *__restrict__ block_table,
                                                  const int *__restrict__ visible_dev,
                                                  int block_size, int chunk_dim,
                                                  int max_num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (*visible_dev) * chunk_dim) return;
    int t = idx / chunk_dim;
    int c = idx - t * chunk_dim;
    int b = t / block_size;
    int block_id = block_table[b];
    if (block_id < 0 || block_id >= max_num_blocks) {
        dst_k[idx] = __float2half(0.0f);
        dst_v[idx] = __float2half(0.0f);
        return;
    }
    int within = t - b * block_size;
    const size_t src = ((size_t)block_id * block_size + within) * chunk_dim + c;
    dst_k[idx] = pool_k[src];
    dst_v[idx] = pool_v[src];
}

} // namespace

void paged_scatter_blocks(const half *src, half *pool, const int *block_table, int num_tokens,
                          int position, int block_size, int chunk_dim, int max_num_blocks,
                          cudaStream_t stream) {
    if (src == nullptr || pool == nullptr || block_table == nullptr || num_tokens <= 0 ||
        block_size <= 0 || chunk_dim <= 0 || max_num_blocks <= 0) {
        return;
    }
    const int total = num_tokens * chunk_dim;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    paged_scatter_blocks_kernel<<<grid, block, 0, stream>>>(
        src, pool, block_table, num_tokens, position, block_size, chunk_dim, max_num_blocks);
}

void paged_gather_blocks(half *dst, const half *pool, const int *block_table, int visible_tokens,
                         int block_size, int chunk_dim, int max_num_blocks, cudaStream_t stream) {
    if (dst == nullptr || pool == nullptr || block_table == nullptr || visible_tokens <= 0 ||
        block_size <= 0 || chunk_dim <= 0 || max_num_blocks <= 0) {
        return;
    }
    const int total = visible_tokens * chunk_dim;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    paged_gather_blocks_kernel<<<grid, block, 0, stream>>>(dst, pool, block_table, visible_tokens,
                                                           block_size, chunk_dim, max_num_blocks);
}

// device 参数变体：供 CUDA Graph 捕获的 decode 路径使用。
// scatter 的起始位置从 position_dev 读取；gather 按 max_visible_tokens
// 满配发射、kernel 内按 *visible_dev 早退（grid 必须固定才可捕获）。
void paged_scatter_blocks_dev(const half *src, half *pool, const int *block_table, int num_tokens,
                              const int *position_dev, int block_size, int chunk_dim,
                              int max_num_blocks, cudaStream_t stream) {
    if (src == nullptr || pool == nullptr || block_table == nullptr || position_dev == nullptr ||
        num_tokens <= 0 || block_size <= 0 || chunk_dim <= 0 || max_num_blocks <= 0) {
        return;
    }
    const int total = num_tokens * chunk_dim;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    paged_scatter_blocks_dev_kernel<<<grid, block, 0, stream>>>(
        src, pool, block_table, num_tokens, position_dev, block_size, chunk_dim, max_num_blocks);
}

void paged_gather_blocks_dev(half *dst, const half *pool, const int *block_table,
                             const int *visible_dev, int block_size, int chunk_dim,
                             int max_num_blocks, int max_visible_tokens, cudaStream_t stream) {
    if (dst == nullptr || pool == nullptr || block_table == nullptr || visible_dev == nullptr ||
        block_size <= 0 || chunk_dim <= 0 || max_num_blocks <= 0 || max_visible_tokens <= 0) {
        return;
    }
    const int total = max_visible_tokens * chunk_dim;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    paged_gather_blocks_dev_kernel<<<grid, block, 0, stream>>>(
        dst, pool, block_table, visible_dev, block_size, chunk_dim, max_num_blocks);
}

void paged_scatter_blocks_kv(const half *src_k, half *pool_k, const half *src_v, half *pool_v,
                             const int *block_table, int num_tokens, int position, int block_size,
                             int chunk_dim, int max_num_blocks, cudaStream_t stream) {
    if (src_k == nullptr || pool_k == nullptr || src_v == nullptr || pool_v == nullptr ||
        block_table == nullptr || num_tokens <= 0 || block_size <= 0 || chunk_dim <= 0 ||
        max_num_blocks <= 0) {
        return;
    }
    const int total = num_tokens * chunk_dim;
    const int block = 256;
    paged_scatter_blocks_kv_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        src_k, pool_k, src_v, pool_v, block_table, num_tokens, position, block_size, chunk_dim,
        max_num_blocks);
}

void paged_scatter_blocks_kv_dev(const half *src_k, half *pool_k, const half *src_v, half *pool_v,
                                 const int *block_table, int num_tokens,
                                 const int *position_dev, int block_size, int chunk_dim,
                                 int max_num_blocks, cudaStream_t stream) {
    if (src_k == nullptr || pool_k == nullptr || src_v == nullptr || pool_v == nullptr ||
        block_table == nullptr || position_dev == nullptr || num_tokens <= 0 || block_size <= 0 ||
        chunk_dim <= 0 || max_num_blocks <= 0) {
        return;
    }
    const int total = num_tokens * chunk_dim;
    const int block = 256;
    paged_scatter_blocks_kv_dev_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        src_k, pool_k, src_v, pool_v, block_table, num_tokens, position_dev, block_size, chunk_dim,
        max_num_blocks);
}


void paged_scatter_blocks_kv_batch_dev(const half *src_k, half *pool_k, const half *src_v,
                                       half *pool_v, const int *block_tables, int batch,
                                       int block_table_stride, const int *positions_dev,
                                       int block_size, int chunk_dim, int max_num_blocks,
                                       cudaStream_t stream) {
    if (src_k == nullptr || pool_k == nullptr || src_v == nullptr || pool_v == nullptr ||
        block_tables == nullptr || positions_dev == nullptr || batch <= 0 ||
        block_table_stride <= 0 || block_size <= 0 || chunk_dim <= 0 || max_num_blocks <= 0) {
        return;
    }
    const int total = batch * chunk_dim;
    const int block = 256;
    paged_scatter_blocks_kv_batch_dev_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        src_k, pool_k, src_v, pool_v, block_tables, batch, block_table_stride, positions_dev,
        block_size, chunk_dim, max_num_blocks);
}

void paged_gather_blocks_kv(half *dst_k, const half *pool_k, half *dst_v, const half *pool_v,
                            const int *block_table, int visible_tokens, int block_size,
                            int chunk_dim, int max_num_blocks, cudaStream_t stream) {
    if (dst_k == nullptr || pool_k == nullptr || dst_v == nullptr || pool_v == nullptr ||
        block_table == nullptr || visible_tokens <= 0 || block_size <= 0 || chunk_dim <= 0 ||
        max_num_blocks <= 0) return;
    const int total = visible_tokens * chunk_dim;
    const int block = 256;
    paged_gather_blocks_kv_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        dst_k, pool_k, dst_v, pool_v, block_table, visible_tokens, block_size, chunk_dim,
        max_num_blocks);
}

void paged_gather_blocks_kv_dev(half *dst_k, const half *pool_k, half *dst_v, const half *pool_v,
                                const int *block_table, const int *visible_dev, int block_size,
                                int chunk_dim, int max_num_blocks, int max_visible_tokens,
                                cudaStream_t stream) {
    if (dst_k == nullptr || pool_k == nullptr || dst_v == nullptr || pool_v == nullptr ||
        block_table == nullptr || visible_dev == nullptr || block_size <= 0 || chunk_dim <= 0 ||
        max_num_blocks <= 0 || max_visible_tokens <= 0) return;
    const int total = max_visible_tokens * chunk_dim;
    const int block = 256;
    paged_gather_blocks_kv_dev_kernel<<<(total + block - 1) / block, block, 0, stream>>>(
        dst_k, pool_k, dst_v, pool_v, block_table, visible_dev, block_size, chunk_dim,
        max_num_blocks);
}

} // namespace kernels
} // namespace tiny_llm
