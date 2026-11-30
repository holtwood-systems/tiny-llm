#include "transpose_weights.cuh"

namespace tiny_llm {
namespace kernels {

namespace {

// Generic elementwise transpose kernel: src is [rows, cols] row-major,
// dst becomes [cols, rows] row-major.
template <typename T>
__global__ void transpose_kernel(const T *__restrict__ src, T *__restrict__ dst, int rows,
                                 int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;

    const size_t src_row = idx / cols;
    const size_t src_col = idx % cols;
    dst[src_col * static_cast<size_t>(rows) + src_row] = src[idx];
}

// 列内置置换转置 kernel：dst[col * rows + permutedPos(row)] = src[row * cols + col]。
// 置换定义（rows%128==0 时恰好平铺，为双射）：
//   pos(r) = (r & ~127) | ((r & 31) << 2) | ((r >> 5) & 3)
// 效果：dst 列内连续 4 字节（位置 128g+4lane .. +3）依次对应逻辑
// k = lane+32*(4g+j)（j=0..3）——供 small-M 向量化解码 kernel 用 uint32 加载
// 取得与原 stride-32 lane 分配完全一致的 k 序列（bitwise 语义保持）。
__global__ void transpose_permuted_kernel(const int8_t *__restrict__ src,
                                          int8_t *__restrict__ dst, int rows, int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;

    const size_t src_row = idx / cols;
    const size_t src_col = idx % cols;
    const size_t r = src_row;
    const size_t pos = (r & ~static_cast<size_t>(127)) | ((r & 31) << 2) | ((r >> 5) & 3);
    dst[src_col * static_cast<size_t>(rows) + pos] = src[idx];
}

} // namespace

void transpose_int8(const int8_t *src, int8_t *dst, int rows, int cols, cudaStream_t stream) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(rows) * cols;
    const int    block = 256;
    const int    grid = static_cast<int>((total + block - 1) / block);
    transpose_kernel<<<grid, block, 0, stream>>>(src, dst, rows, cols);
}

// rows%128==0 时输出列内置换布局，否则与 transpose_int8 完全相同的标准布局。
// 调用方（decode 快路径 kernel 调度）按同一 rows%128 规则推导布局，两侧天然一致。
void transpose_int8_permuted(const int8_t *src, int8_t *dst, int rows, int cols,
                             cudaStream_t stream) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (rows % 128 != 0) {
        transpose_int8(src, dst, rows, cols, stream);
        return;
    }
    const size_t total = static_cast<size_t>(rows) * cols;
    const int    block = 256;
    const int    grid = static_cast<int>((total + block - 1) / block);
    transpose_permuted_kernel<<<grid, block, 0, stream>>>(src, dst, rows, cols);
}


void transpose_scales(const half *src, half *dst, int scale_rows, int cols, cudaStream_t stream) {
    if (!src || !dst || scale_rows <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(scale_rows) * cols;
    const int    block = 256;
    const int    grid = static_cast<int>((total + block - 1) / block);
    transpose_kernel<<<grid, block, 0, stream>>>(src, dst, scale_rows, cols);
}

void transpose_fp16(const half *src, half *dst, int rows, int cols, cudaStream_t stream) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(rows) * cols;
    const int    block = 256;
    const int    grid = static_cast<int>((total + block - 1) / block);
    transpose_kernel<<<grid, block, 0, stream>>>(src, dst, rows, cols);
}

} // namespace kernels
} // namespace tiny_llm
