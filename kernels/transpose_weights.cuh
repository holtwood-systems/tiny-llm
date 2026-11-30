#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tiny_llm {
namespace kernels {

// 转置 kernel：为 M==1 decode 快路径构建 [cols, rows] 权重布局。
//
// data: [rows, cols] -> data_t: [cols, rows]，按元素并行。
// 布局推导（与 w8a16_matmul_m1_transposed_kernel 一致）：
//   src[idx] (row-major [rows, cols])  ->  dst[src_col * rows + src_row]
void transpose_int8(const int8_t *src, int8_t *dst, int rows, int cols, cudaStream_t stream = 0);

// 列内置换转置：rows%128==0 时 dst 为列内置换布局（列内连续 4 字节对应
// k = lane+32*(4g+j)，供 small-M 向量化解码 kernel bitwise 加载）；
// rows%128!=0 时退化为与 transpose_int8 相同的标准布局。消费端按同一
// rows%128 规则推导布局，两侧一致。scales 布局不受影响（无需置换版本）。
void transpose_int8_permuted(const int8_t *src, int8_t *dst, int rows, int cols,
                             cudaStream_t stream = 0);

// scales: [scale_rows, cols] -> scales_t: [cols, scale_rows]
void transpose_scales(const half *src, half *dst, int scale_rows, int cols,
                      cudaStream_t stream = 0);

// fp16 权重转置：src [rows, cols] -> dst [cols, rows]
void transpose_fp16(const half *src, half *dst, int rows, int cols, cudaStream_t stream = 0);

} // namespace kernels
} // namespace tiny_llm
