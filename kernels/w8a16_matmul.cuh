#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tiny_llm {
namespace kernels {

// 诊断开关：强制 reference kernel（区分 tiled kernel 与权重/上层逻辑问题）
extern bool g_force_reference;

// Kernel configuration constants
constexpr int WARP_SIZE = 32;
constexpr int TILE_K = 32; // Reduction tile size

// W8A16 Matrix Multiplication
// Computes: output = input @ dequant(weight, scales)
// Where:
//   input:  [M, K] FP16 activations
//   weight: [K, N] INT8 quantized weights
//   scales: [K/group_size, N] FP16 scale factors
//   output: [M, N] FP16 result

void w8a16_matmul(const half *__restrict__ input,    // [M, K] FP16
                  const int8_t *__restrict__ weight, // [K, N] INT8
                  const half *__restrict__ scales,   // [K/group_size, N] FP16
                  half *__restrict__ output,         // [M, N] FP16
                  int M, int N, int K, int group_size, cudaStream_t stream = 0);

// M==1 decode 快路径的重载：额外接收 [N, K] 转置权重布局（weight_t/scales_t）。
// 传入非空指针时，M==1 分支走 coalesced 转置 kernel；否则回退旧 m1 kernel。
void w8a16_matmul(const half *__restrict__ input,      // [M, K] FP16
                  const int8_t *__restrict__ weight,   // [K, N] INT8
                  const half *__restrict__ scales,     // [K/group_size, N] FP16
                  const int8_t *__restrict__ weight_t, // [N, K] INT8（转置）
                  const half *__restrict__ scales_t,   // [N, K/group_size] FP16（转置）
                  half *__restrict__ output,           // [M, N] FP16
                  int M, int N, int K, int group_size, cudaStream_t stream = 0);

// 共享输入的 small-M 融合投影（转置权重专用）。Q/K/V 或 gate/up 的每个输出列
// 仍由一个 warp 按 small-M kernel 的同一 k 维顺序归约；只是把多个矩阵的列放入
// 一个扁平 column space，以提高小 N 投影在 batch decode 中的并行度。
// 返回 true 表示已发射 fused kernel；M 非 {2,4,8}、尺寸非法或任一转置指针缺失时
// 返回 false，调用方必须保留逐投影 fallback。
bool w8a16_matmul3_same_input_transposed(const half *input, const int8_t *weight0_t,
                                         const half *scales0_t, half *output0, int n0,
                                         const int8_t *weight1_t, const half *scales1_t,
                                         half *output1, int n1, const int8_t *weight2_t,
                                         const half *scales2_t, half *output2, int n2, int M, int K,
                                         int group_size, cudaStream_t stream = 0);
bool w8a16_matmul2_same_input_transposed(const half *input, const int8_t *weight0_t,
                                         const half *scales0_t, half *output0, int n0,
                                         const int8_t *weight1_t, const half *scales1_t,
                                         half *output1, int n1, int M, int K, int group_size,
                                         cudaStream_t stream = 0);

// lane-permuted input variant of the fused Q/K/V projection. input_p must use
// the same lane permutation as the permuted weight columns. The flat column
// mapping, per-lane k subset, accumulation order, warp reduction, and final
// half round are identical to the standard-input fused kernel; only the
// activation read pattern changes. Restricted to cc 12.x and M∈{4,8};
// unsupported cases return false so callers can keep the standard-input path.
bool w8a16_matmul3_same_input_laneinput_permuted(const half *input_p, const int8_t *weight0_t,
                                                 const half *scales0_t, half *output0, int n0,
                                                 const int8_t *weight1_t, const half *scales1_t,
                                                 half *output1, int n1, const int8_t *weight2_t,
                                                 const half *scales2_t, half *output2, int n2,
                                                 int M, int K, int group_size,
                                                 cudaStream_t stream = 0);

// gate/up small-M 投影与 SiLU-mul epilogue 的融合变体。仅在 cc 12.x、fast permuted
// conforming 形状（M∈{1,2,4,8}、K%128==0、group_size%128==0）且转置/置换指针齐全时
// 发射；output 只写 silu(gate)*up 的最终 gate 结果，不写 raw gate/up scratch。
// 语义等价于 fused gate/up GEMV（含 half round-trip）后再执行 silu_mul_inplace。
bool w8a16_matmul2_silu_mul_same_input_permuted(const half *input, const int8_t *gate_weight_t,
                                                const half   *gate_scales_t,
                                                const int8_t *up_weight_t, const half *up_scales_t,
                                                half *output, int N, int M, int K, int group_size,
                                                cudaStream_t stream = 0);

// 双写变体：output 仍保持 standard [M,N]，同时把同一个已 round 的 half 结果按
// small-M lane 置换布局写入 output_lane_permuted。第二输出只是纯布局副本，不改变
// standard output 的数值契约；要求 N%128==0 且两个输出指针不同。用于让 down
// projection 直接消费 lane-permuted input，避免独立 pack kernel。
bool w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
    const half *input, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_lane_permuted,
    int N, int M, int K, int group_size, cudaStream_t stream = 0);

// pair-write 变体：第二输出改用 256-k pair-wide 布局（同一 lane 的两个相邻
// 128-k group packet 连续排列），要求 N%256==0。数值 bit 与 dualwrite 完全相同，
// 只是布局供 pairinput down residual kernel 使用。
bool w8a16_matmul2_silu_mul_same_input_permuted_pairwrite(
    const half *input, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_permuted, int N,
    int M, int K, int group_size, cudaStream_t stream = 0);

// lane-permuted input variants of the fused gate/up+SiLU kernels. input_p must
// already use the same lane permutation as the permuted weight columns. Numerics
// are identical to the standard-input variants; only the activation read pattern
// changes. These entry points are restricted to cc 12.x and M∈{4,8}, where the
// vector input load has production evidence; unsupported cases return false.
bool w8a16_matmul2_silu_mul_same_input_laneinput_permuted(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, int N, int M, int K,
    int group_size, cudaStream_t stream = 0);

bool w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_lane_permuted,
    int N, int M, int K, int group_size, cudaStream_t stream = 0);

// laneinput + pair-write 变体：输入 activation 读取保持 128-k lane 布局，
// 第二输出写 256-k pair-wide 布局，要求 N%256==0。
bool w8a16_matmul2_silu_mul_same_input_laneinput_permuted_pairwrite(
    const half *input_p, const int8_t *gate_weight_t, const half *gate_scales_t,
    const int8_t *up_weight_t, const half *up_scales_t, half *output, half *output_permuted, int N,
    int M, int K, int group_size, cudaStream_t stream = 0);

// 列内置换布局专用入口（wo/w2 等非融合投影专用）。weight_t 必须来自
// transpose_int8_permuted：K%128==0 时按列内置换布局解读，fast path
// （gs%128==0 且 M∈{1,2,4,8}）走向量化 kernel，输出与标量 transposed 路径
// bitwise 相同；其余情形交回既有调度（行为见 .cu 注释）。
void w8a16_matmul_permuted(const half *__restrict__ input,      // [M, K] FP16
                           const int8_t *__restrict__ weight,   // [K, N] INT8
                           const half *__restrict__ scales,     // [K/group_size, N] FP16
                           const int8_t *__restrict__ weight_t, // [N, K] INT8（置换布局）
                           const half *__restrict__ scales_t,   // [N, K/group_size] FP16
                           half *__restrict__ output,           // [M, N] FP16
                           int M, int N, int K, int group_size, cudaStream_t stream = 0);

// 把标准 [M,K] FP16 activation 按 small-M lane 置换布局打包：
// output[m*K+pos(k)] = input[m*K+k]，pos 与 transpose_int8_permuted 的列内
// 置换相同。仅支持 K%128==0；返回 false 表示形状/指针不满足、未发射。
// 这是纯布局复制，不改变任何 half bit。
bool w8a16_pack_input_lane_permuted(const half *input, half *output, int M, int K,
                                    cudaStream_t stream = 0);

// 把标准 [M,K] FP16 activation 按 256-k pair-wide 布局打包：同一 lane 在相邻
// 两个 128-k group 中的两份 4-half packet 连续存放。仅支持 K%256==0；纯布局复制，
// 不改变任何 half bit。
bool w8a16_pack_input_pairwide(const half *input, half *output, int M, int K,
                               cudaStream_t stream = 0);

// FFN down projection 的 residual epilogue 变体：语义等价于
// w8a16_matmul_permuted(... -> tmp) + add_inplace(hidden, tmp)。
// GEMV 结果先按原契约 round 到 half，再以 fp32 加到 hidden 并 round 写回；
// 成功时只更新 hidden，不写独立 output/scratch。仅支持 fast permuted small-M
// 路径（M∈{1,2,4,8}、K%128==0、group_size%128==0、转置/置换指针齐全）；
// 不支持时返回 false，调用方必须回退原 matmul + add 链。
bool w8a16_matmul_permuted_residual(const half *__restrict__ input,    // [M, K] FP16
                                    const int8_t *__restrict__ weight, // [K, N] INT8
                                    const half *__restrict__ scales,   // [K/group_size, N] FP16
                                    const int8_t *__restrict__ weight_t, // [N, K] INT8（置换布局）
                                    const half *__restrict__ scales_t, // [N, K/group_size] FP16
                                    half *__restrict__ hidden,         // [M, N] FP16 in/out
                                    int M, int N, int K, int group_size, cudaStream_t stream = 0);

// lane-permuted input non-residual 变体：数值语义与 w8a16_matmul_permuted
// small-M fast path 完全相同，只是 input 已为 lane-permuted 布局。启用边界与
// residual 变体相同（cc 12.x、M∈{4,8}、K%128==0、group_size%128==0）；
// M=8 使用 split-M2（每列两 warp 各算 4 行）提高低 N 并行度，M=4 保留单 warp 路径；
// 不支持时返回 false，调用方必须回退 standard input。
bool w8a16_matmul_laneinput_permuted(const half *__restrict__ input_p, // [M, K] FP16，lane-permuted
                                     const int8_t *__restrict__ weight, // [K, N] INT8
                                     const half *__restrict__ scales,   // [K/group_size, N] FP16
                                     const int8_t *__restrict__ weight_t, // [N, K] INT8（置换布局）
                                     const half *__restrict__ scales_t, // [N, K/group_size] FP16
                                     half *__restrict__ output,         // [M, N] FP16
                                     int M, int N, int K, int group_size, cudaStream_t stream = 0);

// lane-permuted input 变体：input 必须已经由 w8a16_pack_input_lane_permuted
// 或等价 producer 按 K%128 列内 lane 布局写入。数值语义与
// w8a16_matmul_permuted_residual 完全相同；差异只是 kernel 用一次 8-byte
// 向量 load 取得每 lane 在 128-k 组内的 4 个 activation。仅在 cc 12.x 且
// M∈{4,8} 启用；M=1/2、非 conforming/其他架构返回 false，调用方必须保留标准 input 路径。
bool w8a16_matmul_laneinput_permuted_residual(
    const half *__restrict__ input_p,    // [M, K] FP16，lane-permuted
    const int8_t *__restrict__ weight,   // [K, N] INT8
    const half *__restrict__ scales,     // [K/group_size, N] FP16
    const int8_t *__restrict__ weight_t, // [N, K] INT8（置换布局）
    const half *__restrict__ scales_t,   // [N, K/group_size] FP16
    half *__restrict__ hidden,           // [M, N] FP16 in/out
    int M, int N, int K, int group_size, cudaStream_t stream = 0);

// pair-wide input residual 变体：数值语义与 laneinput/standard residual 完全相同；
// input_pw 必须为 256-k pair-wide 布局。差异只是每行每 256-k pair 用一次 16-byte
// load 取得同一 lane 的 8 个 activation。M=4/8 均使用 split-M2（每列两 warp 各算
// M/2 行）提高低 N 并行度，逐行 bitwise 契约不变。仅在 cc 12.x、M∈{4,8}、K%256==0
// 且 group_size%128==0 时启用；K%128==0 但不能整 pair 的形状由调用方回退 laneinput。
bool w8a16_matmul_pairinput_permuted_residual(
    const half *__restrict__ input_pw,   // [M, K] FP16，pair-wide permuted
    const int8_t *__restrict__ weight,   // [K, N] INT8
    const half *__restrict__ scales,     // [K/group_size, N] FP16
    const int8_t *__restrict__ weight_t, // [N, K] INT8（置换布局）
    const half *__restrict__ scales_t,   // [N, K/group_size] FP16
    half *__restrict__ hidden,           // [M, N] FP16 in/out
    int M, int N, int K, int group_size, cudaStream_t stream = 0);

// Reference implementation for testing (slower but correct)
void w8a16_matmul_reference(const half *input, const int8_t *weight, const half *scales,
                            half *output, int M, int N, int K, int group_size,
                            cudaStream_t stream = 0);

// FP16 matmul dispatch: 转置权重可走每行 coalesced 快路径；未提供转置权重时，
// M == 1 走 decode 快路径，其余回退到 reference kernel。
void fp16_matmul(const half *input, const half *weight, half *output, int M, int N, int K,
                 cudaStream_t stream = 0);

// 行并行 FP16 快路径重载：额外接收 [N, K] 转置 FP16 权重（weight_t）。
// 非空时每个 batch row 走 coalesced 转置 kernel；M==1 仍是原 decode 形状。
void fp16_matmul(const half *__restrict__ input,    // [M, K] FP16
                 const half *__restrict__ weight,   // [K, N] FP16
                 const half *__restrict__ weight_t, // [N, K] FP16（转置）
                 half *__restrict__ output,         // [M, N] FP16
                 int M, int N, int K, cudaStream_t stream = 0);

// lane-permuted input 的 FP16 small-M transposed 变体。input_p 必须已经按
// small-M lane permutation 排列；weight_t 仍保持原 [N,K] logical layout。
// 数值契约与 fp16_matmul 的 small-M transposed 路径完全相同，仅 input
// 读取变为每 128-k group 每行一次 8-byte load。当前仅 cc12/M=8 有生产
// 证据；不支持时返回 false，调用方必须回退标准 input。
bool fp16_matmul_laneinput_transposed(const half *__restrict__ input_p,  // [M,K] lane-permuted
                                      const half *__restrict__ weight_t, // [N,K] FP16
                                      half *__restrict__ output,         // [M,N] FP16
                                      int M, int N, int K, cudaStream_t stream = 0);

// FP16 baseline for accuracy comparison
void fp16_matmul_reference(const half *input, const half *weight, half *output, int M, int N, int K,
                           cudaStream_t stream = 0);

// Dequantize INT8 weights to FP16 (for testing)
void dequantize_weights(const int8_t *weight_int8, const half *scales, half *weight_fp16, int K,
                        int N, int group_size, cudaStream_t stream = 0);

} // namespace kernels
} // namespace tiny_llm
