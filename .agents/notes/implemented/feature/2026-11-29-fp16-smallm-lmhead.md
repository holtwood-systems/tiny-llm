# Agent Note: FP16 small-M 转置 matmul

Status: implemented

## Problem

batch decode 的 FP16 LM head 已按 M=B 调用，但 `fp16_matmul_transposed_rows_kernel` 用 `blockIdx.y` 逐行计算，同一列权重在 M 行间重复读取。大 vocab 下 LM head 是显存带宽密集型投影，这种逐行权重流量会随 batch 线性放大。

## Decision

为 M∈{2,4,8} 且有转置 FP16 权重时新增 small-M 行融合 kernel：一个 warp 负责一个输出列，寄存器持有 M 个行累加器，`weight_t[col,k]` 每 lane 只读一次并摊薄到 M 行。每行仍按原 transposed rows kernel 的 lane-k 顺序归约，输出应 bitwise 一致。

## Evidence already collected

RTX 4090 prototype，M=8,K=896：N=32768 时 0.200909→0.060570 ms（3.317×），N=65536 时 2.061414→0.237517 ms（8.679×），输出 bitwise bad=0。大 vocab 合成 FFI batch graph（vocab=32768、B=8、24 层、hidden=896）在正/反序多轮测量中 median 约 1.012×–1.019×，但单轮重叠且个别配对方向反转，只支持弱正向、未观察到稳定退化；不支持把 kernel 级收益外推为 step 或端到端收益。采纳依据是 bitwise 等价、理论权重流量下降、kernel 级收益和未观察到集成退化。

## Alternatives considered

- 保持逐行 transposed rows：实现简单且并行度高，但权重读取随 M 放大。
- 逐行 small-M W8A16 式 input preload：不解决 FP16 权重重复读取的主瓶颈。
- 只优化 W8A16 LM head：FP16 LM head 是优先路径，绕过它会偏离实际 decode。

M=2/4/8 与逐行 transposed 输出 bitwise 一致；M=1、非模板 M、缺少转置权重时行为不变；RTX 4090 ctest 不回归；至少测量大 vocab FP16 LM head kernel 与合成 FFI batch graph，不把 kernel 收益直接写成端到端 TPOT。

## Consequences

寄存器占用随 M 增加；因此只启用 M∈{2,4,8}。大 vocab kernel 收益明确，但合成 FFI batch graph 只提供约 1%–2% 且噪声重叠的弱正向信号，不外推端到端 TPOT；M=1、非模板 M、缺少转置权重仍走原路径。
