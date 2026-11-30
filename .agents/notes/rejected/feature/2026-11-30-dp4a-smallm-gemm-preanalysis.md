# Agent Note: dp4a small-M GEMM（预分析否决，未实施）

Status: rejected — input fp16→int8 量化引入新近似误差，数值论证不可达

## Problem

permuted vec4 落地后 B=8 GEMM 类（oproj/down 1055us + fused 986us eager
口径）剩余瓶颈为计算密度（M=8 每权重字节 8 次 FMA，ALU bound），
int8 点积指令 dp4a 理论算力 4 倍。

## Proposal

被否决的方案：dp4a 加速 small-M W8A16 GEMM 内循环。

## Evidence

纯理论预分析（未写代码）：dp4a 要求乘数两侧均为 int8。W8A16 中权重 w
已是 int8 精确值，但 input 为 fp16——量化到 int8（per-row dynamic scale）
引入 ~1/127 相对量级**输入近似误差**。该误差与权重量化误差同量级且叠加，
不属于"归约顺序变化"级别的数值扰动，而是新的近似项——参照 argmax 修复
的论证标准（逐位或容差证据），容差论证需要端到端精度回归证据链，
成本极高且结论大概率不可接受。

## Alternatives considered

- fp16 tensor core（HMMA m16n8k16）：w int8→fp16 精确转换、input fp16 精确、
  fp32 累加器——数值上仅归约顺序变化（可论证）。但 tensor core tile 最小
  M=16，small-M（M≤8）浪费一半算力；权重流主导的 kernel 中计算浪费可容忍，
  工程量大（mma 片段布局/swizzle/累加器重排）。**未否决**，留作候选——
  若未来 B=8 GEMM 占比仍主导且其他方向穷尽，可立项评估。
- 维持 fp32 SIMT：当前状态，ALU bound 无进一步压缩空间（permuted vec4 已
  消除内存侧瓶颈）。

## Consequences

- dp4a 方向关闭，未来无需重复论证。
- fp16 tensor core 保留为候选，重开条件：B=8 GEMM kernel time 占比仍 >40%
  且完成数值归约顺序论证设计。
