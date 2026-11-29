# Agent Note: oproj/down small-M GEMM 效率优化（候选）

Status: proposed

## Problem

CUPTI 归因（`docs/performance/results/2026-11-29-rtx4090-cupti-kernel-attribution.md`）
显示 oproj/down 非融合 small-M W8A16 GEMM 在 B=8 占 kernel 时间 34.3%
（1280.6us/step），随 B 近线性增长（B2/4/8 = 525/914/1281us）。粗算 B=8 纯 FMA
需求约 24us/step，实测约 50 倍差距——疑似延迟/占用率受限而非带宽或吞吐瓶颈。

## Proposal

候选方向（未评估，立项前需单 kernel 微基准分解延迟构成）：

1. 多列 per warp 或 block 级 tiling 提升占用率与 input 复用（当前一 warp 一列，
   input 逐列重复读取 N 次，靠 L1/L2 命中兜底）。
2. int8 权重解码与 scale 乘法重排，减少内循环重复 scales_t 读取。
3. split-K 增加并行度（K=896/4864，单 warp 串行链 K/32 次迭代）。

## Alternatives considered

- 直接凭猜测重写 kernel：放弃。50 倍差距的瓶颈构成未分解，重写可能答错题。
- oproj/down 融合：不适用。两者位于层内不同位置（attention 后与 silu 后），
  无共享输入的兄弟 operand，融合收益模型不成立。

## Acceptance criteria

- 单 kernel 微基准给出延迟构成分解；若立项，B=8 kernel 时间显著下降且
  数值语义逐位保持或给出容差证据（参照 argmax 修复的论证标准）。

## Risks

- 浮点归约顺序变化会改变数值；需要逐位或容差证据。
- 占用率提升可能被寄存器压力抵消，需实测。
