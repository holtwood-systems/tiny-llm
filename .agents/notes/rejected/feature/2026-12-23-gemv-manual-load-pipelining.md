# Agent Note: GEMV 手工 load 流水化（小 N M=1 kernel）

Status: rejected — 编译器已在批量流水化，手工加深零收益；真正的地板是 kernel 结构性的

## Problem

B=1 decode 的小 N GEMV（o/qkv 等 896-1152 warps）带宽利用率仅 33-45%，表面看像
内存级并行度不足：每 lane 每迭代仅 4 字节权重在飞，K/128 次串行迭代。假设：
手工加深 load 流水（保持每 lane 累加顺序不变，bitwise 结构性安全）可提升带宽。

## Proposal

多重缓冲流水化（命名寄存器 chunk4 / pragma unroll / 模索引环形缓冲），
每 lane 累加顺序与原 kernel 完全一致，预期零数值风险换取带宽提升。

## Alternatives considered

- **split-K 增加 warp 并行度**：收益更直接，但改变归约顺序破坏 bitwise 契约，
  已在 2026-11 审计与本仓多次否决（见 2026-12-22 M=1 报告 §6）。
- **weight 重排支持 uint4 向量加载**：lane 拥有的元素在现行 permuted 布局下
  跨 128B 步进分布，向量加载须改布局；lane-contiguous 又破坏 coalescing，
  须 shared memory 重分布式 —— 复杂度远超收益预期，未深入即被本实验结论覆盖。

## Acceptance criteria

冷权重轮换配对链上 down/o/qkv 三形状提速 ≥1.15x 且 bitwise bad_bits=0。

## Risks

寄存器压力上升反噬 occupancy；模索引寄存器数组在运行期循环下被编译器扔进
local memory（实测 0.59-0.65x 反效果，此陷阱本身值得防坑）。

## 实验结论（rejected 依据）

RTX 5070 Ti sm_120，证据 `docs/performance/results/2026-12-23-rtx5070ti-post-fusion-attribution-and-gemv-floor.md`
§3-4：chunk4（命名寄存器正确实现，bitwise 0 差异）三形状提速仅 1.010-1.013x ≈ 零收益；
SASS 显示 base kernel 编译器已批量发射 8-10 个连续 LDG——流水化早已存在。
纯流式读探针进一步证明：同形状无计算纯读的耗时与 GEMV 完全相同（o-like 6.6μs vs 6.6μs），
kernel 耗时由依赖延迟链 + 启动/排空地板决定，**唯一杠杆是减少 kernel 数量**。
重访触发：仅当 kernel 结构本身变化（更大 M、跨层合并）使单次流式段变长时。
