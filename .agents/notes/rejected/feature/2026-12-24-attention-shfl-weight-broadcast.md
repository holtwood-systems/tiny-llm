# Agent Note: attention split partial 的 shfl 权重广播

Status: rejected — 真实模型 B=8 attention 379→684 μs，shfl 串行化远慢于 exp 重算

## Problem

`2fc4e48` 后 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch
B=8 attention batch splitkv 约 379 μs/step。split partial 的 V 累加阶段每个 d 线程
会对每个 token 重算 `__expf(scores[i]-m_new)`；[attention softmax weight reuse](../../implemented/feature/2026-12-24-attention-softmax-weight-reuse.md)
已证明写回 shared scores 会因 shared 成本退化，但还考虑过“寄存器 + warp shuffle”
替代方案。

## Proposal

被否决方案：在 `kFinalize=false` 且 `head_dim%32==0` 时，每个 warp 的32 lane 各算
4 个 token 权重存寄存器，V 累加循环内用 `__shfl_sync(0xffffffffu, lane_weight[i>>5],
i&31)` 广播，保持 token 升序与每个 d 的累加顺序不变，期望消除每个 d 线程重复 exp。

## Evidence

- `SplitKvTest.* / SplitKvBatchTest.* / PagedDispatchTest.* /
  ContiguousSplitKvDispatchTest.*` 34/34 bitwise 通过，checksum 一致，数值契约成立。
- 真实模型 eager CUPTI：
  - B=8 attention `379.408 → 683.880 μs/step`（约 **1.80× 更慢**）；
  - B=4 attention `252.765 → 411.465 μs/step`（约 **1.63× 更慢**）。
- 结论：112-token 内层循环中每 token 一次 `__shfl_sync` 的延迟/串行化、以及保存
  `lane_weight[4]` 的寄存器压力，远大于每 d 线程重算 MUFU exp 的成本；此前 shared
  store 方案已退化，本方案更差。改动已完全回退。

## Alternatives considered

- **保持 split partial 重算 exp** — 最终选择；真实模型最快。
- **shared scores 写回复用** — 旧笔记已实测退化 +1%..+5%，否决。
- **向量化 shared Q / V load** — shared-Q `uint4` 已实测 B=8 attention +4.1 μs 退化；
  V load 受线程/d 所有权限制，未证明可 bitwise 向量化。
- **改 V 累加并行归约** — 改变 fp32 累加顺序，工程/数值风险大，未立项。

## Consequences

- 不生产化，`kernels/attention.cu` 保持 `2fc4e48` 原样。
- 该负证据关闭“split partial 权重寄存器 + shuffle 广播”方向；未来若重开 attention
  权重复用，必须先有新的硬件/编译器或完全不同的数据流设计，不能仅凭 MUFU 计数。
- 静态指令数/直观冗余不是性能结论；必须用真实模型 eager CUPTI 裁决。
