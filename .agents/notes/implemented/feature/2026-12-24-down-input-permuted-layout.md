# Agent Note: down projection 输入列内置换布局

Status: implemented

## Problem

sm_120 复测再次否决每 warp 多列复用 input（见
[batch small-M 多列重审](../../rejected/feature/2026-12-24-batch-smallm-column-reuse-sm120.md)），
但同一 harness 留下了一个更重要的对照：非 bitwise `v5_vec4w` 在 down M=8 约 25 μs，
明显快于现行 bitwise `v6_permvec4` 的约 34 μs。两者的权重 load 都是每 128-k 组一个
uint32；主要差异是 v5 的 lane 覆盖连续 4 个 k，因此 input 也能连续向量读取，而 v6 为保持
原 lane-k 子集必须按 `lane+32j` 做 4 次标量 input load。

down projection 是最适合利用该线索的对象：其 input 是 FFN gate/up+SiLU 的唯一中间结果
`ffn_gate`，fast path 中没有其他消费者；K=4864 满足 128 对齐。gate/up+SiLU 落地后，
RTX 5070 Ti B=8 归因中 down residual 约 1.10 ms/step，是最大剩余 projection 段。
目标是在不改变 lane-k 子集、累加顺序、warp 树归约或 rounding 的前提下，消除这 4 次
标量 input load。

## Decision

生产现在采用 lane-permuted input GEMV residual，只服务 cc 12.x、M∈{4,8}、K%128==0、
group_size%128==0 且置换权重/scale 指针齐全的 down projection fast path。primary input
现在由 [gate/up+SiLU 双写布局](./2026-12-24-gateup-dualwrite-lane-layout.md) 直接生成；
本篇首次落地的“独立 pack + laneinput”两段式仍保留为 producer 未走 fused epilogue 时的
fallback。以下实现步骤与性能数字保留首次落地证据，用来解释 laneinput GEMV 与 M 门控：

1. `w8a16_pack_input_lane_permuted` 把标准 `[M,K]` `ffn_gate` 纯布局复制到
   `LayerWorkspace::ffn_gate_perm`：`output[m*K+pos(k)] = input[m*K+k]`，其中
   `pos(k)` 与 `transpose_int8_permuted` 的列内置换相同。pack 不改变任何 half bit，
   原 `ffn_gate` 标准布局仍完整保留。
2. `w8a16_matmul_laneinput_permuted_residual` 用一次 8-byte input load 取得每 lane 在
   128-k 组内的 4 个 activation。逻辑 k、j 升序累加、scale 选择、warp 树归约、GEMV half
   round 和 residual fp32 add+round 都与 `w8a16_matmul_permuted_residual` 完全相同。
3. 任一门控不满足时仍走既有 standard-input permuted residual；再不行回退 matmul+add。
   因为原始 input 没有被覆写，pack 或 laneinput kernel 拒绝都不会污染 fallback。

没有采用最初设想的“gate/up+SiLU epilogue 只写 permuted layout”作为首次落地形态：
那会让 `ffn_gate` 语义变成上下文相关，一旦 down fast path 发射失败，标准-layout
fallback 已无法无损使用同一 buffer。独立 pack 每层多一个 kernel，但生产测量显示
M=4/8 的净收益仍显著为正；raw `ffn_gate` 保持标准布局也保留了调试可见性。后续落地的
[producer 双写](./2026-12-24-gateup-dualwrite-lane-layout.md) 没有推翻这个限制——它仍
保留 standard output，只是额外写一份 permuted 副本，因此 primary fast path 不再经过 pack。

M 门控由生产证据而不是原型 upper bound 决定：原型中 M=1/2 也有小幅或明显收益，但真实
模型里 input 更热、pack 成本无法摊薄。B=2 eager CUPTI 中 down 链 328.390→378.925
μs/step（含 pack，ratio 0.867），production wall median 反而 +2.78%；B=1
`tiny_llm_bench` paired 也没有收益（short/long median +1.04%/+1.71%）。因此 low-level
laneinput fast path 和 transformer candidate 都拒绝 M=1/2，只在 M=4/8 启用。

## Alternatives considered

- **继续使用标准 input + v6** — 最强理由是布局契约简单且已 bitwise 验证；但 B=8 下
  down residual 是最大剩余段，input scalar load 留下明显 headroom，否决作为最终状态。
- **每 warp 多列复用 input** — 最强理由是无需新增 activation layout；但 RTX 4090 与
  sm_120 冷权重证据均否定，见已 rejected 的重审笔记，不再投入。
- **接受 v5 的非 bitwise lane 映射** — 最强理由是实现最简单且微基准快；但它改变每 lane
  k 子集和归约顺序，违背本仓当前 decode GEMV 的 bitwise 论证标准，否决。
- **gate/up+SiLU epilogue 只写 permuted layout** — 最强理由是省掉 pack kernel 与
  24 个 graph 节点；但会把 producer 输出布局耦合到下游 fast path 是否成功，fallback 不再
  无损，且调试时 `ffn_gate` 不再是标准 `[M,K]`。首次落地选择更保守的独立 pack；后续
  双写方案保留了 standard output，因此解决了该反对理由的一部分，见新笔记。
- **对 M=1/2 也启用** — 最强理由是原型 cold-weight chain 显示正收益；但真实模型
  production/CUPTI 证据反转，尤其 B=2 laneinput GEMV 本身也未快于 standard-input
  residual。按实测拒绝，避免把孤立 upper bound 当生产收益。
- **同时接入 o projection** — 最强理由是 oproj M=8 原型也有收益；但 `attn_buf` 的
  producer/consumer 边界不同，当前没有等价 scratch/layout 契约，且收益规模小于 down。
  本次不扩散范围。
- **shared memory/shuffle 重排 input** — 最强理由是无需跨 kernel layout；但 shuffle/shared
  load 指令可能抵消向量 load 收益，且 down K=4864×M=8 的 shared footprint 会伤害
  occupancy，否决。
- **tensor core 或 split-K 重构** — 最强理由是理论算力/并行度更高；但改变归约结构、工程
  范围和数值论证成本都大，不属于本次 bitwise layout 决策。

## Consequences

收益（均绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定合成 prompt448 batch
workload、cc12 门控，不外推）：

- B=8 paged eager CUPTI：down chain 1115.495 μs/step → laneinput+pack 634.870 μs/step
  （1.757×，省 480.625 μs）；step 内 kernel duration 算术和 3339.586→2856.057 μs
  （-14.48%）。kernel 数从 198 增至 222/step（每层多一个 pack），但 wall/device time
  仍显著下降。
- B=8 paged production CUDA Graph wall：4 轮交替 paired median **-14.57%**
  （范围 -15.85%..-13.71%），final checksum 完全一致。
- B=4 paged eager CUPTI：down chain 573.563→392.519 μs/step（1.461×），total -9.00%；
  production wall median -8.80%，四轮均为负。
- 原型 cold-weight CUDA Graph 中，down M=8 现行 v6 33.777 μs、input-permuted v9
  19.831 μs、计入 pack 的 v10 20.644 μs；oproj M=8 当时仅显示潜在收益，后续已由
  [o projection input lane-permutation](./2026-12-24-oproj-input-lane-permutation.md)
  用独立的 attention producer 双写契约接入生产。

代价与边界：首次落地形态每层增加一个 pack kernel/graph 节点，并新增一份共享
`ffn_gate_perm` scratch；该 scratch 只在共享 `LayerWorkspace` 中按 small-M 上限 8 行分配一份，
Qwen2.5-0.5B 约 76 KiB，不会按 24 层复制。当前 primary fast path 已由 producer 双写消除
pack 节点，独立 pack 只保留为 fallback。M=1/2 明确不走该路径；prefill 大 M、非 conforming
layout、缺指针、非 cc12 都回退。由于 input pack 是纯布局复制且原 buffer 保留，失败路径不引入
数值风险。

重访触发：[producer 双写](./2026-12-24-gateup-dualwrite-lane-layout.md) 已经消除
production fast path 的 pack；o projection input permutation 已由
[o projection input lane-permutation](./2026-12-24-oproj-input-lane-permutation.md) 落地；
若支持非 2 幂 batch、新架构或更大 batch，必须重新测量 M 门控。尤其不能把 M=1/2
原型正收益当作启用依据。

## Verification

- `LaneInputPermutedResidualMatchesStandardChainBitwise`：M=4/8、生产 down 形状
  K=4864,N=896,gs=128 以及附加形状均先验证 pack 与 host 置换 bitwise，再验证
  fused-vs-standard-chain residual bitwise。
- `LaneInputPermutedResidualRejectsNonConforming`：覆盖 M=1/2/3、gs%128!=0、K%128!=0
  与空指针拒绝；pack 自身覆盖 K 非 128 对齐与空指针拒绝。
- 真实模型 B=2/4/8 eager CUPTI final checksum base/fused 完全一致；B=8 production
  graph wall final checksum 完全一致。
- 完整 ctest、targeted CUDA Graph/FFI 门禁、compute-sanitizer memcheck/racecheck 的最终
  结果记录在 [证据报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-down-input-lane-permutation.md)。
- 原始数据、harness、配对 runner 与分析脚本归档在
  [数据目录](../../../../docs/performance/results/data/2026-12-24-down-input-lane-permutation/)。
