# Agent Note: batch-8 paged decode default split-KV=4

Status: implemented

## Problem

`08ea2c1` 后 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch B=8
attention 约 425 μs/step，是剩余第二大段。默认 split8 来自
[direct split8 默认](./2026-11-29-direct-splitkv8-defaults.md) 与
[continuous split8 默认](./2026-12-24-contiguous-splitkv-default.md)，其证据是
RTX 4090 全 shape 与 RTX 5070 Ti continuous B=1 的平衡；但 B=8 已有 8×14=112 个
qhead，split4 已提供 448 blocks / 1792 warps，split8 的额外 blocks 可能只增加
partial/combine/atomic 固定成本而没有对应延迟隐藏收益。

真实模型 RTX 5070 Ti、Qwen2.5-0.5B Q4_K_M、prompt448、eager CUPTI（显式
`TLLM_ATTN_SPLITKV` 覆盖）测得：

| batch | split2 | split4 | split8 | split16 | split32 |
|------:|-------:|-------:|-------:|--------:|--------:|
| B=8 attention | 544.117 μs | **381.322 μs** | 424.973 μs | 570.911 μs | 861.310 μs |
| B=8 total | 2070.256 μs | **1901.924 μs** | 1948.934 μs | 2096.345 μs | 2385.579 μs |
| B=4 attention | 511.216 μs | 319.064 μs | **251.703 μs** | — | — |
| B=2 attention | 501.286 μs | 295.211 μs | **231.507 μs** | — | — |

因此不能全局改 split4；只对 B=8 batched fused split-KV 路径调整默认值。

## Decision

`forwardPagedBatch` 现在在 `TLLM_ATTN_SPLITKV` 未设置时按 batch/路径选择默认：

1. 当 `use_direct` 为真、`batch==8`、contiguous block table/decode_len、
   same visible_blocks、`batch<=attn_partial_rows`（即实际走 batched fused split-KV）
   时，默认 `num_splits=4`。
2. B=2/B=4、非 contiguous/非 batch attention fallback、legacy、scalar
   `forwardPaged`、continuous `forward` 与 prefill 保持原默认（direct 8 或 legacy 1）。
3. 显式 `TLLM_ATTN_SPLITKV` 始终覆盖默认；非法值仍显式失败；FFI graph env
   invalidation 语义不变。不改任何 kernel、API、layout、workspace 或 kernel 节点数。
4. split>1 仍是非 bitwise 归约契约，显式 `TLLM_ATTN_SPLITKV=1` 仍是逐位锚点；本改动
   只改变 B=8 默认选中哪个 split 值。

实现与测量证据见
[RTX 5070 Ti batch-8 split-KV=4 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-batch8-splitkv4-default.md)。

## Alternatives considered

- **全局默认改为 split4** — 最强理由是代码最简；但 B=4/B=2 attention 从 251/231 μs
  退化到 319/295 μs，明显不可接受，否决。
- **保持全局 split8 不变** — 最安全；但 B=8 在 prompt448/960/1920 都有同向收益，
  放弃会保留约 2% wall 空间。
- **按 visible 长度动态选择 split** — 理论最优，尤其极长上下文可能需要更高 split；
  但 visible 在 device 内存且 CUDA Graph 固定 launch grid，host 不能随 replay 改
  grid。多 graph bucket/动态 kernel 分支会显著扩大生命周期契约；当前 B=8 split4
  在 prompt448/960/1920 均未反转，暂不需要。
- **只在固定 prompt448/visible 门控** — 最强理由是最贴合证据；但 host 无法可靠读取
  device visible，按 max_num_blocks 门控又会误判真实长上下文，否决。
- **改 attention kernel 减少 split8 固定成本** — 最强理由是可保留 split8 长上下文
  并行度；但 combine/atomic/fence 已是融合单 kernel 的最小协议，重写风险高于按 batch
  选择已有 split 值。

## Consequences

- 真实模型 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch：
  B=8 eager CUPTI attention `425.198 → 379.471 μs/step`（约 **1.121×**），total
  `1947.082 → 1903.052 μs`（**-44.030 μs，-2.26%**），kernel 数保持 199→199。
- B=8 production CUDA Graph wall 正式测量合并 10 轮（main 6 + extra 4）：median
  **-2.650%**、mean -2.625%、7/10 轮为负、range -6.901%..+0.926%；main 6 轮单独
  median -1.753%、4/6 负。单轮幅值受本机时钟/系统噪声影响，不能把 mean 当精确物理
  收益，但方向与 eager CUPTI 一致。
- B=4 对照不命中默认改动：eager total -0.11%（噪声）、kernel 数 198→198；production
  wall 6 轮 median -0.314%、4/6 负且含一个 -8.561% 噪声离群，不声明收益。
- 长上下文探索（baseline binary 显式 split4 vs split8）：prompt960 4 轮 median
  -2.100%（3/4 负），prompt1920 4 轮 median -2.234%（4/4 负）；样本少、噪声大，
  只作为“未出现方向反转”的支持，不替代正式 10 轮 prompt448 证据。
- 所有正式 B=4/8 CUPTI 与 wall final checksum 各自一致（B=8
  `2089185515900879988`，B=4 `531360645431241568`）。split>1 非 bitwise 契约不变；
  该 workload checksum 一致不能外推成所有输入 bitwise。
- 本补丁无 device kernel 改动：baseline 与最终 build 117/117 normalized device
  streams 一致（归一化 anonymous-namespace hash），测量 binary 与最终 build 117/117
  一致。

验证记录：新增 `FfiPagedDispatchTest.Batch8DefaultSplitKvMatchesExplicitSplit4` 锁定
B=8 默认输出与显式 split4 严格一致、B=4 默认与显式 split8 严格一致，覆盖 eager +
graph replay；既有 split/env 路由与非法值测试保持通过。真实 Qwen fixture 下完整
ctest 0 failed out of 321（仅可选第二模型 fixture skip）；targeted FFI/paged/CUDA
Graph 13/13；compute-sanitizer memcheck 0 errors、racecheck 0 hazards；B=4/8 eager
与 wall final checksum 均一致。

后续更新：B=8 paged direct batch 默认已从 split4 改为 split5（70 SM×14 qheads 正好
70 blocks 一波），见
[B=8 split5 默认](./2026-12-24-batch8-splitkv5-default.md)。
