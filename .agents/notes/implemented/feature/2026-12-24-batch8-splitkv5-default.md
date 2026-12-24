# Agent Note: B=8 paged direct batch 默认 split-KV=5

Status: implemented

## Problem

`dc497b5` 后 B=8 paged direct batch 默认 split=4（见
[split4 默认](./2026-12-24-batch8-splitkv4-default.md)）。该值来自当时只测
{2,4,8,16,32} 的 sweep；未测非2次幂 split。RTX 5070 Ti 为70 SM，B=8 有14个
q_head：split5 的 grid = 14×5 = 70 blocks，正好每个 SM 一块；split4 只有56 blocks
（14 SM 空闲），split6 为84 blocks（14 SM 第二波，波次不均）。

当前真实模型 prompt448 eager CUPTI 复测：split4 attention≈378 μs/total≈1826 μs，
split5 attention≈351 μs/total≈1808 μs（约 -1.0% total）；split3/6/7 分别
460/472/452 μs，明显更差。B=4 sweep 中 split8 attention≈251 μs 仍优于 split10≈253。

## Decision

把 `forwardPagedBatch` 在 env 未设置且命中 batched direct attention 布局（B=8）时的
默认 split 从4改为5：

- 命中条件不变：use_direct、contiguous block tables/decode_len、same visible_blocks、
  batch<=attn_partial_rows、batch==8；
- 显式 `TLLM_ATTN_SPLITKV` 仍完全覆盖默认（含非法值显式失败）；
- B=2/B=4、非 contiguous/非 batch fallback、legacy、scalar/continuous 与 prefill 默认不变；
- 不改任何 kernel、API、layout、workspace 或节点数；split>1 非 bitwise 契约不变；
- C ABI 回归测试更新为 B=8 默认等价显式 split5、B=4 默认等价显式 split8，覆盖
  eager + graph replay。

实现与测量证据见
[RTX 5070 Ti B=8 split5 默认报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-batch8-splitkv5-default.md)。

## Alternatives considered

- **保持 split4** — 最安全；但 grid=56 在70 SM 上留下14个空闲 SM，当前三组 prompt
  wall 均显示 split5 更快。
- **默认 split6** — 84 blocks 看似更多并行；但14个 SM 需要跑第二波，真实 CUPTI
  attention≈472 μs，比 split4/5 都慢，否决。
- **默认 split8** — 原默认；B=8 下部分块/combine固定成本更高，已由 split4 证据否决。
- **按 visible 动态选择非2次幂 split** — 理论最优但需多 bucket graph/更复杂路由；
  当前 prompt448/960/1920 均 split5 更优，固定5作为新默认即可。
- **同时改 B=4 默认 split10** — B=4 attention 251.14 vs 252.59，split8仍略优，不改。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch eager CUPTI：
  split4 attention 378.13 μs/total 1826.18 μs → split5 attention 351.26 μs/total
  1807.57 μs；默认路由复测 attention 351.33 μs/total 1797.30 μs、kernels175。
  B=4 默认仍 split8，attention 251.69 μs、kernels174。
- production CUDA Graph wall（同 binary env4 vs env5）：prompt448 6轮 delta
  `-6.359%, -2.625%, -0.021%, -1.676%, -2.655%, +4.993%`，median **-2.151%**、
  mean -1.391%、5/6负；prompt960 4轮 `+3.251%, -4.190%, -1.734%, -2.831%`，
  median **-2.283%**、3/4负；prompt1920 4轮 `-1.167%, -2.393%, -0.506%, -2.958%`，
  median **-1.780%**、4/4负。各 variant checksum 在轮次间稳定。
- 验证：`FfiPagedDispatchTest.Batch8DefaultSplitKvMatchesExplicitSplit5` 通过；
  真实 Qwen fixture 下完整 ctest 324/324（仅可选第二模型 fixture skip）；targeted
  24/24；compute-sanitizer 60 tests memcheck0/racecheck0；SASS baseline/final
  123/123 device streams 完全一致（仅 host 默认改动）。
- split4 与 split5 都是 split>1，非 bitwise；显式 `=1` 仍逐位锚点。70 SM 波次对齐
  绑定当前 GPU/q_head/workload，不外推到其他硬件/模型/batch；B2/B4/其他路径不变。
