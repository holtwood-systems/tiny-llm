# Agent Note: continuous split-KV 按 visible 阈值自适应

Status: implemented

## Problem

`426b05e` 后 continuous KV decode 默认固定 `split=8`（见
[continuous split-KV 默认](./2026-12-24-contiguous-splitkv-default.md)）。该选择是短
prompt（1 token）与长 prompt（449 tokens）的折中：既有 CUDA Graph 微基准与 TPOT
sweep 显示 visible≥384 时 split16 更快（visible448 isolated 7.084 vs split8 7.473
μs/层；长 prompt TPOT split16 1.766ms vs split8 1.827ms），但短 prompt split8 1.597ms
略优于 split16 1.622ms。

当前 RTX 5070 Ti/Qwen2.5-0.5B Q4_K_M、prompt448 continuous FFI strategy2 eager CUPTI
复测：显式 split8 attention 约194 μs、total 约1403 μs；显式 split16 attention 约
181.5 μs、total 约1398 μs。固定 split8 在长窗口仍留下 attention headroom。

## Decision

在 continuous `attention()` 的 decode 分支（`num_tokens==1 && decode_len!=nullptr`）：

1. `TLLM_ATTN_SPLITKV` 未设置时，用 host `position+1` 作为 visible_len 选择默认：
   `visible_len >= 384 ? 16 : 8`。threshold 来自既有 isolated/TPOT sweep 中
   visible256 split8 更快、visible448 split16 更快的保守分界。
2. 显式 `TLLM_ATTN_SPLITKV` 仍完全覆盖默认（含 `0/1/4/8/16/32` 与非法值显式失败），
   不改 paged direct/scalar/legacy 默认，不改 prefill。
3. InferenceEngine CUDA Graph 在首次 decode 捕获时按当时 `position+1` 固化 split：
   长 prompt（如448/449）首次 decode 即 capture split16；短 prompt capture split8。
   短 prompt 增长跨过 threshold 后 graph 仍保持 split8（不劣化，但不会自动重录
   split16）——作为已知边界记录，不引入 graph bucket 生命周期。
4. split>1 既有非 bitwise 契约不变；显式 `=1` 仍是逐位锚点。

实现与测量证据见
[RTX 5070 Ti continuous split-KV visible threshold 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-continuous-splitkv-visible-threshold.md)。

## Alternatives considered

- **全局默认改 split16** — 最简单且长 prompt 更快；但短 prompt TPOT 约 +1.6%，破坏
  既有折中结论，否决。
- **全局默认改 split4** — 短窗口更快但长窗口明显更慢，否决。
- **完整按 visible 多 bucket graph 动态重录** — 理论最优，可覆盖短 prompt 增长跨阈值；
  但需多 graph 生命周期/失效/测试，本轮先用 host position 阈值获得长 prompt 收益且
  不增加 graph 复杂度，作为后续候选。
- **在 device kernel 内按 visible 改 split** — split 是 launch grid 参数，graph 固化，
  无法仅靠 device 值改变 grid，否决。
- **只改 FFI strategy2 eager 路径** — 收益半径小；按 position 选择同样适用于长 prompt
  InferenceEngine 首次捕获，且无需额外分支，采用统一逻辑。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 continuous FFI strategy2 eager
  CUPTI：B=1 attention `192.64 → 181.36 μs/step`（**-5.86%**），total
  `1392.66 → 1385.89 μs`（**-0.49%**）；B=8 continuous attention
  `1529.76 → 1449.63 μs`（**-5.24%**），total `8884.00 → 8834.28 μs`
  （**-0.56%**）。kernel 数保持197/1549。显式控制组 B=1 split8 attention
  194.04/total1403.07，split16 attention181.53/total1397.70（total 噪声约1%）。
- 正确性：`ContiguousSplitKvDispatchTest.*` 6/6，新增 `LongVisibleDefaultUsesSplitKv16AndWritesPartials`
  验证 prompt384/visible385 默认与显式16逐 bit一致且写满16槽；短 visible 默认仍等价
  显式8；0/1、非法值、prefill 不变。完整 ctest 322/322（仅可选第二模型 fixture skip），
  targeted 22/22，compute-sanitizer 25 tests memcheck0/racecheck0。
- SASS：baseline/final 120/120 device function normalized streams 全部一致（仅 host
  dispatch 改动，无 device kernel 变化）；测量 binary 与最终 build 120/120 一致。
- wall/TPOT 诚实边界：FFI eager wall 噪声远大于0.5% device 收益（adaptive B=1 6轮
  median+2.672%、mean+0.886%、1/6负；B=8 4轮 median+1.212%、mean+0.317%、1/4负；
  同 binary 显式 split8/16 B=1 6轮 median+0.387%、mean-0.560%、3/6负、range
  -9.305%..+6.245%）。production tiny_llm_bench 长 prompt 两次 adaptive 运行 median
  +2.097% / +0.179%（符号混合），同 binary 显式 split16 vs split8 median -2.601%、
  mean -2.888%、3/4负。显式控制组与既有 sweep 支持长窗口 split16 方向，但 adaptive
  TPOT 未形成干净正向闭合；不把 TPOT 当强正向证据。
- 已知边界：短 prompt 增长跨过384后 graph 不自动重录，仍用 split8；FFI strategy2
  eager 每次按 position 动态切换。阈值384/结论只绑定当前 GPU/模型/workload，不能外推
  到其他 visible/模型/硬件。
