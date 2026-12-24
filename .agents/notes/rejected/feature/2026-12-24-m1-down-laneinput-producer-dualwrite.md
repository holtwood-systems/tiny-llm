# Agent Note: M=1 down laneinput + gate/up producer 双写

Status: rejected — 真实模型 down 仅 -1 μs、gate/up producer +5 μs，total 反而退化

## Problem

continuous B=1 中 down residual 约237 μs/step（9.9 μs/层）。既有
[down input lane permutation](../../implemented/feature/2026-12-24-down-input-permuted-layout.md)
原型 M=1 有1.08×但当时因每层 pack 成本未启用；后续 gate/up+SiLU producer 已可双写
permuted 输出，pack 节点可消失，因此值得重测“无 pack 的 M=1 laneinput down”。

## Proposal

被否决方案：临时把 `isSupportedLaneInputSmallM` 扩到 M=1、pairinput 保持 M=4/8、
`w8a16_matmul_laneinput_permuted_residual` 增加 M=1 实例，让 continuous B=1 的 gate/up
标准-input dualwrite 直接写 lane-permuted gate 输出供 down residual 消费。

## Evidence

真实模型 RTX 5070 Ti/Qwen2.5-0.5B Q4_K_M、prompt448 continuous FFI strategy2 eager
CUPTI（adaptive split16 baseline `5112737`）：

| 段 | baseline | m1down | delta |
|----|---------:|-------:|------:|
| gate/up+SiLU | 303.47 μs | 308.49 μs | **+5.02 μs（producer 双写成本）** |
| down residual | 237.54 μs | 236.53 μs（laneinput） | **-1.01 μs** |
| total kernel duration 算术和 | 1385.89 μs | 1389.17 μs | **+3.28 μs（退化）** |

kernel 数保持197→197，checksum 一致。down laneinput 本身在真实模型几乎无收益，
producer 额外写成本大于收益；改动已全部回退。

## Alternatives considered

- **保持 standard-input down residual** — 最终选择；真实模型最快。
- **独立 pack kernel + M1 laneinput** — 既有诊断已退化（tinybench +1.04%/+1.71%），
  多一个 graph 节点，更差。
- **只对 down 启用 M1 laneinput、producer 不双写** — 需要 pack，回到已否决路径。
- **M1 pairinput** — K=4864 整 pair，但需 producer pair 双写且 M1 同样受权重流主导，
  未显示有区别机制；本轮不扩散。

## Consequences

- 不生产化；`src/transformer.cpp` 与 `kernels/w8a16_matmul.cu` 恢复 `5112737`。
- 关闭“producer 双写消除 pack 后 M=1 down laneinput 会转正”的假设；后续重开 M=1
  必须同时证明 consumer GEMV 本身在真实模型正收益且 producer 双写成本可覆盖。
- M=1 continuous 后续应优先看权重流/并行度/launch 边界，而不是 input layout。
