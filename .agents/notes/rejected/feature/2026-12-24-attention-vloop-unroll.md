# Agent Note: attention V 累加循环手动 unroll4

Status: rejected — 真实模型 B=8 attention 378→495 μs，手动展开严重退化

## Problem

`2fc4e48` 后 attention batch splitkv 约379 μs/step，V 累加内层循环为 runtime
`tile_size`，包含 MUFU exp/load/FMA。曾假设 `#pragma unroll 4` 可改善指令调度。

## Proposal

被否决方案：在 `decode_online_softmax_range` 的 `for (int i=0;i<tile_size;++i)` V
累加循环上加 `#pragma unroll 4`，保持 token 升序与累加顺序不变。

## Evidence

- 34/34 split/paged/contiguous bitwise 门禁通过，checksum 一致。
- 真实模型 eager CUPTI：B=8 attention `377.887 → 494.873 μs`（**+31%**），
  B=4 `253.378 → 316.980 μs`（+25%）。
- 手动展开增加寄存器/指令体并破坏 nvcc 原有循环/调度形态；改动已完全回退。

## Alternatives considered

- **保持编译器默认循环调度** — 最终选择；真实模型明显更快。
- **unroll2 / 其它因子** — 在 unroll4 已大幅退化后未继续扫描；同类手动展开在
  GEMV 已有否决笔记，缺乏正向机制依据。
- **shfl 权重广播** — 已单独实测退化1.6–1.8×，否决。
- **shared scores 复用** — 旧笔记实测退化，否决。

## Consequences

- 不生产化，`kernels/attention.cu` 保持 `2fc4e48`。
- 不要把 attention runtime 循环的手动 unroll/代码展开当作低风险微调；任何此类改动
  必须有真实模型 CUPTI 证据。
