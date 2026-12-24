# Agent Note: attention q_smem 存 float

Status: rejected — 真实模型 attention 略退化，half shared + F2F 已足够高效

## Problem

`2fc4e48` 后 attention batch splitkv 约378 μs/step。decode QK dot 每个 token 线程
对 `q_smem[d]` 做 half→float 转换；Q 在 block 加载时只读一次，直觉上可把 q_smem
改为 float 预转换，消除每 token 的 Q 转换。

## Proposal

被否决方案：`AttentionSmemLayout` 的 q_smem 改为 fp32（shared 容量从
`head_dim*2` 增为 `head_dim*4`），加载时一次 `__half2float`，`qk_dot_scalar/vec8`
直接读 float；所有 decode/prefill 路径同步调整，算术值不变。

## Evidence

- 34/34 split/paged/contiguous bitwise 门禁通过，checksum 一致。
- 真实模型 eager CUPTI：
  - B=8 attention `377.887 → 381.098 μs`（+0.85%）；
  - B=4 attention `253.378 → 257.659 μs`（+1.69%）。
- 额外 shared 容量与 fp32 LDS 带宽抵消了 Q 转换减少；改动已完全回退。

## Alternatives considered

- **保持 half q_smem** — 最终选择；真实模型更快。
- **shared Q `uint4` 向量读取** — 已单独实测 B=8 attention +4.1 μs，否决。
- **Q 预载到寄存器** — head_dim64 需大量寄存器，occupancy 代价高。
- **half2 点积/tensor core** — 改变舍入/归约顺序，否决。

## Consequences

- 不生产化，`kernels/attention.cu` 保持 `2fc4e48`。
- 与 shared-Q uint4、shfl 权重广播、V-loop unroll 一起，构成 attention 内层
  “直觉冗余/load 优化”负证据组；后续不应无新设计重复这些方向。
