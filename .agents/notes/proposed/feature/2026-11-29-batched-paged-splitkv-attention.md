# Agent Note: batch decode 的 direct split-KV attention 批化

Status: proposed

## Problem

`forwardPagedBatch` 已批化 projection、RoPE 与 contiguous scatter，但 direct split-KV attention 仍在 row loop 中按行发射 partial+combine。B=8 时每层最多 16 个 attention kernel 节点，成为 batch graph 内剩余的主要 launch boundary。

## Proposal

在连续 block-table 且连续 decode_len/位置的 FFI batch 布局下，新增 batched direct split-KV attention：grid 增加 row 维，partial workspace 按 row 分片，combine 同样按 row 分片。非连续布局保留逐行 fallback。

## Alternatives considered

- **保持逐行 attention** — 契约最简单；但 B=8 时 graph 节点数仍高，否决作为长期状态。
- **只批化 partial、不批化 combine** — 可减一半节点；但 combine 也依赖 row 输出与 partial 布局，分离批化收益不完整。
- **复用现有 `attn_partial`** — 当前只按单行 `num_heads * kAttnMaxSplits * (2 + head_dim)` 分配，直接批化会越界；必须扩 workspace 或引入 row stride，不能零成本复用。
- **强制所有 view 连续** — 简化 kernel；但扩大 `forwardPagedBatch` API 契约并破坏独立 view 调用，否决。

## Acceptance criteria

- batch kernel 与逐行 direct split-KV 在多 row、多 visible 长度下逐元素一致。
- 非法 block id/zero-row 语义不变。
- CUDA Graph capture/replay bucket 测试通过；全量 ctest 不回归。
- RTX 4090 孤立 graph 链与至少一个 FFI batch graph 口径测量归档，明确不能外推端到端 TPOT。

## Risks

`attn_partial` 目前单行分配；批化必须按 batch 上限扩展 workspace 并固定 row stride。row 维进入 grid 后还要复核 `num_q_heads * num_splits * batch` 的 grid 维度上限、shared memory 不变性以及不同 row visible length 的早退行为。
