# Agent Note: batch decode 的 direct split-KV attention 批化

Status: implemented

## Problem

`forwardPagedBatch` 已批化 projection、RoPE 与 contiguous scatter，但 direct split-KV attention 仍在 row loop 中按行发射 partial+combine。B=8 时每层最多 16 个 attention kernel 节点，成为 batch graph 内剩余的主要 launch boundary。

## Decision

在连续 block-table、连续 decode_len 且 batch 不超过 `attn_partial_rows` 时，使用 batched direct split-KV attention：partial kernel 的 grid 增加 row 维，partial workspace 按 row 分片，combine kernel 同样按 row 分片。非连续布局、visible_blocks 不一致、非 direct、非 split 或 batch 超限时保留逐行 fallback。`LayerWorkspace::attn_partial` 扩展为 8 行容量，与 FFI batch decode 上界一致。

## Alternatives considered

- **保持逐行 attention** — 契约最简单；但 B=8 时 graph 节点数仍高，否决作为长期状态。
- **只批化 partial、不批化 combine** — 可减一半节点；但 combine 也依赖 row 输出与 partial 布局，分离批化收益不完整。
- **复用单行 `attn_partial`** — 会直接越界，必须扩 workspace，否决。
- **强制所有 view 连续** — 简化 kernel；但扩大 `forwardPagedBatch` API 契约并破坏独立 view 调用，否决。

## Consequences

- **收益**：连续 FFI batch 布局下每层 direct split-KV attention 从 B 组 partial+combine 降为 1 组 batched partial+combine。RTX 4090 B=8、24 层孤立 attention graph 链最高 4.0×–4.8×；合成大几何 FFI batch graph step 4.107294→3.097828 ms（1.326×）。
- **代价**：`attn_partial` 显存按 8 行分配；新增 kernel 与连续布局检测。收益仅代表 kernel/graph boundary，不能外推端到端 TPOT。

## Verification

`SplitKvBatchTest.BatchedPagedSplitKvMatchesRowwiseKernels`、FFI `BatchDecodeMatchesScalarThroughCAbi` 与 `BatchDecodeGraphBucketsMatchScalar` 通过；targeted memcheck/racecheck 为 0；RTX 4090 串行全量 ctest 与性能证据归档在 `docs/performance/results/2026-11-29-rtx4090-batch-attention.md`。
