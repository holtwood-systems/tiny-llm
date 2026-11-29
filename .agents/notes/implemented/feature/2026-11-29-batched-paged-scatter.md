# Agent Note: batch decode 的 contiguous block-table scatter 合并

Status: implemented

## Problem

`forwardPagedBatch` 已经把 Q/K/V projection、RoPE 和 FFN 按 batch 合并，但 K/V scatter 仍在 row loop 中每行发射一次。FFI batch decode 的 block table 实际来自同一个连续 device buffer，行 stride 恒为 `max_num_blocks`；对 B=8 的 graph bucket，每层仍产生 8 个 scatter 节点。

## Decision

新增一行一个 token 的 `paged_scatter_blocks_kv_batch_dev`：当 `forwardPagedBatch` 的行 block table 被验证为连续 `views[0].block_table + r * max_num_blocks` 时，一次 kernel 同时写完全部 batch 行的 K/V。若该连续布局不成立，保留逐行 fused scatter fallback。数值与写入选址语义不变：每个 row/channel 仍按自己的 device position 与自己的 block table 行寻址，非法 block id 跳过写入。

## Alternatives considered

- **继续逐行 scatter** — API 最简单；但 FFI batch decode 的真实布局已经连续，逐行发射把可消除的 kernel boundary 留在 graph 内，否决。
- **强制所有 forwardPagedBatch 调用方使用连续 block table** — 可减少 fallback；但会扩大现有 API 契约并破坏独立 view 调用，否决。
- **传递 device pointer array** — 支持任意行表；但需要额外 metadata 上传/工作区，且 CUDA Graph 生命周期更复杂，否决。
- **连同 attention 一起 batch 化** — 潜在收益更大；但 split-KV attention 的 grid/workspace/layout 契约显著更复杂，先独立评审，不在本改动混入。

## Consequences

- **收益**：连续布局下每层 scatter 从 B 次 launch 降为 1 次，batch graph 节点数下降；单行 scalar 路径不变。
- **代价**：新增一个专用 kernel 与 contiguous-layout 检测；非连续调用仍走旧逐行路径，因此性能收益依赖 FFI batch decode 的真实布局。

## Verification

新增 fused batch 与逐行 scatter 的 pool 逐元素等价测试。RTX 4090 串行全量 `ctest` 276/276 passed；B=8、24 层 CUDA Graph 孤立 scatter 链 0.214391→0.029143 ms（7.357×），归档在 `docs/performance/results/2026-11-29-rtx4090-batch-scatter.md`。
