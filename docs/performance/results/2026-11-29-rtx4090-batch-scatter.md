# 2026-11-29 RTX 4090 batch paged scatter 融合

## Provenance

RTX 4090 / sm_89 / CUDA 12.8，Release 构建。测量对象为 batch decode 中 contiguous block-table fast path：B=8、24 层、`chunk_dim=128`。CUDA Graph 孤立 scatter 链，500 次 replay 均值。

## 结果

| 口径 | 24 层链耗时 |
|---|---:|
| row-wise fused K/V scatter（192 nodes） | 0.214391 ms |
| batch fused K/V scatter（24 nodes） | 0.029143 ms |

- 孤立 scatter 链：**7.357×**
- 折合每层节省约 **7.719 µs**（B=8）

## 正确性

新增 `PagedKvTest.PagedScatterKVBatchMatchesRowwiseKernels`：连续 block-table batch kernel 与逐行 fused scatter 的 K/V pool 逐元素一致。FFI batch decode scalar 与 graph bucket 定向回归通过；串行全量 `ctest` 276/276 passed（真实模型门控用例按预期 skip）。并行 `-j8` 中既有 `KVCacheTest.CreateFailsOnHugeAllocationWithoutLeak` 因 device-wide `cudaMemGetInfo` 被并发分配污染出现一次假阳性，隔离复跑通过；这不是本 kernel 改动。

## 边界

该结果只测量 scatter kernel boundary；不包含 attention、GEMM、FFN 或端到端 TPOT。fast path 只在 batch 行 block table 连续且 stride=`max_num_blocks` 时启用；非连续布局保留逐行 fused scatter fallback。

原始文件：`data/2026-11-29-batch-scatter/`。
