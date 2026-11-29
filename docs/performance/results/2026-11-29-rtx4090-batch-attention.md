# 2026-11-29 RTX 4090 batch direct split-KV attention 融合

## Provenance

RTX 4090 / sm_89 / CUDA 12.8，Release 构建。比较对象为同一实现的两种分发：

- row-wise：`forwardPagedBatch` 内逐行发射 direct split-KV partial+combine；
- batched：连续 block table/decode_len 且 `visible_blocks` 一致时，一次 partial+combine 覆盖全部 batch 行。

## CUDA Graph 孤立 attention 链

几何接近生产 decode：B=8、24 层、14 Q heads、2 KV heads、head_dim=64、visible=512、split=8，200 次 replay 均值。`batch-attention-ab.csv` 使用零初始化与重复块表，是 launch-boundary 上界口径；`batch-attention-realistic.csv` 使用非零数据与行间不同物理块。

| 口径 | row-wise | batched | speedup |
|---|---:|---:|---:|
| 零初始化/重复块表，24 层孤立链 | 1.480120 ms | 0.308218 ms | 4.802× |
| 非零数据/不同物理块，24 层孤立链 | 1.922309 ms | 0.479640 ms | 4.008× |

## FFI batch CUDA Graph 口径

合成 GGUF，几何接近 Qwen2.5-0.5B：hidden=896、24 层、14 Q heads、2 KV heads、head_dim=64、FFN=4864、vocab=1024。B=8，初始 visible=449，100 个 decode step 中增长到 548；测量 `tinyllm_step` 墙钟，包含 host metadata/copy/sync。首轮 capture 已在 warmup 中完成，测量段为 batch graph replay。3 轮交替运行取中位数。

| 口径 | ms/step |
|---|---:|
| row-wise attention | 4.107294 |
| batched attention | 3.097828 |

- FFI 合成模型 batch graph step：**1.326×**
- 每步节省约 **1.009 ms**（B=8、visible 449–548）
- 这不是端到端真实模型 TPOT：权重为合成 GGUF，vocab 缩小，且测量仍包含固定 host 路径。

## 正确性

- `SplitKvBatchTest.BatchedPagedSplitKvMatchesRowwiseKernels`：通过；多 row、多 visible 长度（含 0）、非法 block id，batched 与逐行输出逐位一致。
- `FfiPagedDispatchTest.BatchDecodeMatchesScalarThroughCAbi`：通过。
- `FfiPagedDispatchTest.BatchDecodeGraphBucketsMatchScalar`：通过。
- targeted compute-sanitizer：memcheck 0 errors；racecheck 0 hazards / 0 warnings。
- 串行全量 ctest：277/277 passed（真实模型门控用例按既有条件 skip）。

## 边界

fast path 只在 direct+split、block table 连续、decode_len 连续、`visible_blocks` 一致且 batch≤8 时启用；其他布局保留逐行 fallback。CUDA Graph 孤立链数值只说明 attention kernel boundary，不应单独外推；FFI 合成模型结果也不声称真实模型端到端 TPOT。

原始文件：`data/2026-11-29-batch-attention/`。
