# Agent Note: 融合 paged KV scatter

Status: implemented

## Problem

paged attention 每层把新 K/V 分别用两次 `paged_scatter_blocks` 写入物理 pool。decode 时两者几何、块表与位置完全相同；分开执行多一次小 kernel launch，并重复计算 token/block/chunk 索引。

## Decision

新增 `paged_scatter_blocks_kv` host/device 变体：一个线程仍负责一个 `(token, channel)` 元素，但同一次索引计算后同时写 K 与 V。非法块 id 的跳过语义与旧 scatter 完全一致。Transformer paged 路径改用融合入口；旧单张量 API 保留给测试与调用方。

## Alternatives considered

- **把 scatter 融合进 attention** — 可再少一次 launch；但 scatter 是 cache 写路径，attention 还分 legacy/direct/split-KV 多分支，合并会把 cache 布局契约缠进 attention kernel，本次否决。
- **只融合 device decode 变体** — 改动更小；但 host prefill 路径有同样重复索引，且双变体共用同一语义，保留分裂反而增加理解成本，否决。
- **保持两次 scatter** — 最简单；但 decode 每层固定多一次小 kernel 边界，与已确认的小 kernel 长尾直接相关，否决。

## Consequences

- **收益**：每层 paged scatter 少一次 launch，并避免重复块表/位置索引计算；非法块表防护语义不变。
- **代价与已知上限**：新增 K/V 专用入口；仍保留旧单张量 API，kernel 表面增加。收益主要是 kernel 边界减少，不改变 attention 计算或 KV cache 布局。FFI paged decode 满足 epilogue 门控时，该 scatter 阶段进一步包含在 [2026-12-23-qkv-epilogue-fusion](2026-12-23-qkv-epilogue-fusion.md) 的单 kernel 内；prefill 与回退路径仍使用本入口。

## Verification

RTX 4090 clean rebuild 中 `ctest` 273/273 passed（新增 fused 与 separate pool 逐元素等价测试）。decode 形状 `num_tokens=1, chunk_dim=128` 的 device-position microbenchmark 中 separate K/V scatter 0.00566 ms，fused 0.00290 ms（kernel pair 1.947×）。24 层 CUDA Graph replay 孤立 kernel 链 0.05353→0.02722 ms（1.967×，约 1.096 µs/layer）。远程环境无 GGUF，未测量端到端 TPOT；证据归档在 `docs/performance/results/2026-11-29-rtx4090-paged-scatter-kv.md`。
