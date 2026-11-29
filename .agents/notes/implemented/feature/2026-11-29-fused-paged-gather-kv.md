# Agent Note: 融合 paged KV gather

Status: implemented

## Problem

legacy paged decode/prefill 在 attention 前分别 gather K/V 到 scratch。两者使用相同可见长度、块表和几何；分开执行多一次 kernel launch，并重复计算 token/block/channel 索引。

## Decision

新增 `paged_gather_blocks_kv` host/device 变体：一个线程负责一个 `(token, channel)` 元素，同一次块表解析后同时读 K/V。非法块 id 时 K/V scratch 都写 0，保持旧语义。Transformer legacy paged 路径改用融合入口；direct attention 不经过 gather，不受影响。

## Alternatives considered

- **只保留 direct attention 并删除 gather** — direct 已证明可跳过 gather；但 legacy 仍是默认 fallback，且 prefill 设计包明确要求保留 gather 路径，本次否决。
- **把 gather 融合进 attention** — 可省 scratch 读写；但这正是 direct attention 已解决的另一路线，重复做会扩大 attention kernel 分支，本次否决。
- **保持两次 gather** — 最简单；但 legacy 路径每层固定多一次小 kernel 边界，本次否决。

## Consequences

- **收益**：legacy paged 路径每层少一次 gather launch，并复用索引计算；scratch/layout/attention 输入契约不变。
- **代价与已知上限**：新增 K/V 专用入口；direct 路径本来不做 gather，因此收益只覆盖 legacy/prefill。未改变 attention 或 cache 布局。

## Verification

RTX 4090 clean rebuild 中 `ctest` 274/274 passed。separate gather 0.00566 ms，fused 0.00288 ms（1.968×）；24 层 CUDA Graph replay 孤立链 0.04324→0.02116 ms（2.044×，约 0.920 µs/layer）。未测端到端 TPOT；证据见 `docs/performance/results/2026-11-29-rtx4090-paged-gather-kv.md`。
