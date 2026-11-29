# Agent Note: 融合 residual add 与后续 RMSNorm

Status: implemented

## Problem

RTX 4090 baseline 显示 decode 的 elementwise 小 kernel 长尾约占 kernel 时间估算 26%。每个 Transformer layer 中 attention 输出投影后连续执行：

1. `add_inplace(hidden, attn_output)`
2. `rmsnorm(hidden, rms_ffn_weight, norm_output)`

两个 kernel 都只有约 2–3 µs，接近 launch/调度下限；但它们每层都执行，24 层后成本被放大。

## Decision

新增 `add_rmsnorm_inplace`：一个 block 负责一行，先把 residual add 按原有 FP32-add + half-round 语义写回 hidden，再在同一个 kernel 内计算 RMS reduction 并输出归一化结果。Transformer layer 用该融合 kernel 替代“attention residual add + FFN input RMSNorm”这一对相邻调用。FFN residual add 与下一层 attention RMSNorm 跨 layer 边界，本次不融合。

## Alternatives considered

- **融合 FFN add 与下一层 attention RMSNorm** — 理论上也少一次 launch；但跨 layer 边界，需要重排 model-level loop 或改变 layer API 语义，复杂度和回归风险更高，本次否决。
- **只依赖 CUDA Graphs** — Graphs 已证明能降低 TPOT；但 graph 仍要逐 kernel 执行，融合减少的是图中节点数和 kernel 边界，不是重复做同一件事，否决。
- **融合更多 elementwise 链** — 如 bias/RoPE/KV append；这些涉及不同布局、device position 与 cache 语义，收益/风险不清，本次不做。

## Consequences

- **收益**：每层 decode 少一次小 kernel launch；隐藏态更新与 FFN 输入归一化保持同一数据流，不改变公开模型结构。
- **代价与已知上限**：融合 kernel 仍需写回 hidden 并读取计算 RMS，主要节省 launch/kernel 边界，不声称降低 DRAM 流量一个数量级。FFN add 到下一层 RMSNorm 的跨层融合仍未做。

## Verification

RTX 4090 clean build 中 patch 前 ctest 270/270 passed，patch 后 271/271 passed（新增 fused 等价性测试）。`hidden=896` microbenchmark 中 separate add+rmsnorm 0.00564–0.00583 ms，fused 0.00290–0.00333 ms（batch rows 1–128，1.695×–2.009×）。24 层 CUDA Graph replay 孤立 kernel 链 0.07164→0.05353 ms（1.338×，约 0.754 µs/layer）。远程环境无 GGUF，未测量端到端 TPOT；证据归档在 `docs/performance/results/2026-11-29-rtx4090-add-rmsnorm.md`。
