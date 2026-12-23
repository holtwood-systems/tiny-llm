# Agent Note: 融合 Q/K/V bias 小 kernel

Status: implemented

## Problem

Qwen2 系模型的 Q/K/V projection 后分别执行 3 个 `add_bias_inplace` 小 kernel。decode 时每个 kernel 只有约 2–3 µs，接近 launch/调度下限；24 层后 kernel 边界成本被放大。RTX 4090 baseline 已把 elementwise 长尾列为 Top 3 瓶颈之一。

## Decision

新增 `add_bias_qkv_inplace`：一次 launch 内按相同 FP32-add + half-round 语义更新 Q、K、V 三块 buffer。Transformer 只有在三个 bias 都存在时使用融合路径；任一 bias 缺失时保留原逐张量 fallback。w8a16 matmul 本体不加入 bias 参数。

## Alternatives considered

- **把 bias 融合进 w8a16 matmul** — 理论上连 elementwise kernel 都消失；但 w8a16 当前有 reference/tiled/M=1 transposed/small-M 多条 dispatch，逐路径注入 bias 会扩大核心数值 kernel 的契约与测试矩阵，复杂度和回归风险高，本次否决。
- **保持 3 个独立 add kernel** — 最简单且已正确；但 decode 每层固定多两次小 kernel 边界，与已确认的 elementwise 长尾直接相关，否决。
- **融合 bias + RoPE** — 还能少一次 launch；但 RoPE 只作用 Q/K，不作用 V，且涉及 head/position 映射，语义边界更复杂，本次不做。

## Consequences

- **收益**：偏置完整时每层 decode 少两次小 kernel launch；数值语义与逐张量 add 完全相同。
- **代价与已知上限**：新增一个 QKV 专用 elementwise kernel；只在三个 bias 同时存在时启用。收益仍主要是 kernel 边界减少，不改变 GEMM 计算或 DRAM 流量模型。FFI paged decode 满足 epilogue 门控时，该 bias 阶段进一步包含在 [2026-12-23-qkv-epilogue-fusion](2026-12-23-qkv-epilogue-fusion.md) 的单 kernel 内；连续 KV decode 满足对应门控时包含在 [2026-12-23-contiguous-kv-epilogue-fusion](2026-12-23-contiguous-kv-epilogue-fusion.md) 内；prefill 与其余回退路径仍使用本入口。

## Verification

RTX 4090 clean rebuild 中 `ctest` 272/272 passed（新增 fused 与 separate 逐元素等价测试）。`rows=1, q_cols=896, kv_cols=128` microbenchmark 中 separate Q/K/V bias 0.00855 ms，fused 0.00290 ms（该 kernel group 2.950×）。24 层 CUDA Graph replay 孤立 kernel 链 0.06355→0.02286 ms（2.781×，约 1.696 µs/layer）。远程环境无 GGUF，未测量端到端 TPOT；证据归档在 `docs/performance/results/2026-11-29-rtx4090-qkv-bias.md`。
