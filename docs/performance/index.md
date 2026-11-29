# 性能

> **诚实声明**：所有数字均可通过仓库内脚本（`tiny_llm_bench`）复现，
> 并记录硬件 / commit / 命令（见 [对比方法论](./benchmark-methodology)）。

## 当前已验证的内容

| 项目 | 验证方式 | 状态 |
|------|----------|------|
| W8A16 矩阵乘数值正确性 | GTest + 与 FP16 参考实现差分对比 | ✅ |
| Attention / RMSNorm / RoPE kernel | GTest 单元测试 | ✅ |
| KV Cache 分配与回收 | 单元测试 + 不变量检查 | ✅ |
| GGUF 解析与反量化（F16/F32/Q4_0/Q5_0/Q8_0/Q4_K/Q6_K） | Q4_0/Q5_0/Q4_K/Q6_K 与 Python gguf 合成块参考差分；真实 Q4_K_M 覆盖 Q5_0/Q4_K/Q6_K | ✅ |
| 真实模型端到端生成 | Qwen2.5-0.5B-Instruct（Q4_K_M）在 RTX 3060 上验证 | ✅ |
| 吞吐 / 延迟 / 显存基准 | `tiny_llm_bench`（同请求 TTFT / TPOT / tok/s / 常驻显存差值） | ✅ |

## 正式基准快照（2026-08-23，schema v2）

| 环境 | 值 |
|------|----|
| 硬件 | RTX 3060 Laptop 6GB，CUDA runtime 12.0，驱动 610.88 |
| 模型 | Qwen2.5-0.5B-Instruct GGUF Q4_K_M（重量化为 W8A16） |
| commit | `565da79`（clean） |
| 协议 | 5 组独立进程对，每进程 3 warmup + 10 timed iterations |

| 指标 | Graph off | Graph on | 变化 |
|------|-----------|----------|------|
| TTFT p50 跨进程中位数 | 9.072 ms | 8.822 ms | -2.8%（配对口径无稳定改善） |
| TPOT mean 跨进程中位数 | 8.322 ms | 5.225 ms | **-37.2%** |
| decode 吞吐跨进程中位数 | 120.168 tok/s | 191.384 tok/s | **+59.3%** |
| 常驻显存差值 | 3364 MB | 3368 MB | +4 MB（非真实峰值） |

复现命令、10 个进程的原始 JSONL、机器可读聚合、模型哈希与结论边界见
[2026-08-23-cuda-graphs-ab](results/2026-08-23-cuda-graphs-ab.md)。
2026-08-18 schema v1 和 kernel microbench 只保留为优化沿革，不与 schema v2 混算；
见 [2026-08-18-decode-optimization](results/2026-08-18-decode-optimization.md)。

## kernel 级基准：direct paged decode 三路对比（2026-09-14，schema `tllm-dpa-kernel-bench-v1`）

`tiny_llm_kernel_bench --dpa-bench` 在**同一份逻辑 K/V** 上比较 `legacy`
（gather ×2 + 连续 attention）、`contiguous`（连续 attention，上界参考）与 `direct`
（`attention_decode_paged`），并单独报告两条 gather 的耗时。正确性逐位相等（32/32）
先于计时。

| 项 | 值 |
|----|----|
| 硬件 | RTX 5070 Ti 16GB（sm_120），CUDA 13.3.73 / 驱动 615.65.06 |
| commit | `b6f6138`（clean）；被测 kernel 为 `ce93564`（PR-3 / #9） |
| 采样 | 每样本 100 次调用均值 × 1000 次/repeat × 3 repeat；4 s 时钟预热；32 shape 中 17 个收敛 |
| 结论 | **`direct` 在 `visible ≤ 128` 更快（主要省 2 次 launch），在 `visible ≥ 512` 慢 3%–15%；当时不支持只把 direct 单遍改为默认** |

完整表格、分解、收敛限制与 ncu 证据见
[2026-09-14-rtx5070ti-dpa](results/2026-09-14-rtx5070ti-dpa.md)。

## kernel 级基准：split-KV decode attention（2026-09-15，schema `tllm-dpa-kernel-bench-v2`）

`--dpa-bench --num-splits 1,2,4,8,16` 在 PR-5 同协议下追加 `*_splitkv` 路径
（contiguous / direct / legacy × 5 个 num_splits），回答"把长上下文拆成多个
partial 再 combine 能否解开 14-block 并行瓶颈"。等价性：`num_splits=1` 逐位
等于单遍（96/96），`num_splits>1` 在 2e-3 容差内（384/384，实测最大
`6.1e-05`）。

| 项 | 值 |
|----|----|
| 硬件 | RTX 5070 Ti 16GB（sm_120），CUDA 13.3.73 / 驱动 615.65.06 |
| commit | `2eb97b2`（clean）；被测 kernel 为 `508df46`（PR-B） |
| 采样 | 同 PR-5；32 shape 中 4 个全部路径 CV ≤ 10%（均在 `visible ≥ 1024`） |
| 结论 | **`visible ≥ ~256` 起 split-KV 占优，`visible=2048` 时 `direct_splitkv@16` 比单遍 direct 快 6.0×；`visible ≤ 129` 回退最多 ~1.9×；当时不支持只把 split-KV 改为默认** |

ncu 佐证：occupancy 8.35% → 13.08%（≈block 数 14→112 / 70 SM），SM
throughput 0.86% → 6.04%；机制是块间并行掩盖 latency，不是 occupancy 饱和。
完整表格与限制见
[2026-09-15-rtx5070ti-splitkv](results/2026-09-15-rtx5070ti-splitkv.md)。

## 当前 paged decode 默认（2026-11-29，RTX 4090 复核）

上面两节是 RTX 5070 Ti 上“单独翻转某一个开关”的历史结论。2026-11-29 RTX 4090
完整 sweep 后，默认配置改为**组合**：`TLLM_PAGED_ATTENTION` 未设置时走
`direct/auto`，`TLLM_ATTN_SPLITKV` 未设置时 direct/auto 默认 `8`；显式
`TLLM_PAGED_ATTENTION=legacy` 且未设置 split 时仍回退到旧的 legacy + 单遍语义。

RTX 4090 上 `direct_splitkv@8` 相对旧 legacy 单遍在全部测量 shape 上更快
（约 **1.37×–4.83×**）；选择 8 而非 16 是为降低短窗口固定开销。该结论仍是
kernel-only，不包含完整 layer、CUDA Graph 或 serving，不能写成端到端 TPOT/TTFT。
split>1 改变 fp32 归约顺序，只承诺在 split-KV oracle 容差内一致，不承诺与旧单遍
逐位相同。证据见
[2026-11-29-rtx4090-dpa](results/2026-11-29-rtx4090-dpa.md) 与
[2026-11-29-rtx4090-direct-splitkv8-defaults](results/2026-11-29-rtx4090-direct-splitkv8-defaults.md)。

## 真实 GGUF FFI batch decode matrix（2026-11-29，RTX 4090）

真实 Qwen2.5-0.5B-Instruct Q4_K_M、B=8、prompt=448、100 decode step 的 FFI
口径下，默认 batch decode + CUDA Graph 为 **3.459825 ms/step**，row-wise +
graph 为 **13.110602 ms/step**（step 时间比 **3.789×**）。该口径不是 serving
吞吐承诺，但补齐了此前只有合成 GGUF 的集成证据。同一 matrix 还捕获并复核了
scalar FFI decode graph 块表增长漏读 bug；修复后 `row_graph` 与 `row_eager`
checksum 一致。见
[2026-11-29-rtx4090-realmodel-ffi-batch](results/2026-11-29-rtx4090-realmodel-ffi-batch.md)。

## 章节

- [基准测试](./benchmarks) - 基准测试方法与计划
- [对比方法论](./benchmark-methodology) - 与 llama.cpp 对比的可复现方法
- [分析指南](./profiling-guide) - nsys / ncu 具体操作与必记指标
- [优化](./optimization) - 已实现的优化与路线图
- [分析](./profiling) - Nsight 方法概览
