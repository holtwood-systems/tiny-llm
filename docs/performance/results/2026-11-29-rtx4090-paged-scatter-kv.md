# 2026-11-29 RTX 4090 paged KV scatter 融合验证

## Provenance

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（sm_89），驱动 570.86.10 |
| CUDA Toolkit | 12.8（nvcc 12.8.61） |
| 构建 | CMake Release，`-DCMAKE_CUDA_ARCHITECTURES=89` |
| 远程目录 | `/root/tiny-llm-audit`（`git archive HEAD` 后覆盖被测补丁文件） |
| 基线状态 | 已包含 Q/K/V bias 融合；paged K/V scatter 仍分 2 个 kernel |
| 补丁测试 | patch 后 `ctest`：273/273 passed（含新增 fused 等价性测试） |

## 优化内容

新增 `paged_scatter_blocks_kv` host/device 变体。K/V 的 token、块表、块内偏移完全相同，
融合 kernel 对每个 `(token, channel)` 元素只计算一次索引，然后同时写 K/V pool。非法块 id
仍按旧语义跳过写入；旧单张量 API 保留。

## Microbenchmark

测量脚本：`data/2026-11-29-paged-scatter-kv/bench_paged_scatter_ab.cu`。decode 形状
`num_tokens=1, chunk_dim=128, block_size=16`，device-position 变体，20 warmup + 200 iteration，
两个方向各两轮取均值。

| 路径 | 单次耗时 |
|---|---:|
| separate K/V scatter（2 launches） | 0.00566 ms |
| fused K/V scatter（1 launch） | 0.00290 ms |

该 kernel pair 层面 **1.947×**。

## CUDA Graph replay microbenchmark

24 层孤立 scatter 链 graph replay：

| graph 内容 | 24 层链总耗时 |
|---|---:|
| separate K/V scatter（48 nodes） | 0.05353 ms |
| fused K/V scatter（24 nodes） | 0.02722 ms |

对应 graph 内孤立 kernel 链 **1.967×**，折合每层节省约 **1.096 µs**。这不是端到端 TPOT；
若机械按 24 层折算约 26.3 µs/token，也只是该孤立 kernel 链的理论上界。

## 解释与边界

- 收益来自减少一次小 kernel 边界并复用索引计算；不改变 KV pool 布局、块表契约或 attention 语义。
- 远程环境没有 GGUF 模型，**未测量端到端 TPOT**。
- direct paged attention 跳过 gather，但 scatter 仍在每层执行，因此该优化与 direct/legacy 选择正交。
- batch decode 的逐行 scatter 仍可能受行循环限制；本证据只覆盖单行 decode 形状。

## 原始文件

- `data/2026-11-29-paged-scatter-kv/bench_paged_scatter_ab.cu`
- `data/2026-11-29-paged-scatter-kv/paged-scatter-ab.txt`
- `data/2026-11-29-paged-scatter-kv/ctest-after.log`（**未归档**：归档时被 `.gitignore`
  `*.log` 规则吞掉，原始日志已不可恢复；上文 ctest 汇总是唯一记录）
