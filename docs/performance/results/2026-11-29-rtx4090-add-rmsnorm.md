# 2026-11-29 RTX 4090 add+RMSNorm 融合验证

## Provenance

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（sm_89），驱动 570.86.10 |
| CUDA Toolkit | 12.8（nvcc 12.8.61） |
| 构建 | CMake Release，`-DCMAKE_CUDA_ARCHITECTURES=89` |
| 远程目录 | `/root/tiny-llm-audit`（`git archive HEAD` 后覆盖被测补丁文件） |
| 基线测试 | patch 前 `ctest`：270/270 passed |
| 补丁测试 | patch 后 `ctest`：271/271 passed（含新增 fused 等价性测试） |

## 优化内容

新增 `kernels::add_rmsnorm_inplace`：

```text
hidden = hidden + attn_output
norm_output = rmsnorm(hidden) * rms_ffn_weight
```

用于替代每个 Transformer layer 中相邻的 attention residual `add_inplace`
与 FFN input `rmsnorm`。残差加法仍按旧路径的 FP32 加法并 round-to-half
后再参与 RMS reduction；新增 kernel 级测试与分开执行逐元素相等。

## Microbenchmark

测量脚本：`data/2026-11-29-add-rmsnorm/bench_add_rmsnorm_ab.cu`。`hidden=896, eps=1e-6`，每点
20 warmup + 200 iteration，两个方向各测两轮取均值；默认 stream、
`cudaDeviceSynchronize` 前后计时，与仓库现有 `tiny_llm_kernel_bench` 同口径。
输入为零初始化；该 kernel 无数据依赖分支，因此主要用于测量 kernel 边界/
调度成本，不应用于推断数值敏感性。

| batch rows | separate add+rmsnorm ms | fused ms | speedup |
|---:|---:|---:|---:|
| 1 | 0.00583 | 0.00290 | 2.009× |
| 4 | 0.00571 | 0.00291 | 1.960× |
| 8 | 0.00573 | 0.00298 | 1.925× |
| 64 | 0.00564 | 0.00294 | 1.917× |
| 128 | 0.00565 | 0.00333 | 1.695× |


## CUDA Graph replay microbenchmark

因为生产 decode 可启用 CUDA Graphs，另用 `data/2026-11-29-add-rmsnorm/bench_add_rmsnorm_graph.cu`
把 24 层同类 pair 捕获进一张 graph 后 replay（20 warmup + 200 iteration，两个方向各两轮取均值）：

| graph 内容 | 24 层 pair 总耗时 |
|---|---:|
| separate add+rmsnorm | 0.07164 ms |
| fused add+rmsnorm | 0.05353 ms |

对应 graph 内该 kernel 链 **1.338×**，折合每层节省约 **0.754 µs**。这仍不是端到端
TPOT 测量；若机械按 24 层折算约 18.1 µs/token，也只是该孤立 kernel 链的理论上界。

## 解释与边界

- 收益来自减少一次小 kernel 边界/launch，而不是减少算法复杂度或显著 DRAM 流量。
- 对 Qwen2.5-0.5B 的 24 层 decode，理论上每层少一次边界；但本次远程环境没有
  GGUF 模型，**未测量端到端 TPOT**。不得把 microbenchmark speedup 直接写成
  end-to-end speedup。
- FFN residual add 到下一层 attention RMSNorm 跨 layer 边界，本次未融合。
- 大 batch rows=128 仍有收益但降至 1.695×；更长 prefill 的收益需要按实际
  prompt shape 另行测量。

## 原始文件

- `data/2026-11-29-add-rmsnorm/bench_add_rmsnorm_ab.cu`
- `data/2026-11-29-add-rmsnorm/bench_add_rmsnorm_graph.cu`
- `data/2026-11-29-add-rmsnorm/add-rmsnorm-graph.txt`
- `data/2026-11-29-add-rmsnorm/add-rmsnorm-ab.txt`
- `data/2026-11-29-add-rmsnorm/ctest-before.log`（**未归档**：归档时被根 `.gitignore`
  的 `*.log` 规则吞掉且例外未覆盖子目录，原始日志已不可恢复；上文 ctest 汇总是唯一记录）
- `data/2026-11-29-add-rmsnorm/ctest-after.log`（同上，未归档）
- `data/2026-11-29-add-rmsnorm/kernel-bench-before.csv`
