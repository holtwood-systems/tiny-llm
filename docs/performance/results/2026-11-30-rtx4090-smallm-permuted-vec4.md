# RTX 4090 oproj/down small-M 列内置换向量化 GEMM（微基准→FFI 证据链）

日期：2026-11-30。硬件：RTX 4090（远程）。模型：qwen2.5-0.5b-instruct-q4_k_m.gguf
（SHA256 74a4da8c…）。结论边界：仅适用于该模型/硬件/口径，不外推。

## 1. 瓶颈归因微基准（round1 + round2）

harness 与原始数据：`data/2026-11-30-smallm-oproj-down-decomp/`（bench_smallm_decomp.cu、
bench_smallm_decomp2.cu、decomp_result.csv、decomp2_result.csv）。
方法：24 层独立权重 chain（oproj+down 合并工作集 123MB > 72MB L2，贴近生产冷流），
CUDA graph capture+replay，events 计时，变体逐轮交替；逐轮方差约 0.01%。
memcpy D2D 有效读带宽参考：459.6 GB/s（同工作集）。

round1 关键数字（down 形状 K4864/N896，per_kernel_us）：

| M | v0_base | v1_shiftdiv | v2_noinput | v3_memonly | v4_unroll4 | v5_vec4w |
|---|---------|-------------|------------|------------|------------|----------|
| 8 | 41.6 | 29.8 | 15.4 | 14.4 | 38.3 | 24.8 |
| 2 | 15.4 | 15.5 | 14.9 | 14.4 | — | — |

combo（oproj+down 配对，生产口径）：

| M | v0 | v1 | v5 |
|---|----|----|----|
| 8 | 25.2 | 18.2 | 15.3 |
| 4 | 17.7 | 14.9 | 8.1 |
| 2 | 9.6 | 9.6 | 7.8 |

round2 关键数字（combo per_kernel_us）：

| M | v0 | v6_permvec4 | v7_cols2 | v8_permvec4c2 |
|---|----|-------------|----------|----------------|
| 2 | 9.6 | 7.38 | 更差 | 更差 |
| 4 | 17.7 | 9.61 | 更差 | 更差 |
| 8 | 25.2 | 17.69 | 更差 | 更差 |

（v7/v8 逐值见 decomp2_result.csv；列阻塞方向明确否定。）

归因结论：
1. 整数除法 `k/group_size` 是大头（down M=8 v0→v1 省 28%）。
2. 权重流地板 v3≈14.4us 不随 M 变；M=2 已贴地板——内存并行度受限而非带宽受限。
3. input 重复读取成本随 M 增长（v1→v2 差距，M=8 时显著）。
4. v4 手工 4x 展开更差（寄存器 40→48 无 spill，ILP 模式变坏）——负结果。
5. v5 vec4 最快但改变 k→lane 映射非逐位；v6 置换布局达到同等向量化的同时
   保持每 lane k 子集与累加顺序——**bitwise（bad_bits=0）**。

## 2. 生产实现

- `kernels/transpose_weights.cu`：`transpose_int8_permuted`（K%128==0 时列内置换
  双射 `pos(r)=(r&~127)|((r&31)<<2)|((r>>5)&3)`，否则退化为标准转置）。
- `kernels/w8a16_matmul.cu`：`w8a16_matmul_smallm_permuted_kernel<2/4/8>` +
  `w8a16_matmul_m1_permuted_kernel` + `w8a16_matmul_permuted` 调度入口。
- scoped：仅 wo/w2（transformer.cpp 四处非融合调用点）；融合 kernel 消费的
  wq/wk/wv/w1/w3 布局不变。
- 调度契约与回退见决策笔记
  `.agents/notes/implemented/feature/2026-11-29-oproj-down-smallm-efficiency.md`。

## 3. 正确性

- ctest 284/284 通过 0 失败。新增：
  - `PermutedFastPathBitwiseMatchesScalarDispatch`：M∈{1,2,4,8}×{N896/K896,
    N896/K4864}+K256 非生产形状+gs=256 边界，permuted 入口 vs 标量 transposed
    dispatch **逐位（memcmp）一致**。
  - `PermutedEntryNonConformingFallsBack`：K%128!=0 时输出与标准调度逐位一致。

## 4. FFI 交替 A/B（graph on，TLLM_BATCH_DECODE=1，3 轮交替，6 步/轮取均值）

| B | A(baseline) ms/step | B(permuted) ms/step | 变化 | 逐轮范围 |
|---|--------------------|--------------------|------|----------|
| 1 | 2.1805 | 1.8072 | −17.1% | −12.3%~−24.7%（round1 含暖机） |
| 2 | 1.8784 | 1.8148 | −3.4% | −2.9%~−4.0% |
| 4 | 2.6275 | 2.3614 | −10.1% | −10.0%~−10.1% |
| 8 | 3.3346 | 3.1067 | −6.8% | −6.7%~−6.9% |

逐轮原始数据：`data/2026-11-30-smallm-oproj-down-decomp/ab_permuted_ffi_result.txt`。
每个 B 值内两臂 checksum canary 逐位一致（B1 cks=389、B2/4/8 cks=318）。
B4/B8 逐轮方差 <0.1%。B2 收益最小与该 B 下 oproj/down 占 wall 比例最小
（且 M=2 本已接近权重流地板）一致；B8 kernel 口径 −30% 换算 wall 预测约
−11.5%，实测 −6.8%——微基准为孤立 chain 冷流口径，生产 graph 内 L2 状态与
kernel 重叠不同，不作换算承诺。

注：harness 带 CUPTI 采集，wall 含采集开销，两臂一致、仅相对比较有效；
checksum canary 逐臂一致（非完整 logits 证明）。

## 5. 边界

- 未测 serving 闭环；serving 复测需另行立项。
- M∉{1,2,4,8} 的 prefill 路径不变；gs≠128 倍数情形强制非转置慢路径（生产不存在）。
