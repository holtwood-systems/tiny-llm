# 2026-11-29 RTX 4090 small-M W8A16 preload 审计负证据

## Provenance

RTX 4090 sm_89，CUDA 12.8，Release 构建。审计对象是 batch decode 已启用的 `w8a16_matmul_smallm_transposed_kernel<MVAL>`。结论：**不采纳 input-register preload，也不采纳本轮审计过的 vec4、split-warp 或每 warp 多列变体**；生产 kernel 保持原样。

原始数据与实验源码：`data/2026-11-29-smallm-preload-audit/`。

## 背景

prototype 把每个 k 步的 M 个 input 值先载入 `float a[MVAL]`，再读取权重和 scale。该变换不改变每个 accumulator 的乘加顺序；它只改变 load 调度，因此初看是一个低风险 bitwise-noop 优化。

## 孤立 kernel 证据（支持 prototype 的最强证据）

`tiny_llm_kernel_bench --smallm` 用同一源码树前后配对，重复 3 轮取中位数。input preload 在 M=4/8 的多个形状上稳定更快：

| 形状 | baseline | preload | 比值 |
|---|---:|---:|---:|
| M=4, K=896, N=896 | 0.0060 ms | 0.0051 ms | 1.176× |
| M=4, K=896, N=128 | 0.0055 ms | 0.0046 ms | 1.196× |
| M=4, K=4864, N=896 | 0.0242 ms | 0.0198 ms | 1.222× |
| M=8, K=896, N=896 | 0.0089 ms | 0.0077 ms | 1.156× |
| M=8, K=896, N=128 | 0.0083 ms | 0.0069 ms | 1.203× |
| M=8, K=4864, N=896 | 0.0391 ms | 0.0319 ms | 1.226× |

M=2 基本中性（0.987×–1.024×）。这些结果说明 prototype 在热 cache、重复同一形状的孤立 kernel 口径下确实有收益。

## 组合链与 FFI 反证

孤立 kernel 口径没有保留生产中的冷权重流式读取和跨 kernel cache 干扰。因此又构造了 24 层 CUDA Graph GEMM 链：每层按 q/k/v/o/gate/up/down 顺序发射 7 个生产形状，每层使用不同权重。该口径仍不是端到端 TPOT，但比单形状循环更接近 decode 的权重流式读取。

| 运行顺序 | baseline median ms/replay | preload median ms/replay |
|---|---:|---:|
| baseline 先跑 | 2.693530 | 2.720090 |
| preload 先跑 | 2.708787 | 2.720154 |

两种顺序下 preload 都没有收益；最佳单轮 preload 曾到 2.648146 ms，但不稳定，不能按最佳值采纳。

合成大几何 FFI batch graph 口径（B=8，3 轮）也未见收益：

| binary | median ms/step | 单轮 ms/step |
|---|---:|---|
| baseline | 3.141311 | 3.082446, 3.141311, 3.145528 |
| preload | 3.154193 | 3.154193, 3.181103, 3.068716 |

结果高度重叠，不能证明 preload 带来实际 step 收益。

## 机制约束

`cuobjdump -res-usage` 显示 preload 提高 small-M kernel 寄存器占用：

| kernel | baseline | preload |
|---|---:|---:|
| M=8 | 40 regs | 44 regs |
| M=4 | 40 regs | 43 regs |
| M=2 | 37 regs | 39 regs |

这与观察结果一致：热 cache 单形状循环更敏感于指令调度，preload 有收益；冷权重流式读取更敏感于 occupancy/内存并发，增加寄存器压力会抵消收益。该解释是合理归因，不是完整因果证明；无论归因如何，组合链与 FFI 都没有给出可采纳收益。

## 其他被审计方案

- `vec4`：四个真实形状只有约 1.032×–1.040×，且改变归约顺序，收益不足。
- `splitw`：q/k/v/down 单形状最高约 2.65×，但 gate/up 回退到 0.821×，且 split-warp 改变浮点归约顺序；不能作为无门控替换，也未证明值得引入形状门控与数值契约变化。
- 每 warp 多列（C2/C4）：不改变归约顺序，但收益随 M/N/K 与寄存器压力反转；M=8 gate/up 的 C2 有收益，q/k/v/down 明显退化，M=4 的 C2 更广泛退化，没有简单一致的 dispatch 规则。
- warp/block 重排但不增加并行度：基本中性，不能解决长 K 形状的占用问题。

## 结论

生产 `w8a16_matmul_smallm_transposed_kernel` 保持原样。孤立 microbenchmark 的正收益不足以采纳；组合链与合成 FFI 反证优先。后续若要继续优化 small-M GEMM，应先在“24 层不同权重的 CUDA Graph 组合链”口径下证明收益，再看单形状 microbenchmark，避免被热 cache 结果误导。
