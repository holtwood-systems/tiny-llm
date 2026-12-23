# Agent Note: gate/up 投影后 SiLU-mul epilogue 融合

Status: implemented

## Problem

decode FFN 此前已经把 gate/up 两个 W8A16 投影融合到一个 small-M kernel，但仍按两阶段执行：

1. `w8a16_matmul_smallm_fused_*` 写 half 精度的 `ffn_gate` 与 `ffn_up`；
2. `silu_mul_inplace` 再逐元素读回二者，计算 `silu(gate) * up` 并覆写 `ffn_gate`。

RTX 5070 Ti CUPTI 归因中，独立的 SiLU-mul 约 32–33 μs/step（24 层合计），也是每层一个
kernel/graph 节点。它本身读写很小，主要成本是 kernel 边界与额外往返。
[FFN down residual epilogue](2026-12-24-ffn-down-residual-epilogue.md) 已证明：只要先复现
GEMV 的 half round-trip，再在 epilogue 中按原 elementwise 契约计算，就可以做到
fused-vs-chain bitwise 一致。

结构性难点是原 gate/up fused kernel 把两个矩阵放进扁平 column space：负责 gate 列 c 的
warp 通常不负责 up 列 c。不能在不改变调度的情况下直接把两个输出配对。

## Decision

decode fast permuted small-M 路径现在使用 `w8a16_matmul2_silu_mul_same_input_permuted`：
一个 warp 负责相同列编号的 gate/up 两列，在一次 k 循环中同时读取两条独立权重流，并维护
gate/up 两组累加器。每个输出的 lane-k 子集、累加顺序与 warp 树归约仍与原 fused
projection 完全一致，因此 GEMV 中间值 bitwise 不变。lane0 先把两个 fp32 sum 分别 round
到 half（复现原写回），再按 `silu_mul_inplace` 完全相同的浮点操作顺序执行
`float silu = g / (1.0f + expf(-g)); out = half(silu * u)` 写最终 `ffn_gate`。

该布局把 warp 数减半，但每个 warp 的在途权重字节翻倍，并复用 input lane 值。原型测量
推翻了最初的并行度顾虑：24 层独立权重 CUDA Graph 段中，同 warp 双矩阵在 M=1/2/4/8
均优于块内跨 warp 配对与原 chain；M=8 优势最大。旧 small-M 单矩阵列阻塞负结果不直接
适用于这里，因为本设计是自然矩阵配对，并且有两条独立权重流带来的 memory-level
parallelism。

生产门控保持保守：仅 cc major 12、M∈{1,2,4,8}、K%128==0、group_size%128==0、gate/up
group_size 相同且转置/置换指针齐全时启用。prefill 大 M、非 conforming layout、缺指针、
group_size 不一致与其他架构回退原 fused/separate projection + `silu_mul_inplace` 链。
fused 成功时不写 raw `ffn_gate`/`ffn_up` scratch；外部公开行为只看 SiLU-mul 后的 down
projection 输入。

同时不追求 attention O projection residual epilogue：当前 attention 已经把 residual add 与
后续 RMSNorm 合成一个 `add_rmsnorm_inplace` kernel；把 add 前移进 O GEMV 只会把该 kernel
拆回 RMSNorm，kernel 数不减少。

## Alternatives considered

- **保持独立 SiLU-mul kernel** — 实现最简单、scratch 语义直观；但每层保留一个本可在同一
  所有权边界内消除的 kernel 节点，24 层约 32–33 μs/step eager device time，否决。
- **块内跨 warp 配对（paired4）** — 总 warp 数与原 fused projection 相同，shared memory 只
  交换两个 half；直觉上最保守。原型 CUDA Graph 段 M=1 median 约 0.297 ms，落后于同 warp
  双矩阵约 0.287 ms；M=8 约 0.784 ms，大幅落后于同 warp 双矩阵约 0.535 ms。块内同步还把
  gate/up warp 的尾延迟耦合在一起，否决。
- **每列 2 warp 配对（pair1）** — block 更小、配对关系更直接；但初始 M=1 原型 median 约
  0.308 ms，几乎不优于原 chain 且明显落后于同 warp 双矩阵，否决。
- **沿用扁平 column space 后跨 block 原子/信号量配对** — 不改变 warp 池形状；但引入类似
  split-KV fan-in 的跨 block 同步，只为 2 个 half 交换代价过高，否决。
- **把 SiLU 数学改成快速近似或重排** — 可能更快；但破坏当前 bitwise 目标，否决。
- **只做 attention O projection residual epilogue** — 表面上与 down residual 对称；但
  attention residual 已经与后续 RMSNorm 融合，前移 add 不减少 kernel 数，否决。

## Consequences

收益：RTX 5070 Ti 真实模型 FFI strategy 2 B=1 eager CUPTI 归因中，kernel 数稳定从
221/step 降至 197/step；gate/up+SiLU 子链约 338→301 μs/step（两轮 1.124×/1.119×），
step 内 total kernel duration 算术和下降 2.59%/2.24%。24 层 M=1 CUDA Graph 段 median
0.31125→0.28990 ms（1.074×）。production `tiny_llm_bench` long prompt 四轮 TPOT delta
均为负，median -1.00%，但这仍接近本机噪声 floor，只作为方向一致证据。

batch 收益更强：strategy 1 paged B=8 eager CUPTI 归因中，kernel 数 222→198/step，
gate/up+SiLU 子链 825.302→580.999 μs/step（1.420×），step 内 total kernel duration
算术和下降 6.96%，final checksum 不变。该结果与 isolated M=8 原型中 dual 相对 chain
约 1.512× 一致，说明同 warp 双矩阵的收益不只是少一个 elementwise kernel，也包括 batch
small-M GEMV 权重流形态改善。strategy 1 paged B=8 production CUDA Graph wall（prompt448、
30 decode step、4 轮交替 paired）median 下降 6.96%，四轮均为负且 checksum 相同；这是
固定合成工作负载下的生产路径证据，不外推其他 batch、模型或自然文本 serving。

代价与边界：同 warp 双矩阵加倍每 warp 累加器与权重流，寄存器压力随 M 增大；因此仅对
已验证的 cc 12.x 启用，不外推其他架构。fused 路径不再写 raw gate/up scratch，调试可见性
下降。production 没有运行时开关，回滚粒度是本批改动。prefill 大 M 不走该 kernel。

重访触发：若支持新架构、改变 small-M GEMV 列阻塞/向量宽度、扩展 batch decode graph
benchmark 到更多 batch/上下文，或新增 raw gate/up scratch 消费者，必须重新审计本决策。尤其 B=8 的 device-time
证据提示 batch small-M GEMV 可能是比继续消除小 kernel 更大的下一优化方向。

## Verification

- `GateUpSiluEpilogueMatchesProjectionSiluBitwise`：M=1/2/4/8、生产形状 K=896,N=4864,
  gs=128 及尾形 fused-vs-chain 全量 bitwise 一致；`GateUpSiluEpilogueRejectsNonConforming`
  覆盖 M=3、gs=64、K=96 与空指针回退。
- 完整 `ctest`（真实 Qwen 模型 fixture 启用）302/302 通过；仅既有可选第二模型 fixture 因
  模型不存在跳过。
- targeted FFI/paged/CUDA Graph 门禁 7/7，包括 paged-vs-contiguous、scalar/batch graph 等价
  与 `InferenceEngineTest.CudaGraphsGenerateMatchesNonGraph`。
- targeted compute-sanitizer memcheck **0 errors**、racecheck **0 hazards**（含 batch decode
  C ABI 测试）。
- FFI strategy 2 B=1 base/fused 两轮 final checksum 均为 `10143092167174866767`；strategy 1
  paged B=8 eager CUPTI final checksum 均为 `2644008753922845996`；production graph wall
  四轮 final checksum 均为 `2089185515900879988`。
- 原始数据、harness、分析脚本与完整测试日志归档在
  [证据报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-gateup-silu-epilogue.md)
  与 [数据目录](../../../../docs/performance/results/data/2026-12-24-gateup-silu-epilogue/)。
