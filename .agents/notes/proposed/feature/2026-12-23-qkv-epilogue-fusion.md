# Agent Note: QKV epilogue 融合（bias+rope+scatter 三合一 kernel）

Status: proposed

## Problem

每层 decode 在 qkv 投影与 attention 之间串行三个小 kernel：add_bias_qkv（1.51μs）、
apply_rope（1.32μs）、paged_scatter_kv（1.48μs，eager 口径）。GEMV 地板实验
（见 `docs/performance/results/2026-12-23-rtx5070ti-post-fusion-attribution-and-gemv-floor.md` §4）
证明小 kernel 耗时是启动/排空 + 延迟链地板，kernel 边界消除是唯一结构性杠杆。
三 kernel 融合后每层省 ~1.38μs（graph 口径实测），每 step ~33μs ≈ 端到端 ~2%。

## Proposal

单个 epilogue kernel：线程空间 [q pairs: Hq·half_d] [k pairs: Hkv·half_d] [v elems: kv_cols]。
q/k 线程拥有 (d, d+half_d) 对：fp32 bias 加法 → half 舍入（与原逐 kernel 链
memory round-trip 语义一致）→ rope 旋转；q 写回 q_buf，k 终值**同线程直写分页
cache**（省 k_buf 中间往返）；v bias 后直写 cache。零跨线程依赖、零归约，
bitwise 为构造性安全（最小化复现 dbg_rope.cu 0/64 已证明原理）。

## Alternatives considered

- **只融合 bias+rope（2→1）**：范围更小但省掉的是同一族边界；scatter 融合
  （直写 cache）才是省内存往返的大头，割裂实施性价比更低。
- **跨层 add_rmsnorm 融合**（既有 kernel 复用，边界省 ~1/layer）：同族但触及
  层循环抽象与多 decode 路径，正交；若实施应与本案打包评估合计收益（~5%）。
- **维持现状**：契约最简单；代价是每层 2 个 kernel 边界的结构性开销永久存在。

## Acceptance criteria

1. 探针层面 fused vs 三 kernel 链 bitwise bad_bits=0（q、pool_k、pool_v 全量）；
2. 生产集成后逐 token checksum 与基线逐位一致，ctest 全过；
3. graph 口径 24 层组合链提速 ≥1.5x（段），端到端 TPOT 配对测量确认 ≥1.5%；
4. 覆盖 direct-paged 与 contiguous scratch 两取址变体或显式门控回退。

## Risks

- **bitwise 未闭合（阻塞项）**：完整探针存在确定性差异（q 124/896，16-24 ULP
  级系统偏差集中出现于 head≥6；pool_k 单行全错且含符号翻转）未定位。已排除
  fp contraction（`-fmad=false` 重编译后同元素同模式复现）——确定为探针
  harness 或 kernel 索引逻辑差异而非数值噪声；最小复现 dbg_rope.cu（0/64）
  证明融合原理本身 sound。任何实施必须先定位此差异：若证实为 probe harness
  问题则按原设计推进；若涉及 fused kernel 索引设计则需修正后重测。
- eager 链计时会严重高估收益（CPU launch 开销 vs graph 生产路径），测量必须
  用 CUDA graph 捕获重放口径——本提案的 1.38μs/层 已是 graph 口径。
- 收益上限 ~2% 在单机时钟噪声边缘，验收必须多轮配对中位数。
- batch decode（M=2-8）与 prefill 共享此路径，实施须同时处理或显式回退。
