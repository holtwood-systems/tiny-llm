# Agent Note: QKV epilogue 融合（bias+rope+scatter 三合一 kernel）

Status: implemented

## Problem

Qwen2 paged decode 每层在 qkv 投影与 attention 之间串行三个小 kernel：
`add_bias_qkv_inplace`、`apply_rope_inplace`、`paged_scatter_blocks_kv`。GEMV 地板实验
（`docs/performance/results/2026-12-23-rtx5070ti-post-fusion-attribution-and-gemv-floor.md`）
证明这些小 kernel 的耗时主要来自启动/排空与依赖延迟，CUDA Graph 仍要执行每个节点；
结构性杠杆是减少 kernel 边界。24 层重复后，该段在 RTX 5070 Ti 上是可测量的 decode
成本，但收益幅度接近单机时钟噪声，不能用孤立的 eager launch 计时代替生产证据。

## Decision

`kernels/qkv_epilogue.cu` 提供 `qkv_bias_rope_scatter` 与
`qkv_bias_rope_scatter_batch` 两个入口，把 Q/K/V bias、Q/K RoPE 与 K/V paged scatter
合并为一个 kernel。线程空间为 `[q pair][k pair][v element]`；每个 q/k 线程完整拥有
`(d, d+half_d)` 对角对，bias 加法先显式 round-trip 到 half，再按 RoPE 旋转；q 写回
`q_buf`，K/V 终值由同一线程直接写入分页 pool，不写回连续 scratch 的最终结果。非法
block id 跳过 K/V 写入，语义与既有 scatter 一致。

RoPE contraction 是显式数值契约：`kernels/rope.cuh` 的
`detail::rope_rotate_first/second` 固定为 `fma(x1,cos,-(x2*sin))` 与
`fma(x1,sin,x2*cos)`，独立 RoPE kernel 与 epilogue kernel 共用该 helper。调用方不得
把这两条改回普通乘加表达式，否则 fused-vs-chain 的 bitwise 门禁会重新依赖编译器
上下文。

生产路径只在语义可逐位保持时启用：scalar 要求三组 attention bias、device RoPE/scatter
位置、decode 单 token 与偶数 `head_dim`；batch 要求三组 bias、连续 block table 与偶数
`head_dim`。prefill、缺 bias 模型、host 位置路径和非连续 block table 保留原串行链。
FFI paged dispatch 合成 fixture 带 Qwen2 attention bias，防止集成测试只覆盖回退链。

## Evidence

证据报告：`docs/performance/results/2026-12-23-rtx5070ti-qkv-epilogue-fusion.md`。
RTX 5070 Ti、Qwen2.5-0.5B Q4_K_M 上：scalar/batch fused-vs-chain 单测的 q、pool_k、
pool_v 全量逐位一致；完整 `ctest` 289/289；`compute-sanitizer` 0 errors；真实模型
FFI paged-vs-contiguous 逐 token 一致，带 bias 的 paged synthetic graph-vs-eager
跨块增长用例逐 token/logprob 一致。24 层 CUDA graph epilogue 段
0.05960→0.02694 ms（2.212×，节省 32.66 μs/step）。真实模型 FFI decode 每 step kernel
数 317→269；4 轮、每进程 50-step median 的 wall 改善为 2.857%–4.263%，round delta
median 3.303%；逐 step checksum 与 50-step final checksum 均逐位一致。
`tiny_llm_bench` 走连续 `KVCacheManager` 路径，不执行本 kernel，不能用作本改动的
端到端对照。连续路径后续由 [2026-12-23-contiguous-kv-epilogue-fusion](2026-12-23-contiguous-kv-epilogue-fusion.md)
单独覆盖；两者入口与证据边界不同，不能互相替代。

## Alternatives considered

- **只融合 bias+RoPE，保留独立 scatter** — 改动面更小，也不必在 epilogue 中理解块表；
  但 scatter 直写 pool 才能省掉 K/V 最终结果的 scratch 往返，且三个 kernel 同属一条
  无跨线程依赖的 epilogue 链，拆开后仍保留一个可消除边界，否决。
- **与跨层 add+RMSNorm 融合打包实施** — 合计 kernel 边界收益更大，且两者都已被
  小 kernel 地板实验支持；但跨层融合需要重排 layer loop 或改变 layer API，风险与审查
  单元完全不同。epilogue 在层内闭合、能独立证明 bitwise，先落地可避免两个数值契约
  互相污染。
- **维持三 kernel 链** — 实现与回退路径最少；但每层固定多两个 CUDA Graph 节点，
  在小 kernel 地板已被实证的情况下没有机制性收益，否决。

## Consequences

收益：满足门控的 paged decode 每层少两个 kernel 节点，K/V epilogue 终值不再经过
连续 scratch 写回；数值输出与原链逐位一致。代价：新增一个索引较复杂的 QKV 专用
kernel 和 scalar/batch 两个入口，回退链仍须长期保留；没有运行时开关，回归时回滚粒度
是整批改动。sm120 上显式 RoPE helper 与旧编译输出逐位一致；若其他架构的旧编译器
选择了另一种 FFMA contraction，独立 RoPE kernel 相对旧二进制可能出现 1-ULP 差异；
该风险是换取跨 kernel、跨编译上下文单一舍入顺序的明确代价。batch 入口把 RoPE 位置与
scatter 位置绑定为同一个 `positions[row]`，未来若需要二者分离，必须扩展 kernel 参数
而不是复用现有入口。

重访触发：prefill 也要消除该链、block table 变为非连续布局、模型缺少 Qwen2 attention
bias 但仍需收益、或出现跨层 epilogue 融合方案。与
[2026-11-29-fused-qkv-bias](2026-11-29-fused-qkv-bias.md)、
[2026-11-29-fused-paged-scatter-kv](2026-11-29-fused-paged-scatter-kv.md)
互链：本篇吸收那两个局部融合在 decode epilogue 中的收益，但不删除它们的独立 API；
与 [2026-12-22-m1-fused-projections-arch-gated](2026-12-22-m1-fused-projections-arch-gated.md)
同属“kernel 数是唯一结构性杠杆”的 decode 融合路线。

后续 continuous M=1 路径已将 QKV projection 与 RoPE/append epilogue 融合为单 kernel，见
[continuous M=1 fused QKV+RoPE append](./2026-12-24-continuous-m1-fused-qkv-rope-append.md)。
