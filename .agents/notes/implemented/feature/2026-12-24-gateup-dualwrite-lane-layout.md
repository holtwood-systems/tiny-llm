# Agent Note: gate/up+SiLU 双写 lane-permuted down input

Status: implemented

## Problem

[down projection 输入列内置换布局](./2026-12-24-down-input-permuted-layout.md)
已经把 RTX 5070 Ti/sm_120 上 M=4/8 的 down input GEMV 改为 lane-permuted 向量读取，
B=8 production CUDA Graph wall median 下降 14.57%。但首次落地采用保守的独立
`w8a16_pack_input_lane_permuted` kernel：每层先从 standard `ffn_gate` 复制一份到
`ffn_gate_perm`，再执行 laneinput residual。B=8 eager CUPTI 中 pack 合计约
37.5 μs/step，并增加 24 个 kernel/graph 节点；B=4 约 32.6 μs/step。它不是主要瓶颈，
但已经是该布局决策内最明确的剩余成本。

首次落地没有让 gate/up+SiLU epilogue 直接写 permuted layout，原因是如果只写
permuted、`ffn_gate` 的标准布局语义就会依赖下游 down fast path 是否成功，fallback
不再无损。这个反对理由针对的是“用 permuted 替代 standard”，并不排除更保守的
**双写**：epilogue 同时写 standard `ffn_gate` 与 lane-permuted `ffn_gate_perm`。

## Decision

生产现在采用“gate/up+SiLU producer 双写为 primary、独立 pack 为 fallback”的契约：

1. `w8a16_matmul2_silu_mul_same_input_permuted_dualwrite` 仍把最终 activated half
   写入 standard `output[m*N+col]`；当第二输出非空时，把**同一个 half bit** 写到
   `output_lane_permuted[m*N+pos(col)]`，其中
   `pos(r)=(r&~127)|((r&31)<<2)|((r>>5)&3)`。第二输出只是纯布局副本，不参与算术；
   standard output 仍是所有 fallback 的权威输入。
2. 双写 API 要求第二输出非空、不与 standard output 相同、N%128==0，并继承原
   cc12、small-M、K%128==0、group_size%128==0 门控。原单写 API 通过共同 helper
   传 nullptr，行为不变。
3. 双写路径不让 lane0 串行发射 `2*M` 条 half store。lane0 仍唯一计算每行 epilogue，
   然后把 half bit 广播到对应 lane：lanes `0..M-1` 写 standard 的 M 行，lanes
   `M..2M-1` 写 permuted 的 M 行，一次 predicated store 写两类布局。bit 仍来自
   lane0 的同一次计算，因此 bitwise 契约不变。
4. kernel 使用编译期 `DUALWRITE` specialization 保护非双写调用：`DUALWRITE=false`
   的单写 kernel 在 sm_120 上的 normalized SASS instruction stream 与 baseline 完全一致，
   M=1/2 及 fallback 不承担 dual-write 分支成本。`DUALWRITE=true` 仍保留运行时
   null fallback 分支；生产不会走该分支，但 nvcc 13.3/sm_120 实测若用
   `if constexpr` 把它彻底删除，B=8 gate/up 段会从约 540 μs/step 退到约 604 μs/step。
   这是绑定当前编译器/GPU 的 codegen 事实，不是额外数学语义。
5. transformer 只在 down laneinput candidate（cc12、M=4/8、intermediate_dim%128、
   w2 group_size%128、指针齐全）成立时传入 `ffn_gate_perm`。`feedForwardPreDown`
   的返回值只表示“本步已生成可消费的 permuted scratch”，不是 FFN 成功标志；
   producer 回退时 `feedForwardResidual` 仍可用独立 pack，再失败则 standard-input
   permuted residual，最后 matmul+add。独立 pack kernel/API 保留。
6. 非 residual `feedForward` 显式不请求第二布局，避免为无人消费的 scratch 付双写成本。
7. M=1/2 的生产排除不变：low-level 模板有 bitwise 覆盖，但 transformer 不因此重开
   上一里程碑已证伪的小 M laneinput 路径。

## Alternatives considered

- **保持独立 pack 为唯一 producer** — 最强理由是契约简单、刚刚完成完整验证，producer/consumer
  解耦；但它每层多读+多写一遍 activation，并增加 24 个 graph 节点。B=8 双写证据显示
  这部分成本可以安全消除，故不再作为 fast path。
- **gate/up epilogue 只写 permuted，不再写 standard** — 最强理由是少一份 output store；
  但这正是首次落地否决的 fallback/debug 耦合问题。除非重新定义整个 `ffn_gate` 契约，
  否则不接受。
- **lane0 串行双写 standard/permuted** — 最强理由是实现最直接、无需 shuffle/store
  重排；但每个 warp 要串行发射 `2*M` 条半字 store，额外 store 压力会吞掉 pack 消除
  收益。最终采用 lane-parallel store。
- **两行 half bit 打包进一个 32-bit shuffle** — 最强理由是广播指令减半；prototype
  bitwise 通过，但 B=4/8 eager median 与逐行广播差异只有约 1 μs 且方向不稳定，
  复杂度不值得，未保留。
- **用 `if constexpr` 从 dual-write instantiation 中彻底删除 null fallback** — 最强理由是
  host 永远不会走该分支，源码更“干净”；但 nvcc 13.3/sm_120 交替实测 B=8 gate/up
  段从约 536–540 μs/step 退到约 603–605 μs/step。最终保留 unified codegen，并用
  `DUALWRITE=false` specialization 保护单写 fallback。
- **继续优化独立 pack kernel** — 最强理由是不碰 producer hot kernel；然而 pack 已经
  是纯布局复制，提升空间有限，而且即使更快仍保留 24 个节点和重复读写。
- **直接重开 M=1/2** — 最强理由是 pack 成本下降后小 M 可能反转；但 B=2 证据显示
  laneinput GEMV 本身已慢于 standard-input residual，不只是 pack 问题，因此不能自动
  重开，只能作为独立重测项。

## Consequences

收益（均绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定合成 prompt448 paged batch
workload、cc12 门控，不外推）：

- B=8 eager CUPTI：gate/up+SiLU 583.184→534.395 μs/step，pack 37.493→0，down
  laneinput residual 基本不变；step kernel duration 算术和 2856.913→2752.756 μs
  （**-3.65%**）。kernel 数 222→198/step，pack count 24→0，laneinput count 24→24。
- B=8 production CUDA Graph wall：4 轮交替 paired delta -2.408%/-2.815%/-2.324%/-3.087%，
  median **-2.611%**，final checksum 完全一致。
- B=4 eager CUPTI：gate/up+SiLU 361.692→366.160 μs/step，pack 32.590→0，total
  1819.512→1785.976 μs（**-1.84%**）。
- B=4 production wall 8 轮 median **-2.060%**、mean -0.885%，6/8 轮为负；两轮正向
  离群且噪声接近收益幅值，只能作为与 eager 同向的弱证据。

代价与边界：producer 多一份 permuted half store，B=4 中该成本几乎抵消 pack 消除的
device-time 收益；双写还增加 producer/consumer scratch 新鲜度契约。`ffn_gate_perm`
仍只在共享 `LayerWorkspace` 中按 small-M 上限 8 行分配一份，不按层复制。B=8 是主要
收益证据，不能把结果外推到其他 batch、模型、GPU 或自然 serving 负载。

重访触发：若能安全重新定义 `ffn_gate` 布局契约，可评估只写 permuted；若能按 block
聚合 permuted 输出并改善写局部性，B=4 可能更稳定；若要启用 M=1/2，必须重新证明
laneinput GEMV 本身在小 M 下不退化。dualwrite instantiation 的静态 LDG 形态差异曾提示
gate/up main loop 可能存在 input-load reuse/codegen 空间；该线索后来由
[gate/up input lane-permutation](./2026-12-24-gateup-input-lane-permutation.md) 独立验证，
但不能反过来当作本文已证明的因果结论。

## Verification

- `GateUpSiluEpilogueDualWriteMatchesStandardAndPermutedBitwise`：M=1/2/4/8
  生产形状及附加形状；standard 输出与原 fused-vs-chain 参考 bitwise，permuted 输出
  与 host 置换 bitwise。
- `GateUpSiluEpilogueRejectsNonConforming`：空指针、非 conforming N/M、输出 alias
  拒绝；原单写 API bitwise 测试与既有 laneinput residual 测试保持通过。
- 真实模型 B=4/8 eager CUPTI final checksum base/fused 完全一致；production wall
  final checksum 完全一致；kernel 数 222→198/step 且 pack count 24→0。
- 完整 ctest、targeted FFI/paged/CUDA Graph、memcheck/racecheck 的最终结果记录在
  [证据报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-gateup-dualwrite-lane-layout.md)。
- 原始数据、harness、配对 runner 与分析脚本归档在
  [数据目录](../../../../docs/performance/results/data/2026-12-24-gateup-dualwrite-lane-layout/)。
