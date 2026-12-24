# Agent Note: QKV input lane-permutation

Status: implemented

## Problem

[gate/up input lane-permutation](./2026-12-24-gateup-input-lane-permutation.md) 已证明
“producer 双写 standard+permuted、consumer small-M GEMV 向量读 input”的跨 kernel
契约能在 RTX 5070 Ti/sm_120 production CUDA Graph wall 中闭合。随后同一 workload 的
B=8 eager CUPTI 归因中，QKV projection 仍约 293 μs/step；其输入 `norm_output` 在
`forwardPagedBatch` 第一层 attention RMSNorm 中唯一生成，随后只被 fused Q/K/V
projection 消费，边界足够窄。

QKV 与 gate/up 不完全相同：fused QKV kernel 把 q/k/v 列放入扁平 column space，每个
warp 只计算一个输出列，而不是同一 warp 同时读取两条权重流；因此不能从 gate/up
结果外推。旧 preload/manual-pipeline 笔记否决的是寄存器预载与手工流水，不是改变
input layout 后用向量 load 保持同一 lane-k 子集。

## Decision

生产现在只在 paged batch decode 的 attention RMSNorm → fused QKV fast path 使用
`norm_output` 双写 + laneinput fused GEMV：

1. plain `rmsnorm` 的 standard `norm_output[row,i]` 语义不变，仍是所有 fallback 的
   权威输入。
2. 新 `rmsnorm_dualwrite` 入口把同一个已 round 的 normalized half bit 额外写入
   `norm_output_perm[row,pos(i)]`，其中
   `pos(i)=(i&~127)|((i&31)<<2)|((i>>5)&3)`。permuted 写是纯布局副本，不参与
   sum-of-squares、RMS reduction 或 normalize 算术。入口要求 hidden_dim%128==0、
   输入/输出指针齐全且两个输出不 alias。
3. 新 laneinput fused QKV small-M kernel 沿用既有 standard-input fused kernel 的
   flat_col→operand 映射、lane-k 子集、j 升序累加、warp 树归约与最终 half round；
   差异仅是 input 已按 lane 布局排列，因此每个 128-k 组用一次 8-byte load 读取
   4 个 activation。q/k/v 输出仍保持 standard layout，后续 bias/RoPE/scatter
   epilogue 不变。
4. transformer 只在 `forwardPagedBatch`、cc12、M∈{4,8}、hidden_dim%128==0、wq/wk/wv
   group_size 相同且为 128 倍数、原始/转置 weight/scale 指针齐全时请求并消费
   `norm_output_perm`；prefill、scalar decode、M=1/2、continuous KV、非 cc12 与非
   conforming shape 继续 standard input。
5. 不做“独立 pack `norm_output` + laneinput QKV”production fallback：QKV 的 K 只有
   896，每层新增 pack 节点更可能吃掉净收益；producer 本来就必须写 `norm_output`，
   双写是纯布局副本。任一 fast path 失败都直接回退 standard input。
6. laneinput kernel 是独立 instantiation，既有 standard-input fused QKV kernel 不改；
   最终 normalized SASS 对照确认 baseline 的 M=4/8 standard fused QKV kernel 均未变。

`norm_output_perm` 在 attention RMSNorm→QKV 与后续 FFN add+RMSNorm→gate/up 两个阶段
复用；该复用只依赖同一 CUDA stream 的 kernel 顺序，不表示 scratch 跨阶段持久有效。
未来任何跨 stream/overlap 改动都必须重审这一所有权契约。

实现与测量证据见
[RTX 5070 Ti QKV input lane-permutation 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-qkv-input-lane-permutation.md)。

后续 producer 优化：[RMSNorm dual-write 合并 permuted store](./2026-12-24-rmsnorm-dualwrite-vector-permuted-store.md)
重映射 output 阶段使 permuted 写变为 `uint2` coalesced store，不改 sum 归约或本
laneinput QKV 消费契约。

## Alternatives considered

- **继续优化 QKV input preload/manual pipeline** — 最强理由是不需要跨 kernel layout；
  但旧审计已否决 preload，手工 pipeline 也接近零收益，且容易把 nvcc 偶然形态当优化，
  否决。
- **只写 permuted `norm_output`** — 最强理由是少一份 store；但会破坏 standard fallback、
  prefill/调试语义和其他 RMSNorm 消费者，违反前几次 layout 里程碑确认的保守契约，否决。
- **独立 pack `norm_output` 后调用 laneinput QKV** — 最强理由是无需改 RMSNorm producer；
  但 QKV 的 K 只有 896，每层新增 kernel/graph node 很可能吃掉净收益。它可作为 prototype
  对照，不作为生产 primary。
- **在现有 fused QKV kernel 上加 runtime/template 分支** — 最强理由是减少源码重复；但前几个
  里程碑已反复证明 nvcc 13.3/sm_120 codegen 对上下文敏感，生产采用独立 laneinput
  instantiation，并用 SASS 对照确认 standard kernel 不变。
- **同时覆盖 scalar decode/continuous KV/M=1/2** — 最强理由是复用同一 kernel 可扩大收益；
  但 down/oproj/gate-up 的真实模型证据都说明小 M 不能外推，且这些路径有独立 epilogue/数据流，
  本轮不扩散范围。
- **优先转攻 LM head 或 down main loop** — 最强理由是二者绝对耗时更大；但 LM head 已有
  FP16 small-M 优化且更可能接近权重流带宽下限，down 的每 warp 多列方向已有 sm_120 负证据。
  QKV 是当时已明确留下且契约可闭合的小切片；它不排除后续独立评估二者。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch workload：
  B=8 eager CUPTI 中 standard fused QKV 292.491 μs/step 被 laneinput fused QKV
  132.971 μs/step 替换，kernel-only median 约 **2.200×**；plain attention RMSNorm
  dual-write 只增加约 **1.584 μs/step**；step kernel duration 算术和 **-5.80%**。
  B=4 QKV kernel-only 约 **1.151×**，total **-0.80%**。
- production CUDA Graph paired wall：B=8 6/6 轮为负，median **-5.675%**、range
  -6.402%..-3.764%，final checksum 全部一致。B=4 两组共 8 轮 median **-0.834%**、
  mean -0.723%，但 2/8 轮为正；因此 B=4 只作为弱同向证据，不声明稳定收益。
- kernel 数保持 **198 → 198/step**：24 个 standard fused QKV kernel 被 24 个 laneinput
  kernel 替换，24 个 plain RMSNorm kernel 被 24 个 dual-write RMSNorm kernel 替换，没有
  新增 pack 节点。收益来自 memory/instruction shape，不能只看 kernel count。
- isolated 24 层冷权重 CUDA Graph prototype 中 M=8 laneinput 约 **2.50×**、M=4 约
  **1.25×**；prototype 不含 producer 双写成本，只作为 upper bound。真实模型 B=8/B=4
  kernel-only 结果方向一致但幅值更小。
- 静态 SASS 形态从 M=8 standard 的 66 个 `LDG.E.U16` 变为 laneinput 的 16 个
  `LDG.E.64` + 2 个 `LDG.E.U16`；M=8 register count 46→56。该变化与实测方向一致，
  但只作为 codegen 上下文，不作为独立因果证明。baseline standard fused QKV M=4/8
  normalized SASS 与当前 build 完全一致。
- `norm_output_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 约 14 KiB；standard
  `norm_output` 仍是 fallback 权威输入。
- M=1/2 未启用。若未来要重开，必须独立测量 laneinput QKV、producer 成本和 production
  wall；QKV fused kernel 的 N 更大，不能沿用 down/oproj 的小 M 负证据直接否决，也不能
  用本次 M=4/8 正证据自动启用。
- 后续更大候选仍是 LM head、down main loop 或 attention；本文收益不表示这些段有相同
  input-layout headroom。

验证记录：plain RMSNorm dual-write standard/permuted bitwise 与拒绝门禁通过；laneinput
fused QKV 在 M=4/8、Qwen 生产形状及附加 conforming 形状上与 standard-input fused QKV
bitwise 一致，非法形状/null/alias/缺失指针拒绝；真实 Qwen fixture 下完整 ctest
0 failed out of 309（仅可选第二模型 fixture skip）；targeted FFI/paged/CUDA Graph
门禁通过；compute-sanitizer memcheck 0 errors、racecheck 0 hazards；B=4/8 eager 与
wall final checksum 均一致。
