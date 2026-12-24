# Agent Note: gate/up input lane-permutation

Status: implemented

## Problem

[o projection input lane-permutation](./2026-12-24-oproj-input-lane-permutation.md) 已证明
“producer 双写 standard+permuted、consumer small-M GEMV 向量读 input”的跨 kernel
契约能在 RTX 5070 Ti/sm_120 production CUDA Graph wall 中闭合。随后 B=8 归因中
gate/up+SiLU 仍约 536 μs/step，是最大剩余 projection 段之一；其 input `norm_output`
在 batch decode 中由 fused residual add+RMSNorm 唯一生成，随后只被 gate/up projection
消费，边界足够窄。

gate/up 与 down/oproj 有一个重要差别：同一 warp 已经同时读取 gate/up 两条权重流，
input load 的相对占比更低，因此不能从 down/oproj 结果外推。旧 input preload/manual
pipeline 笔记只否决了寄存器预载和手工流水线，没有否决 layout 向量 load；gate/up
dual-write 的 codegen 变化也只是提示，不是因果证据。

## Decision

生产现在只在 paged batch decode 的 fused residual add+RMSNorm → gate/up+SiLU fast
path 使用 `norm_output` 双写 + laneinput GEMV：

1. `add_rmsnorm_inplace` 的 standard `norm_output[row,i]` 语义不变，仍是所有 fallback
   的权威输入。
2. 新 dual-write 入口把同一个已 round 的 normalized half bit 额外写入
   `norm_output_perm[row,pos(i)]`，其中
   `pos(i)=(i&~127)|((i&31)<<2)|((i>>5)&3)`。permuted 写是纯布局副本，不参与
   residual add、sum-of-squares、RMS reduction 或 normalize 算术。入口要求
   hidden_dim%128==0、输入/输出指针齐全且两个输出不 alias。
3. 新 laneinput fused gate/up+SiLU small-M kernel 沿用既有 standard-input kernel 的
   lane-k 子集、j 升序累加、warp 树归约、GEMV half round 与 SiLU-mul epilogue；差异
   仅是 input 已按 lane 布局排列，因此每个 128-k 组用一次 8-byte load 读取 4 个
   activation。kernel 仍可选双写 standard `ffn_gate` 与 lane-permuted `ffn_gate_perm`，
   供已落地的 down laneinput residual 消费。
4. transformer 只在 `forwardPagedBatch`、cc12、M∈{4,8}、hidden_dim%128==0、w1/w3
   group_size 相同且为 128 倍数、原始/转置 weight/scale 指针齐全时请求并消费
   `norm_output_perm`；prefill、scalar decode、M=1/2、非 cc12 与非 conforming shape
   继续 standard input。
5. 不做“独立 pack `norm_output` + laneinput”production fallback：gate/up 的 K 只有
   896，每层新增 pack 节点更可能吃掉净收益；producer 本来就必须写 `norm_output`，
   双写是纯布局副本。任一 fast path 失败都直接回退 standard input。
6. laneinput kernel 是独立 instantiation，既有 standard-input gate/up kernel 不改；
   最终 SASS 对照确认 baseline 既有 gate/up、QKV、down/oproj laneinput kernel 均未变。

实现与测量证据见
[RTX 5070 Ti gate/up input lane-permutation 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-gateup-input-lane-permutation.md)。

后续 producer 优化：[RMSNorm dual-write 合并 permuted store](./2026-12-24-rmsnorm-dualwrite-vector-permuted-store.md)
重映射 output 阶段使 permuted 写变为 `uint2` coalesced store，不改 sum 归约或本
laneinput gate/up 消费契约。

后续 pair-tail input 尝试因 producer 成本与 B=4 退化被否决，见
[gate/up pair-tail rejected](../../rejected/feature/2026-12-24-gateup-pairtail-input.md)。

## Alternatives considered

- **继续优化 gate/up input preload/manual pipeline** — 最强理由是不需要跨 kernel layout；
  但旧冷权重组合链/FFI 证据已否决 preload，手工 pipeline 也接近零收益，且容易把 nvcc
  偶然形态当优化，否决。
- **只写 permuted `norm_output`** — 最强理由是少一份 store；但会破坏 standard fallback、
  prefill/调试语义和未来其他消费者，违反前两次 layout 里程碑确认的保守契约，否决。
- **独立 pack `norm_output` 后调用 laneinput gate/up** — 最强理由是无需改 RMSNorm producer；
  但每层新增 kernel/graph node，而 gate/up input 的 K 只有 896、理论收益小于 down，pack
  成本更可能吃掉净收益。它可作为 prototype 对照，不作为生产 primary。
- **同时改 QKV input** — 最强理由是第一层 RMSNorm 也有类似边界；但 QKV 是三分支 consumer、
  实现与数值/性能风险都独立，本轮不扩散范围。
- **启用 M=1/2** — 最强理由是 producer 双写几乎消除 pack 成本；但 down 的真实模型证据
  已证明小 M laneinput GEMV 本身可能退化，除非重新测量，否则不启用。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch workload：
  B=8 eager CUPTI 中 standard-input gate/up 536.939 μs/step 被 laneinput gate/up
  446.930 μs/step 替换，kernel-only median 约 **1.201×**；dual-write add+RMSNorm
  相比 single-write 只增加约 **2.2 μs/step**；step kernel duration 算术和
  **-2.95%**。B=4 gate/up kernel-only 约 **1.077×**，total **-1.56%**。
- production CUDA Graph paired wall：B=8 六轮全部为负，median **-3.089%**、range
  -4.254%..-1.343%；B=4 四轮全部为负，median **-3.017%**。B=4 wall 幅值大于 eager
  device-time，说明仍受本机噪声/顺序效应影响；本文只声明同向支持，不把 median 当
  精确收益。
- kernel 数保持 **198 → 198/step**：没有新增 pack 节点，只是替换 RMSNorm 与 gate/up
  kernel。收益来自 memory/instruction shape，不能只看 kernel count。
- isolated 24 层冷权重 CUDA Graph prototype 中 laneinput 约 **1.19–1.20×**，与真实模型
  B=8 kernel-only 结果一致；prototype 不含 producer 双写成本，只作为 upper bound。
- standard/laneinput M=8 dual-write gate/up 均为 48 regs；static LDG 形态从 standard 的
  34 个 `LDG.E.U16` input/scale loads 变为 laneinput 的 8 个 `LDG.E.64` input loads，
  但这只是与实测一致的 codegen 上下文，不作为独立因果证明。
- `norm_output_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 约 14 KiB；standard
  `norm_output` 仍是 fallback 权威输入。
- M=1/2 未启用。若未来要重开，必须独立证明对应 laneinput gate/up 在真实模型 eager
  attribution 与 production wall 中不退化；不能因为本次 producer 双写免掉 pack 就
  自动启用。
- QKV input lane-permutation 仍是独立后续线索：第一层 attention RMSNorm producer 与
  三矩阵 fused QKV consumer 都需要新的契约/实现，不能套用本文 FFN input 证据。

验证记录：RMSNorm dual-write standard/permuted bitwise 与拒绝门禁通过；laneinput
gate/up standard/permuted output 与 standard-input projection+SiLU chain bitwise 一致，
非法形状/null/alias/缺失指针拒绝；完整 ctest 309/309 通过（仅可选第二模型 fixture
skip）；targeted FFI/paged/CUDA Graph 10/10 通过；compute-sanitizer memcheck 0 errors、
racecheck 0 hazards；B=4/8 eager 与 wall final checksum 均一致。性能测量 binary 编译于
whitespace formatting 与最后的 host-side exact-start alias validation 前；最终 post-format
build 中新增 laneinput/RMSNorm device SASS 与测量 binary 逐字节一致，因此性能数据
对应最终 GPU 代码。
