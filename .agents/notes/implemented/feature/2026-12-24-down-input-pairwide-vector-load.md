# Agent Note: down input 256-k pair-wide vector load

Status: implemented

## Problem

`f668a5f`（QKV input lane-permutation）之后重新分解 RTX 5070 Ti/sm_120 B=8 paged
batch decode：down projection laneinput residual 仍约 593 μs/step，是最大单段；
其后依次是 LM head、gate/up laneinput epilogue 与 attention batch splitkv。现有
small-M GEMV input lane-permutation 已把 activation 从 4 次 stride-32 标量读合成
每个 128-k group 一次 8-byte load，但跨两个相邻 128-k group 的 pair 仍然发射两次
input load；down 每 lane 覆盖 K/32=152 个 k，即 38 个 256-k pair。若把相邻两个
128-k group 的 activation packet 连续排列，输入读取还能再减半。

旧笔记否决的是 QKV/gate-up input preload/manual pipelining 与 batch small-M 每 warp
多列复用 input；它们没有否决“只改变 activation layout、严格保持 lane-k 子集与
j 升序累加”的 wider vector load。同时，gate/up dual-write lane layout 已证明
producer→consumer 双写契约可闭合。down 是这个契约最干净的下一步：standard
`ffn_gate` 的唯一 fast-path consumer 是同层 down residual GEMV，而 hidden/attention
的 dual-write 成本已在 production 中很小。

## Decision

生产现在只在 down projection 满足整 256-k pair 的 paged batch decode fast path 使用
pair-wide input layout：

1. standard `ffn_gate[row,i]` 语义不变，仍是 prefill、标准 residual、独立
   matmul+add fallback 与诊断路径的权威输入。
2. 当 down projection 满足 pair fast path 时，gate/up+SiLU epilogue 把同一个已
   round、已完成 SiLU-mul 的 half bit 额外写入 pair-wide `ffn_gate_perm`。
   对行内逻辑位置 `r`：
   `pos(r)=(r&~255)|((r&31)<<3)|(((r>>7)&1)<<2)|((r>>5)&3)`。
   低位为 `lane*8 + group_parity*4 + j`；同一 lane 在第一个 group 的 j=0..3
   与第二个 group 的 j=0..3 连续排列。该写是纯布局副本，不参与 GEMV、SiLU
   或任何算术。
3. 新 `w8a16_matmul_smallm_pairinput_permuted_residual_kernel` 仍读取现行
   `transpose_int8_permuted` 128-group 权重布局；每个 256-k pair 读取两个相邻
   group 的 weight word 和 scale。每个 lane 先按原顺序累加第一个 group 的
   j=0..3，再按原顺序累加第二个 group 的 j=0..3；lane-k 子集、scale 选择、
   warp 树归约、GEMV half round、residual fp32 add+round 全部不变。差异只是
   每行每 pair 用一次 `uint4` 16-byte load 取得这 8 个 activation。
4. transformer 把 producer 布局选择与 consumer 选择绑定在同一个
   `isPairInputDownCandidate`：cc12、M∈{4,8}、intermediate_dim%256==0、
   w2.group_size%128==0 且原始/转置 weight/scale 指针齐全。K%128==0 但
   K%256!=0 的 shape 不读 pair scratch，仍走既有 128-group laneinput fallback；
   M=1/2、非 cc12、prefill、continuous/scalar decode 与非 conforming shape 继续
   standard input/residual fallback。
5. 独立 `w8a16_pack_input_pairwide` 只在 producer 未走双写 fast path 时作为
   fallback；生产 primary 不新增 pack kernel，kernel 数不变。
6. 本方案不改变 loader、不替换权重布局、不增加权重副本。qkv/gate/up/oproj 的
   reduction K=896 不满足整 256-k pair，不纳入本次范围。

实现与测量证据见
[RTX 5070 Ti down input pair-wide 向量读取报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-down-input-pairwide-vector-load.md)。

后续几何变更：[small-M split-M2 warp occupancy](./2026-12-24-smallm-splitm-occupancy.md)
在 `N<=1024` 把 M=4/8 down pairinput residual 改为一列两 warp、每 warp 算一半行，
逐行 lane-k/累加/归约/residual 契约不变；`N>1024` 保留本笔记原 kernel。

## Alternatives considered

- **每 warp 处理多个 output 列以复用 input** — 最强理由是能同时减少 input load
  次数并摊薄权重组遍历；但 `batch-smallm-column-reuse-sm120` 已在真实模型上给出
  负证据，M=8/B=8 wall median +3.91%，说明当前设计不能靠简单列复用获利，否决。
- **把权重也改成跨两个 128-k group 的宽向量布局** — 最强理由是可能同时减少
  weight load 指令；但这会改变 `transpose_int8_permuted` contract，增加完整权重
  副本并影响所有 fallback/其他 consumer。当前 input 侧已有无权重副本路径，权重侧
  应作为独立 prototype 后评估，不混入本轮。
- **继续手工 pipeline/preload input** — 最强理由是无需跨 kernel layout；但旧审计已
  证明 preload/manual pipeline 接近零收益且 codegen 脆弱，否决。
- **128-group lane input 使用 `uint2` 后停止** — 最强理由是不再增加 producer 写
  复杂度，回退成本低；但 isolated down prototype 显示 M=8 pairinput 约 1.498×、
  M=4 约 1.159×，真实模型 B=8 kernel-only 也有约 1.475×，放弃会留下明确收益。
- **覆盖 K%128==0 但 K%256!=0 的 tail** — 最强理由是扩大适用范围；但 tail 需要
  混合 16/8-byte 读取和额外 mask，复杂度上升，而生产 Qwen K=4864=19×256 已经
  整 pair。非整 pair 形状保留原 laneinput 更符合 KISS。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch workload：
  B=8 eager CUPTI 中 down laneinput residual 593.481 μs/step 被 pairinput residual
  402.344 μs/step 替换，kernel-only median 约 **1.475×**；step kernel duration
  算术和 **-7.35%**。B=4 down kernel-only 约 **1.155×**，total **-2.81%**。
- production CUDA Graph paired wall：B=8 6/6 轮为负，median **-6.867%**、range
  -11.342%..-4.433%，final checksum 全部一致。B=4 8 轮 median **-2.679%**、
  mean -2.378%，但 2/8 轮为正；因此 B=4 只作为弱同向证据，不声明稳定收益。
- kernel 数保持 **198 → 198/step**：24 个 laneinput residual 被 24 个 pairinput
  residual 替换，24 个 gate/up laneinput dual-write kernel 改为 pair-write
  instantiation，没有新增 pack 节点。
- isolated 24 层冷权重 CUDA Graph prototype 中 M=8 pairinput 约 **1.498×**、M=4 约
  **1.159×**；prototype 不含 producer pair-write 成本，只作为 upper bound。真实
  模型 kernel-only 结果与 prototype 幅值高度接近。
- pairinput M=8 register count 40→54，M=4 保持 40；input load 宽度从
  `LDG.E.64` 变为 `LDG.E.128`，无 local memory。该变化只作为 codegen 上下文，
  不作为独立因果证明。既有 pair=false gate/up、standard/lane down residual、lane
  non-residual kernel 的 normalized SASS 均与 baseline 完全一致。
- `ffn_gate_perm` 仍按 small-M 上限 8 行分配，Qwen2.5-0.5B 为 8×4864 half=76 KiB；
  pair layout 与 lane layout 占用相同，不增加额外 scratch。
- qkv/gate/up/oproj 的 K=896 不能整 256-k pair，本轮未改变这些输入。若未来要支持
  非整 pair 尾部，需要独立 tail bitwise、拒绝路径与性能证据。
- 后续更大候选是跨 128-group 权重宽向量/layout 或新的 down block/warp 结构；
  不能再用 input 侧同一方向重复优化，也不能把本次结果外推到 LM head 或 attention。

验证记录：pairinput residual 在 M=4/8、Qwen 生产 down 形状及附加 conforming 形状上
与 standard matmul+add chain bitwise 一致，pack 与 host permutation bitwise 一致；
M=1/2/3、非 conforming group/K、null、alias 拒绝。standard-input 与 laneinput
gate/up pair-write 的 standard/permuted 输出均 bitwise 正确，null/alias/N%256 拒绝。
真实 Qwen fixture 下完整 ctest 0 failed out of 312（仅可选第二模型 fixture skip）；
targeted FFI/paged/CUDA Graph 9/9；compute-sanitizer memcheck 0 errors、racecheck
0 hazards；B=4/8 eager 与 wall final checksum 均一致。
