# Agent Note: o projection input lane-permutation

Status: implemented

## Problem

down projection 的 lane-permuted input 已经在 RTX 5070 Ti/sm_120 上闭合，随后
[gate/up+SiLU 双写](./2026-12-24-gateup-dualwrite-lane-layout.md) 又消除了独立 pack
节点。同批 prototype 还显示 o projection M=8 有独立上限（现行 small-M GEMV 约
6.487 μs、input-permuted 约 3.710 μs），但当时没有等价 producer→consumer layout
契约，未接入生产。B=8 真实模型归因中 o projection 仍约 230 μs/step。

与 down 不同，o projection 的 input `attn_buf` 在 fast batch decode 中由 batch fused
split-KV attention 的 combine epilogue 唯一生成，随后只被 o projection 消费；这给
producer 双写 standard+permuted 布局一个窄边界。o projection 的收益规模小于 down，
但真实测量显示仍足以贡献数个百分点 step wall。

## Decision

生产现在只在 paged batch decode 的 batch fused split-KV attention → o projection fast
path 使用 attention output 双写 + non-residual laneinput GEMV：

1. attention combine 仍写 standard `attn_buf[row,qhead*head_dim+d]`；该 buffer 是所有
   fallback 的权威输入。
2. 新增 dual-write batch fused split-KV 入口把同一个 half bit 额外写入
   `attn_buf_perm[row,pos(e)]`，其中
   `pos(e)=(e&~127)|((e&31)<<2)|((e>>5)&3)`。permuted 写是纯布局副本，不参与
   combine 算术。入口防御性要求 q_dim%128==0、第二输出非空且不与 standard output 相同。
3. `w8a16_matmul_laneinput_permuted` 是不带 residual 的 small-M GEMV：沿用
   [down input lane-permutation](./2026-12-24-down-input-permuted-layout.md) 已验证的
   lane-k 子集、j 升序累加、warp 树归约和最终 half round，只用一次 8-byte input load
   取得 128-k 组内 4 个 activation；epilogue 写独立 projection output。
4. transformer 只在 `use_batch_attention` 实际成立且 cc12、M∈{4,8}、q_dim%128==0、
   group_size%128==0、weight/scale 转置指针齐全时消费 `attn_buf_perm`；否则回退
   standard `w8a16_matmul_permuted`。M=1/2、逐行 fallback、prefill、continuous KV 与
   two-phase combine 均不使用该布局。
5. 不做“独立 pack + laneinput”production fallback：o projection K 只有 896，新增 pack
   节点更可能吃掉净收益；batch fused attention 本身就是 fast path 的唯一 producer。
6. 不把 o projection 做成 residual epilogue：attention sublayer 的
   `add_rmsnorm_inplace` 仍读取独立 projection output、更新 hidden 并生成 FFN RMSNorm
   输入。

实现与测量证据见
[RTX 5070 Ti o projection input lane-permutation 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-oproj-input-lane-permutation.md)。

后续几何变更：[small-M split-M2 warp occupancy](./2026-12-24-smallm-splitm-occupancy.md)
在 M=8 且 `N<=1024` 把 oproj laneinput 改为一列两 warp、每 warp 算 4 行；M=4 与
`N>1024` 保留本笔记原 kernel，逐行数值契约不变。

## Alternatives considered

- **独立 pack `attn_buf` 后调用 laneinput GEMV** — 最强理由是实现最小、完全复用 down
  的 pack/API；prototype 计入 pack 仍有上限。o projection 的 K 只有 896、收益规模比
  down 小，每层新增 kernel/graph node 更可能吃掉净收益；batch fused attention combine
  本来就逐元素写 `attn_buf`，双写成本很低，因此生产采用 producer 双写。
- **复用 down 的 residual laneinput kernel** — 最强理由是无需新增 non-residual API；
  但 attention 的 residual update 与 RMSNorm 已融合在 `add_rmsnorm_inplace`，它必须
  读取 projection output 并写 `norm_output`。直接更新 hidden 会丢失该数值/数据流契约，
  否决。
- **改 attention output 布局为只写 permuted** — 最强理由是少一份 store；但这会让所有
  fallback、调试路径和非 conforming shape 失去 standard `attn_buf`，违反 down 里程碑
  已确认的保守布局契约，否决。
- **重新启用 M=1/2** — 最强理由是 isolated oproj prototype 在小 M 也有正结果；但 down
  的真实模型测量已证明小 M 不能外推，且本次生产证据只闭合 B=4/8，否决。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch workload：
  B=8 eager CUPTI 中 standard oproj 230.522 μs/step 被 laneinput oproj
  139.581 μs/step 替换，kernel-only median 约 **1.652×**；step kernel duration
  算术和 **-3.61%**。B=4 为 **-2.36%**。
- production CUDA Graph paired wall：B=8 八轮全部为负，median **-3.531%**；B=4 四轮
  全部为负，median **-3.890%**。B=8 delta 范围 -5.932%..-0.790%，说明仍有明显机器
  噪声；结论只声明方向稳定，不把 mean 当精确收益。
- kernel 数保持 **198 → 198/step**：没有新增 pack 节点，只是替换 oproj kernel。
- attention dual-write instantiation 在 sm_120 上为 64 regs，而旧单写与新
  `<true,false>` 单写为 66 regs；这只作为 codegen 上下文，不作为 attention 变快的因果
  证明。
- `attn_buf_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 约 14 KiB；standard
  `attn_buf` 仍是 fallback 权威输入。
- M=1/2 未启用。若未来要重开，必须独立证明对应 laneinput GEMV 在真实模型 eager
  attribution 与 production wall 中不退化；不能因为本次 producer 双写免掉 pack 就
  自动启用。
- gate/up input lane-permutation 已由
  [后续笔记](./2026-12-24-gateup-input-lane-permutation.md) 独立闭合；QKV input load
  仍是未来候选，必须先为第一层 attention RMSNorm producer 与三矩阵 consumer 建立
  独立的 standard+permuted 双写契约，不能套用 `attn_buf` 或 FFN input 的结论。

验证记录：non-residual laneinput bitwise 与拒绝门禁通过；batch fused attention
dual-write standard/permuted bitwise 通过且测试覆盖两个 128 lane-permutation 组；完整
ctest 305/305 通过（仅可选第二模型 fixture skip）；targeted FFI/paged/CUDA Graph 9/9
通过；compute-sanitizer memcheck 0 errors、racecheck 0 hazards；B=4/8 eager 与 wall
final checksum 均一致。测量 harness 的最终 host binary 多了 defensive alias validation，
但提取的 device cubins 与测量 binary 全部 byte-identical，因此性能数据对应最终 GPU
代码。
