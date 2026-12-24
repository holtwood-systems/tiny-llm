# Agent Note: FP16 small-M LM head lane-input permutation

Status: implemented

## Problem

`59a7bfa` 后，RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch B=8
decode 的 FP16 small-M LM head 约 **461 μs/step**。同一权重
`151936×896 half = 272.269MB` 在本机纯读约 838GB/s 口径下理论下限约
**325 μs**；当前 small-M kernel 约为该下限的 **1.42×**。旧结论不能直接覆盖该场景：

- [RTX 4090 small-M LM head 笔记](2026-11-29-fp16-smallm-lmhead.md)与
  [W8A16 permuted vec4 rollup](2026-11-30-w8a16-permuted-vec4-rollup.md)绑定
  RTX 4090 与当时测量；
- [RTX 5070 Ti post-fusion/GEMV floor 报告](../../../../docs/performance/results/2026-12-23-rtx5070ti-post-fusion-attribution-and-gemv-floor.md)
  的 lmhead-like 约 325 μs 是 M=1/纯流式对照；
- 当前问题是 RTX 5070 Ti **B=8 small-M**：权重字节已被 8 行摊薄，但每个 weight
  load 伴随 8 次标量 input load，input load 压力使 kernel 只到约 590GB/s。

K=896=7×128，正好满足本仓既有 128-k lane permutation 分组。若只把 final hidden
input 按该 layout 重排，每个 lane 可用一次 8-byte load 取得原 lane-k 序列中连续
4 次迭代的 4 个 half；只要仍按 j=0..3 顺序累加，lane-k 子集、逐行累加顺序、warp
tree reduction 与最终 half round 全部不变，具备 bitwise 闭合可能。

## Decision

生产只对 M=8 batch postprocess 的 FP16 LM head 使用 lane-permuted input；**不改变
`lm_head_fp16_t` 权重布局，不增加第二份 272MB 权重副本**：

1. 新 `fp16_matmul_smallm_laneinput_transposed_kernel<8>` 仍是一 warp 一输出列、
   寄存器持有 8 行累加器；每个 128-k group 对每行用一次 `uint2` 8-byte load 读取
   该 lane 的 j=0..3 四个 half，weight 仍按原 logical k scalar/coalesced 读取。
   lane-k 子集、每行 k 升序累加、warp tree reduction 与最终 half round 不变。
2. input permutation 复用既有
   `pos(r)=(r&~127)|((r&31)<<2)|((r>>5)&3)`；既有
   `w8a16_pack_input_lane_permuted` 每 step 只做一次 half bit 布局复制，不参与算术。
3. `finalNormAndComputeLogitsBatch` 继续就地写 standard final RMSNorm 结果，然后在
   caller 提供独立 scratch 时 pack 出 lane-permuted 副本。standard hidden 仍是所有
   fallback 的权威输入。
4. fast path 仅在 cc12、M=8、`hidden_dim%128==0`、FP16 `lm_head_fp16` 与
   `lm_head_fp16_t` 均存在、scratch 非空且不与 hidden alias 时尝试；pack 或
   `fp16_matmul_laneinput_transposed` 任一失败即无损回退现行 `fp16_matmul`。
5. FFI 仅 normal greedy batch postprocess 拥有并传入持久
   `d_batch_hidden_perm` scratch；logprobs 路径、scalar decode、InferenceEngine、
   prefill 内部投影与其他 helper 调用保持原路径。M=1/2/4 不启用 laneinput；M=4
   prototype 已贴近纯读地板，没有 kernel 收益，pack 只会造成净损失。

实现与测量证据见
[RTX 5070 Ti LM head input lane permutation 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-lmhead-input-lane-permutation.md)。

## Alternatives considered

- **沿用旧“LM head 已贴带宽地板”结论直接关闭** — 最强理由是旧测量覆盖过 LM head；
  但那些结论绑定 RTX 4090 small-M 或 RTX 5070 Ti M=1，不覆盖当前 B=8 的约
  461μs/step。直接关闭会漏掉约 130μs/step 的结构差距，否决。
- **只做手工 preload/unroll，不改 layout** — 最强理由是 loader/weight contract
  不变；但 [GEMV manual load pipelining 否决笔记](../../rejected/feature/2026-12-23-gemv-manual-load-pipelining.md)
  已证明 compiler 对同类 GEMV 已批量发射 load，且标量 input load 数不减少。
- **只置换 weight、不置换 input** — 最强理由是避免每 step pack input；prototype
  中 M=8 456.456→424.304μs，有收益但远不如 input-only 的 329.008μs，不足以作为
  主方案。
- **置换 input+weight 或增加 lane-permuted 权重副本** — 最强理由是进一步减少
  weight load 指令；但 prototype 中 both-vector 与 input-only 几乎相同
  （328.328 vs 329.008μs），额外权重 layout 契约/显存成本没有对应收益，否决。
- **把 pack 融合进 final RMSNorm 双写** — 最强理由是消除 1.344μs/step pack
  kernel；但输入仅 8×896 half（约 14KiB），该成本相对 129.8μs 净收益很小，而融合
  会扩大 RMSNorm 与 scratch ownership 契约，当前不值得，否决。
- **同时启用 M=4** — 最强理由是扩大 batch 覆盖；但 M=4 baseline 已约 325μs、
  prototype 各变体无收益，启用只会增加 pack，否决。
- **改 tensor core / split-K / 多 warp 归约** — 最强理由是可能利用更强计算单元或
  并行度；但会改变浮点归约顺序、破坏 bitwise 契约，且 LM head 主要不是计算峰值
  受限，否决。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch workload：
  B=8 eager CUPTI 中 LM head `461.410 → 328.068 μs/step`，kernel-only median 约
  **1.406×**；input pack 为 `1.344 μs/step`，total kernel duration 算术和
  `2213.148 → 2083.309 μs`（**-129.838 μs，-5.87%**）。laneinput 权重读取对应
  约 829.9GB/s，接近纯读地板。
- production CUDA Graph paired wall：B=8 6/6 轮为负，median **-6.377%**、mean
  -6.155%、range -8.702%..-3.587%，final checksum 全部一致。B=4 不启用 fast path，
  CUPTI 确认 kernel 数仍 198、无 pack、LM head 仍 324μs；其 wall 小幅偏移没有因果
  路径，不作为收益声明。
- eager total kernel 数 **198 → 199/step**，唯一新增节点是 final postprocess 的
  pack。当前 final norm/LM head/argmax 本来就在 layer CUDA Graph 外 eager 执行，
  pack 成本计入 wall；layer graph capture 内容未改。
- isolated 冷权重 CUDA Graph prototype 中 M=8 baseline 456.456μs、只向量 weight
  424.304μs、只向量 input 329.008μs、both 328.328μs；M=4 baseline 已约 325.320μs。
  prototype 只作 upper bound，但它直接证明了无需改变权重 layout。
- laneinput M=8 与 standard small-M 均为 40 registers、无 stack/local/spill；input
  load 从 scalar 变为 `LDG.E.64.CONSTANT`。`w8a16_matmul.cu.o` 66/66 既有 kernel
  normalized SASS 与 baseline 完全一致，测量 binary 与最终 build 114/114 device
  streams 一致，说明新增 instantiation 没有重扰既有 fallback codegen。
- scratch 仅 `d_batch_hidden_perm` 一份，按 batch×hidden 分配；Qwen B=8 为
  8×896 half≈14KiB，不按层复制。
- 后续若把 final norm/LM head 捕获进 CUDA Graph，或让其他调用方共享 scratch，必须
  重审 ownership/freshness；M=1/2/4 与 W8A16 LM head fallback 不能直接套用本结论。

验证记录：FP16 laneinput 在 N=1021,K=896 与 N=512,K=256 上与 standard small-M
transposed kernel 全部 half bit 一致；M=8 helper 的 logits 与 standard helper
bitwise 一致且 scratch 是 normalized hidden 的纯 permutation；M=1/2/4、K=320、null、
alias 拒绝。真实 Qwen fixture 下完整 ctest 0 failed out of 320（仅可选第二模型
fixture skip）；targeted FFI/paged/CUDA Graph 12/12；全部 W8A16MatMulTest 39/39；
compute-sanitizer memcheck 0 errors、racecheck 0 hazards；B=4/8 eager 与 wall final
checksum 均一致。
