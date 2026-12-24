# Agent Note: continuous M=1 QKV projection + RoPE append 融合

Status: implemented

## Problem

`3ff3e80` 后 continuous B=1（RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448）
eager CUPTI 中 fused QKV projection 约87 μs/step，随后 `qkv_bias_rope_append_decode`
epilogue 约35 μs/step；两者相邻且中间仅通过 q/k/v raw half 交互。RoPE 需要同一 head
的 d 与 d+half_d 两列，现有 flat QKV kernel 每 warp 只算一列，无法在 warp 内完成。

## Decision

新增 `fused_qkv_projection_rope_append`（仅 M=1 continuous decode、cc12、K%128==0、
group_size%128==0、permuted 权重/scale 与 bias/RoPE/device positions 齐全）：

1. block=64（2 warps）负责一个 pair（Q/K/V 的 d 与 d+half_d 两列）；
   grid = `(num_q_heads + 2*num_kv_heads) * (head_dim/2)`。
2. 每 warp 沿用 M=1 permuted QKV kernel 的 lane-k 子集、j 升序累加、warp 树归约与
   GEMV half round；lane0 把 raw half 写入 shared[2]，`__syncthreads()` 后
   warp0 lane0 读取两列 raw。
3. epilogue 使用与 `qkv_bias_rope_append_decode` 完全相同的 `__fadd_rn` bias half
   round、`detail::rope_rotate_first/second`、V bias 语义与地址公式：Q 写 `q_buf`；
   K/V 直接写连续 KV pool 的 `append_pos` 行。
4. `attention()` 在 `use_fused_epilogue` 条件成立、三投影 group_size 相同且新入口校验
   通过时启用；否则回退原 projection + epilogue 链。paged batch、prefill、
   continuous 多 token、paged scalar 路径不变。

实现与测量证据见
[RTX 5070 Ti continuous M=1 fused QKV+RoPE append 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-continuous-m1-fused-qkv-rope-append.md)。

## Alternatives considered

- **保持两 kernel** — 最安全；但 epilogue≈35 μs/step 是纯相邻边界，融合可省一个
  kernel 和 k/v scratch 往返。
- **把 epilogue 融合进 attention kernel** — K/V append 需全局可见后才能被 attention
  读取，跨 block 同步不可行，否决。
- **一 warp 算两列** — 无需 shared sync，但每 warp 权重/累加翻倍、warp 数减半，
  低 N/延迟地板风险更大；采用 2 warp/pair + shared 交换。
- **同时融合 paged batch M4/8** — 需处理 M 行、laneinput、block table scatter，半径
  大；先验证 M=1 continuous 切片，paged 另行评估。
- **改权重布局或数值公式** — 不允许，bitwise 契约必须保持。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 continuous FFI strategy2 eager
  CUPTI：B=1 QKV 合计 `122.57 → 92.30 μs`（projection `87.42→92.30`、epilogue
  `35.15→0`），total `1379.95 → 1346.49 μs`（**-2.42%**），kernel 数
  **197→173**；B=8 continuous total `8740.03 → 8470.97 μs`（**-3.08%**），kernel 数
  **1549→1357**；checksum 完全一致。
- production `tiny_llm_bench` TPOT（4轮，CUDA Graph）：短 prompt delta
  `-0.939%, -1.556%, -1.330%, +0.261%`，median **-1.134%**、mean -0.891%、3/4负；
  长 prompt delta `-0.579%, -0.782%, -0.398%, +1.671%`，median **-0.489%**、mean
  -0.022%、3/4负。方向与 device 一致，含离群，不把 median 当精确物理收益。
- 新 kernel regs40、shared1028、无 spill/local；baseline 120/120 device function
  normalized SASS 保持，新增1个 fused kernel，测量 binary 与最终 build 121/121
  streams 一致。
- 验证：`QkvFusedAppendTest` bitwise（q_buf/pool_k/pool_v）与拒绝路径通过；真实 Qwen
  fixture 下完整 ctest 323/323（仅可选第二模型 fixture skip）；targeted 23/23；
  compute-sanitizer 58 tests memcheck0/racecheck0。
- 仅覆盖 continuous M=1；paged batch/prefill/multi-token/其他 arch/非 permuted/group_size
  不一致均回退原链；收益只绑定当前 GPU/模型/workload/nvcc 13.3。

后续 paged batch M4/8 同型融合见
[paged batch fused QKV+RoPE scatter](./2026-12-24-paged-batch-fused-qkv-rope-scatter.md)。
