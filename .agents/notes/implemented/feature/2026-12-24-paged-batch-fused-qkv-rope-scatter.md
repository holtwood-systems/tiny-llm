# Agent Note: paged batch M4/8 QKV projection + RoPE scatter 融合

Status: implemented

## Problem

`6b0a08c` 后 continuous M=1 的 QKV projection+RoPE append 已融合并节省约2-3% total。
paged batch 主路径仍分两 kernel：`w8a16_matmul_smallm_fused_laneinput_permuted_kernel<M,3>`
（B=8 约132 μs/step）与 `qkv_bias_rope_scatter_batch` tile epilogue（B=8 约40 μs/step）。
两者相邻，RoPE 同样需要同 head 的 d 与 d+half_d 两列；融合可省每层一个 epilogue
kernel 与 q/k/v scratch 往返，并直接写 q_buf 与分页 KV pool。

## Decision

在 `qkv_fused_append.cu/.cuh` 增加 paged batch 融合入口
`fused_qkv_projection_rope_scatter_batch`（M=4/8）：

1. block=64（2 warps）负责一个 pair（Q/K/V 的 d 与 d+half_d 两列）；
   grid = `(num_q_heads + 2*num_kv_heads)*half_d`。
2. 每 warp 沿用现有 M4/8 laneinput permuted QKV kernel 的 lane-k 子集、j 升序累加、
   warp 树归约与 GEMV half round；lane0 将 MVAL 行 raw half 写入 shared[2][MVAL]。
3. `__syncthreads()` 后 warp0 的 lane0..MVAL-1 每 lane 负责一行，使用与
   `qkv_bias_rope_scatter_batch` 相同的 `__fadd_rn` bias half round、RoPE contraction、
   block table scatter 地址与 invalid block 语义：
   - Q：bias+RoPE 写 `q_buf[row*q_dim + col]`（不依赖 block_id）；
   - K：bias+RoPE 写分页 pool；
   - V：bias 写分页 pool；
   - K/V 行若 block_id<0 或 >=max_num_blocks 跳过，Q 仍写。
4. `forwardPagedBatch` 在 qkv laneinput ready、`use_fused_epilogue`（全量 bias、
   contiguous block tables、head_dim 偶数）、三投影 group_size 相同且新入口校验通过时
   启用；否则回退原 projection + epilogue 链。paged scalar、legacy 非 contiguous
   fallback、prefill、continuous 路径不变。

实现与测量证据见
[RTX 5070 Ti paged batch fused QKV+RoPE scatter 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-paged-batch-fused-qkv-rope-scatter.md)。

## Alternatives considered

- **保持两 kernel** — 最安全；但 epilogue≈40 μs/step 是纯相邻边界，且 QKV 是 paged
  B8 剩余较大段。
- **复用 continuous M=1 fused kernel** — 不能直接复用：batch 有多行、laneinput 布局、
  逐行 positions/block-table scatter；需要独立 MVAL 模板与测试。
- **把 epilogue 融合进 attention** — K/V scatter 需全局可见后才能被 attention 读，
  跨 block 同步不可行。
- **一 warp 算两列** — warp 数减半且每 warp 工作翻倍，paged M8 权重流/延迟风险大；
  采用2 warp/pair + shared 交换。
- **只融合 Q/K、不融合 V scatter** — 仍需单独 epilogue kernel 或 V 路径，省不掉 kernel
  边界，否决。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch eager CUPTI：
  B=8 QKV 合计 `172.10 → 138.00 μs`（projection `131.99→138.00`、epilogue
  `40.11→0`），total `1854.24 → 1827.61 μs`（**-1.44%**），kernel 数
  **199→175**；B=4 QKV 合计 `156.79 → 124.46 μs`，total
  `1552.57 → 1520.69 μs`（**-2.05%**），kernel 数 **198→174**；checksum 完全一致。
- production CUDA Graph wall：B=8 6轮 delta `-5.999%, -1.045%, +0.297%, -3.501%,
  -1.865%, -0.448%`，median **-1.455%**、mean -2.094%、5/6负；B=4 4轮 delta
  `-6.970%, -2.208%, -0.037%, -2.404%`，median **-2.306%**、mean -2.905%、4/4负；
  checksum 全部一致。
- 新 kernel regs：M8=48、M4=40，shared1056/1040，无 spill/local；baseline 121/121
  device function normalized SASS 保持，新增2个 paged fused kernel，测量 binary 与
  最终 build 123/123 streams 一致。
- 验证：`QkvFusedAppendTest` 两个 bitwise 测试（M=4/K=128、M=8/K=896，含 invalid
  block id 行 Q 写/KV 跳过）通过；真实 Qwen fixture 下完整 ctest 324/324（仅可选
  第二模型 fixture skip）；targeted 24/24；compute-sanitizer 59 tests memcheck0/
  racecheck0。
- 仅覆盖 paged batch M4/8、cc12、permuted 权重/scale、全量 bias、contiguous block
  tables、head_dim 偶数与 group_size 相同；paged scalar/prefill/continuous/非 contiguous
  fallback 保持原链，不外推到其他形状/硬件。
