# Agent Note: QKV epilogue 2D grid 映射

Status: implemented

## Problem

`38a2b12` 后 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch
B=8 eager CUPTI 中，QKV bias+RoPE+scatter 融合 epilogue 24 层合计约 44 μs/step
（每层约1.8 μs）。[QKV epilogue 融合](./2026-12-23-qkv-epilogue-fusion.md) 的 flat
kernel 用 thread idx 经 runtime `% half_d`、`/ half_d`、`% num_q_heads` 等映射
row/head/d；SASS 中可见多组 `IMAD.HI.U32`、`MUFU.RCP` 除法序列。B=8 总线程5120，
按 block=256 只有20 blocks，SM 分布也不均。

## Decision

保留原 flat kernel 作为 fallback，新增 2D grid tile kernel：

1. `blockIdx.x = work item`（num_q_heads 个 Q head + num_kv_heads 个 K head +
   2*num_kv_heads 个 V half-head），`blockIdx.y = token row`，`threadIdx.x = d`
   （0..half_d-1）。
2. 每个线程直接得到 head/row/d，不再做 runtime head/d 除法；Q/K/V 仍调用同一
   `add_bias_rounded_to_half`、`detail::rope_rotate_first/second`、`add_bias_to_half`
   与相同 scatter 地址公式，逐元素独立，因此输出逐 bit 不变。
3. `half_d <= 1024` 时使用新 kernel；更大 head_dim 保留原 flat kernel fallback。
4. 不改 API、layout、workspace、数据流或 kernel 节点数；prefill 路径不变。
5. 后续将同一 2D grid item×d 映射扩展到 `qkv_bias_rope_append_decode_kernel`
   （continuous 单 token append，无 row 维，grid=items/block=half_d）；`half_d<=1024`
   走 tile kernel，否则保留原 flat fallback。逐元素 bias/RoPE/append 算术不变。

实现与测量证据见
[RTX 5070 Ti QKV epilogue 2D grid 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-qkv-epilogue-2d-grid.md)。

## Alternatives considered

- **只调 block size（256→128/64）** — 最强理由是不改索引代码；但实测 epilogue 只从
  44.2 降到43.8/43.3 μs，收益 ≤1.5 μs，未解决 runtime 除法，否决。
- **模板化 head_dim / num_heads 常量** — 最强理由是可把除法变常量乘法；但会为特定模型
  几何实例化多套 kernel，通用性与维护成本差，2D grid 直接消除除法更干净。
- **保持 flat kernel** — 最安全；但每线程多组整数除法且 blocks 少，真实模型 epilogue
  有稳定约3.7–3.8 μs/step 收益，放弃可惜。
- **只在 paged scatter/batch 改，continuous append 保持 flat** — 最强理由是缩小首轮
  半径；后续 continuous 真实模型测量显示 append epilogue B=1 -6.1%、B=8 -5.1% 且
  bitwise 通过，因此作为同映射扩展纳入，不再保留该限制。
- **融合进 QKV matmul** — 可少一个 kernel 边界，但跨 warp 数据依赖/布局复杂，远超本轮
  launch 映射优化，否决。

## Consequences

- 真实模型 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch：
  B=8 epilogue `44.238 → 40.525 μs/step`（**-3.713 μs，-8.4%**）；B=4
  `44.104 → 40.296 μs/step`（**-3.808 μs，-8.6%**）。kernel 数保持
  199→199 / 198→198。
- total device-time 观测值 B=8 `1868.787 → 1860.908 μs`、B=4
  `1563.724 → 1555.475 μs`；其中还含其它段噪声，保守因果收益约3.7 μs/step
  （约0.2% total），不把观测 total delta 全部归因给本改动。
- production CUDA Graph wall：B=8 6轮 median +0.111%、mean -0.415%、3/6负（混合，
  无法分辨0.2%收益）；B=4 6轮 median **-0.877%**、mean -0.911%、5/6负；合并12轮
  median **-0.805%**、mean -0.663%、8/12负。wall 只作弱支持，不夸大端到端收益。
  final checksum 全部一致。
- continuous append 扩展（baseline `2fc4e48`，FFI strategy 2，prompt448）：
  B=1 append epilogue `37.329 → 35.069 μs/step`（**-6.1%**），total 观测
  `1418.803 → 1417.771 μs`（约0.16%因果收益）；B=8 continuous（FFI 逐行）append
  `297.293 → 282.202 μs`（**-5.1%**），total `9126.486 → 9063.041 μs`（约0.7%）；
  kernel 数保持197/1549，checksum 一致。B=1 total 很小，不外推到所有 continuous 负载。
- codegen：flat batch regs28/static lines693 → tile batch regs26/lines208；flat scalar
  regs28 → tile scalar regs32，均无 spill/local。tile scalar 本轮没有性能声明，但
  bitwise 门禁通过；`half_d>1024` 仍回退原 flat kernel。其余 117 个 baseline device
  function normalized SASS 全部保持，测量 binary 与最终 build 119/119 streams 一致；
  append 扩展后 baseline 119/119 保持，新增1个 append tile kernel，测量 binary 与
  最终 build 120/120 streams 一致。

验证记录：`QkvEpilogueTest` scalar/batch/append 3/3 bitwise 通过；真实 Qwen fixture 下
完整 ctest 0 failed out of 321（仅可选第二模型 fixture skip）；targeted FFI/paged/CUDA
Graph 16/16；compute-sanitizer memcheck 0 errors、racecheck 0 hazards；B=4/8 eager 与
wall final checksum 均一致。continuous append 扩展通过 `QkvEpilogueTest` append bitwise、
continuous B=1/B=8 eager CUPTI checksum 一致与 targeted sanitizer（12 tests 0 errors/
0 hazards）。
