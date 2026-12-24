# Agent Note: M=1 low-N kernel block 几何（2 warps/block）

Status: implemented

## Problem

`5112737` 后 continuous B=1（RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448
adaptive split16）eager CUPTI 分解中，M=1 四个 low/medium-N kernel 仍占：
gate/up+SiLU≈303 μs、down residual≈238 μs、fused QKV≈88 μs、o-proj≈79 μs。
它们统一使用 4 warps/block（block128）：down/oproj N=896 → grid=224 blocks，在96 SM
上分布不均；QKV total_n=1152 → grid=288；gate/up N=4864 → grid=1216。同一 warps
总数下，block2（64 threads）可把 N=896 的 blocks 提到448、改善 SM 分布。

## Decision

仅对 `M==1` 的四个 launch 路径把 warps/block 从4改为2（其他 M 仍4，paged/prefill/
fallback 路径行为不变）：

1. `launchSmallMFused`（M1 fused QKV/多投影标准-input 路径）；
2. `launchGateUpSiluPermuted`（M1 gate/up+SiLU 标准-input 路径）；
3. `w8a16_matmul_permuted` 的 layout-permuted 分支（M1 单投影，主要 o-proj）；
4. `w8a16_matmul_permuted_residual`（M1 down residual 标准-input 路径）。

不改 kernel 内算术、warp 归约、layout、API 或 kernel 节点数；只改 block/grid 分组。
block 内每个 warp 仍独立负责一个输出列，bitwise 输出不变。

实现与测量证据见
[RTX 5070 Ti M=1 low-N block 几何报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-m1-low-n-block-geometry.md)。

## Alternatives considered

- **保持 4 warps/block** — 最安全；但 M1 低 N grid 偏少且 SM 分布不均，block2 四段
  均一致小幅改善，值得收口。
- **block1（32 threads/block）** — 对 M1 down 实测 `241.62 μs`，比 block4/2 更慢
  （block 调度开销/occupancy 粒度差），否决。
- **block8（256 threads/block）** — 在同类低 N split-M 几何实验中也更慢，grid 更少，
  不采用。
- **全局 M1/M2/M4/M8 都改 block2** — M4/8 paged 路径已由 split-M2 等独立优化，
  block2 可能影响其它形状；只按实测 scope 到 M1。
- **改 kernel 内每 warp 多列/向量化** — 已有 sm_120 负证据或需改布局，工程半径更大，
  本轮先做 launch 几何微调。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 continuous FFI strategy2 eager
  CUPTI：B=1 gate/up `303.47 → 301.72`、down `237.54 → 235.31`、QKV
  `88.33 → 87.42`、oproj `78.57 → 77.44 μs`，total `1385.89 → 1379.95 μs`
  （**-0.43%**），kernel 数保持197→197。
- B=8 continuous total `8834.28 → 8740.03 μs`（**-1.07%**），四段均下降，kernel 数
  保持1549→1549；checksum B=1/B=8 base/fused 完全一致。
- production TPOT（tiny_llm_bench，4轮）噪声约 ±1.4%：短 prompt median +0.732%、
  mean +0.731%、2/4负；长 prompt median -0.116%、mean -0.299%、2/4负。符号混合，
  无法分辨0.43% device 收益；不作为正向或回归 TPOT 证明。
- 探索：M1 down block1 实测 `241.62 μs`，比 block4/2 更慢，未采用。
- SASS：baseline/final 120/120 device function normalized streams 全部一致（仅 host
  launch 几何改动）；测量 binary 与最终 build 120/120 一致。
- 验证：`W8A16MatMulTest.*` 39/39；真实 Qwen fixture 下完整 ctest 322/322（仅可选
  第二模型 fixture skip）；targeted FFI/paged/CUDA Graph + contiguous 22/22；
  compute-sanitizer 54 tests memcheck0/racecheck0。
- 只 scope M1；paged scalar M1 也使用这些 launcher 获得同几何但未单独做性能声明；
  M2/4/8、paged batch、prefill 几何不变。收益只绑定当前 GPU/模型/N/K/workload 与
  nvcc 13.3，不能外推到其他形状/硬件。
