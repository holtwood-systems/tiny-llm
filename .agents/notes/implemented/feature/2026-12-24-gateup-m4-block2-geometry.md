# Agent Note: gate/up laneinput M=4 使用 2 warps/block

Status: implemented

## Problem

`833bca9` 后 paged B=4 gate/up laneinput kernel 占约348 μs/step，是 B4 最大段之一。
当前 `launchGateUpSiluLaneInputPermuted` 对 M=4/8 都用 4 warps/block（block128）；
M4 的 N=4864 有4864 warps，block4 → grid=1216 blocks。相邻 M1 low-N 几何优化证明
更小 block 可改善 SM/block 分布；但 M8 已占主路径且 4 warps 表现良好。

## Decision

仅对 `M==4` 的 `launchGateUpSiluLaneInputPermuted` 把 warps/block 从4改为2（block64），
`M==8` 保持4 warps/block。kernel 内算术、lane-k 子集、j 顺序、warp 归约与 dual/pair
输出契约不变；不改 API/layout/节点数。其他 M、paged B8、continuous、prefill 不变。

实现与测量证据见
[RTX 5070 Ti gate/up M4 block2 几何报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-gateup-m4-block2-geometry.md)。

## Alternatives considered

- **保持 block4** — 最安全；但 B4 真实模型 gate/up 段有约1.7%可测收益。
- **M4/M8 都改 block2** — B8 gate/up 448.67→448.03 μs（噪声级），主路径无必要改动；
  只 scope M4 更保守。
- **block1/block8** — 同类低 N 几何实验 block1/8 更差，未采用。
- **改 kernel 内计算/向量化** — 已有 input layout/pairtail/手工 pipeline 负证据，
  本轮只做 launch 几何。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch eager CUPTI：
  B=4 gate/up `347.82 → 341.91 μs`（复测341.31/340.60），total
  `1532.63 → 1522.85 μs`（**-0.64%**），kernel 数保持174→174；B=8 几何不变（仍4
  warps/block），448.67→450.06 μs / total 1797.30→1803.66 μs 为噪声，不声明 B8 收益。
- production paged B4 wall 6轮 delta `-1.092%, +0.307%, -0.117%, +1.904%, -0.757%,
  -0.511%`，median **-0.314%**、mean -0.044%、4/6负、range `-1.092%..+1.904%`；
  wall 方向弱正向且噪声覆盖约1% device 收益，不把 median 当精确物理收益。
- SASS：baseline/final 123/123 device function normalized streams 完全一致（仅 host
  block/grid）；测量 binary 与最终 build 123/123 一致。
- 验证：`W8A16MatMulTest.*` 39/39；真实 Qwen fixture 下完整 ctest 324/324（仅可选
  第二模型 fixture skip）；targeted 26/26；compute-sanitizer 60 tests memcheck0/
  racecheck0；paged B4/B8 eager checksum 各自一致，B4 wall checksum 一致。
- 只绑定 M4、当前 GPU/模型/N/K/workload 与 nvcc 13.3；不能外推到 M8、其他 shape/
  硬件；continuous/prefill 路径不变。
