# Agent Note: RMSNorm dual-write 合并 permuted store

Status: implemented

## Problem

`4b2e00d` 后 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch
B=8 eager CUPTI 中，两类 RMSNorm dual-write 合计约 153 μs/step（attention plain
RMSNorm 约 69 μs、FFN add+RMSNorm 约 84 μs），48 个 kernel/step，每个约 2.8–3.5 μs。
每步只有 batch=8 个 block，延迟/指令形态比带宽更关键。

现行 output 阶段每个线程按 `i=tid; i<hidden; i+=block_size` 计算并写：
- standard `y[i]`：warp 内连续，coalesced；
- permuted `yp[pos(i)]`：`pos(i)` 在同一 warp 内 stride 4 half，scattered 半字写。

先验证的 shared memory 暂存后按物理 permuted 顺序 coalesced 写，在 24 层 plain+add
组合原型从 0.094592 ms 退化到 0.102528 ms（0.923×）；额外 `__syncthreads()` 与
shared 中转抵消 scatter 写收益，因此否决。

## Decision

不引入 shared memory 或额外同步，改为重映射 output 阶段线程所有权：

1. sum-of-squares、residual update、warp 树归约与 `rms_inv` 计算完全不变。
2. output 阶段每个 warp 负责若干 128-element lane group（`g=warp_id; g<ngroups;
   g+=num_warps`），每个 lane 处理 `r=g*128+lane+32*j`（j=0..3）四个元素，仍按原
   表达式 `__float2half(val * rms_inv * w)` 计算并写 standard `y[r]`（固定 j 时
   warp 内连续）。
3. 同一 lane 的四个 half 在 permuted 布局中恰好对应连续位置
   `yp[g*128+4*lane+j]`，打包成一个 `uint2` 做一次 8-byte coalesced store；无 shared、
   无额外 barrier、无算术或 round 改动。
4. 同时应用于 `rmsnorm_dualwrite_kernel` 与
   `add_rmsnorm_inplace_dualwrite_kernel`；不改 API、layout、block size、fallback 或
   kernel 数。

实现与测量证据见
[RTX 5070 Ti RMSNorm dual-write vecperm 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-rmsnorm-dualwrite-vector-permuted-store.md)。

## Alternatives considered

- **shared memory 暂存后 coalesced 写** — 最强理由是最直接实现物理顺序 coalesced；
  但多一次 `__syncthreads()` 与 shared 中转，原型退化到 0.923×，否决。
- **改变 sum-of-squares 线程映射以使用向量 load** — 最强理由是减少输入 load 指令；
  但会改变逐线程累加分组与归约顺序，破坏 dual-write 与 standard 路径 bitwise 契约，
  否决。
- **只优化 permuted store、保持 standard 写不变** — 这正是采用的方式；单独改动
  standard 输出线程映射也不会减少字节，无需复杂化。
- **把 dual-write 融合进后续 QKV/gate-up GEMV** — 最强理由是可消除 kernel 边界；
  但需要每个 GEMV block 重算/共享 RMSNorm 统计，跨 block 重复工作与数值/工程风险远
  大于本轮 output 阶段 store 优化，否决。
- **维持现状** — 最安全；但原型有稳定 1.139× 组合收益且 bitwise 闭合，放弃可惜。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch：
  B=8 eager CUPTI FFN RMSNorm `84.026 → 65.841 μs/step`（**1.276×**），attention
  RMSNorm `68.624 → 53.090 μs/step`（**1.293×**），两类合计
  `152.650 → 118.931 μs/step`（**1.284×**）；step kernel duration 算术和
  `1902.471 → 1870.420 μs`（**-32.051 μs，-1.68%**），kernel 数保持 199→199。
- B=4 eager CUPTI FFN `82.817 → 66.448 μs/step`（1.246×）、attention
  `69.841 → 53.871 μs/step`（1.296×），合计 1.269×；total
  `1589.555 → 1559.234 μs`（**-30.321 μs，-1.91%**），kernel 数保持 198→198。
- production CUDA Graph wall：B=8 main 6 轮 median -0.869%、4/6 负；追加 extra 4 轮
  后合并 10 轮 median **-1.063%**、mean -0.961%、7/10 负、range
  -4.024%..+4.208%。B=4 6 轮 median **-1.388%**、mean -1.514%、4/6 负、range
  -4.863%..+1.533%。wall 噪声大于收益幅值，方向与 eager device-time 一致，但不把
  median 当精确物理收益；final checksum 全部一致。
- isolated 24 层 plain+add 组合原型：baseline 0.094592 ms → vecperm 0.082912 ms
  （**1.139×**），shared-transpose 0.102528 ms（0.923×）；所有输出 bitwise bad=0。
- codegen：plain regs 40→40，add regs 31→40；两者无 spill/local。grid 只有 batch 个
  block，occupancy 不受 reg 增长限制。静态 instruction line 512→528 / 576→584 只作
  上下文；其余 115 个 device function normalized SASS 与 baseline 完全一致，测量
  binary 与最终 build 117/117 streams 一致。
- 只覆盖 dual-write fast path（`hidden_dim%128==0`、调用方 cc12/M4/8 门控）；plain
  `rmsnorm`/`rmsnorm_inplace`/`add_rmsnorm_inplace` 非 dual-write kernel、prefill 与
  非 conforming shape 均不变，standard 输出仍是权威。

后续非 dual 扩展：[non-dual RMSNorm warp-group output](./2026-12-24-rmsnorm-nondual-warp-group-output.md)
把同一 warp-group 输出映射用于 continuous/prefill/fallback 使用的三个 non-dual kernel。

验证记录：plain dual-write 在 hidden=896/256、add dual-write 在 hidden=896/256/128 上
standard 与 permuted 输出均逐 bit 一致；空指针/alias/非128倍 hidden 拒绝路径保持通过。
真实 Qwen fixture 下完整 ctest 0 failed out of 321（仅可选第二模型 fixture skip）；
targeted FFI/paged/CUDA Graph 13/13；RMSNormTest 9/9；compute-sanitizer memcheck
0 errors、racecheck 0 hazards；B=4/8 eager 与 wall final checksum 均一致。
