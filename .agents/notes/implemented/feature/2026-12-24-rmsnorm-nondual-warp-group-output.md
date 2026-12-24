# Agent Note: non-dual RMSNorm warp-group output 映射

Status: implemented

## Problem

`ba88ddc` 后 continuous B=1（RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M）eager CUPTI
分解中，24 层 `rmsnorm` + `add_rmsnorm_inplace` 合计约 154.7 μs/step（48 个 kernel，
每 kernel 约3 μs），是连续 decode 的重要固定成本。[RMSNorm dual-write vecperm
store](./2026-12-24-rmsnorm-dualwrite-vector-permuted-store.md) 已优化 dual-write 的
output 阶段，但 continuous/scalar 与非 dual fallback 使用 non-dual
`rmsnorm_kernel`、`rmsnorm_inplace_kernel` 与 `add_rmsnorm_inplace_kernel`，其
output 阶段仍是 runtime strided loop。

临时 M=1 gate/up laneinput 实验意外显示：即使 dual-write 多写一份 permuted 输出，
其 FFN RMSNorm 段也比 non-dual 快约16 μs/24层；根因不是 M1 gate/up，而是 non-dual
output loop 的 codegen/展开形态。

## Decision

只改 non-dual RMSNorm 的 output 阶段，保持 sum-of-squares/residual update/warp
归约与 normalize/round 表达式完全不变：

1. 当 `hidden_dim%128==0` 时，output 阶段每个 warp 负责若干 128-element group，
   每个 lane 以 `#pragma unroll` 处理 `i=g*128+lane+32*j`（j=0..3），写
   `rmsnorm_kernel` 的 y、`rmsnorm_inplace_kernel` 的 data、
   `add_rmsnorm_inplace_kernel` 的 y。
2. `hidden_dim%128!=0` 保持原 strided loop，不改变小/非对齐形状行为。
3. 不改 API、layout、block size、kernel 数或数值算术；输出逐 bit 不变。

实现与测量证据见
[RTX 5070 Ti non-dual RMSNorm warp-group 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-rmsnorm-nondual-warp-group-output.md)。

## Alternatives considered

- **继续只优化 dual-write 路径** — 最强理由是已有 vecperm 成果；但 continuous/scalar
  与非 dual fallback 使用 non-dual kernels，遗漏约154 μs/step 的固定成本。
- **把 non-dual 路径直接改走 dual-write 内核并丢弃 permuted 输出** — 最强理由是可复用
  现有代码；但多写一份无用 permuted 数据且需要 dummy scratch，不如直接给 non-dual
  output 阶段同样 warp-group 映射。
- **改变 sum-of-squares 线程映射/block size** — 会改变归约顺序，破坏 bitwise 契约，否决。
- **把 RMSNorm 融合进 QKV/gate-up** — 跨 block 重复统计/依赖，工程半径大，先做纯
  output codegen 优化。
- **只优化 continuous B1 而不改 prefill** — 同一 kernel 被多路径共享，按 `hidden%128`
  门控统一优化更一致，且 non-aligned 保持 fallback。

## Consequences

- continuous FFI strategy 2、真实 GGUF、prompt448、eager CUPTI：
  B=1 RMSNorm `154.738 → 131.375 μs/step`（**-15.1%**），total
  `1417.771 → 1392.664 μs`（**-1.77%**）；B=8 continuous RMSNorm
  `1216.033 → 1035.526 μs`（**-14.8%**），total `9063.041 → 8883.999 μs`
  （**-1.98%**）。kernel 数保持197/1549，checksum 全部一致。
- paged batch fast path 使用 dual-write RMSNorm，本改动仅与 final `rmsnorm_inplace`
  有交集；B=8/B=4 paged total 差异在噪声内，**不声明 paged 收益**。
- continuous FFI wall：B=8 4轮 median **-2.739%**、mean -2.048%、3/4负，与 device
  一致；B=1 安静重跑6轮 median -0.047%、mean -0.612%、3/6负，wall 因 host/同步
  开销无法分辨约1.2% device 收益；首次运行有并发 host 命令干扰，不作为主证据。
- codegen：`rmsnorm_kernel` regs40→40/lines440→688；`rmsnorm_inplace_kernel`
  regs22→30/lines424→672；`add_rmsnorm_inplace_kernel` regs26→31/lines504→752；
  均无 spill/local。静态行数增加来自 aligned/fallback 分支同时编译；其余117个
  baseline device function normalized SASS 全部保持，测量 binary 与最终 build
  120/120 streams 一致。
- 只绑定当前 GPU/模型/workload/hidden_dim 与 nvcc 13.3；prefill 没有独立性能基准，
  不外推；若 hidden_dim%128!=0 或 prefill 成为主负载，需单独重测。

验证记录：`RMSNormTest.*` 9/9（含 small/large hidden、in-place、fused、dual-write
standard/permuted bitwise 与拒绝路径）；真实 Qwen fixture 下完整 ctest 0 failed out
of 321（仅可选第二模型 fixture skip）；targeted FFI/paged/CUDA Graph 16/16；
compute-sanitizer 19 tests memcheck 0 errors、racecheck 0 hazards；continuous
B=1/B=8 eager 与 wall checksum 均一致。
