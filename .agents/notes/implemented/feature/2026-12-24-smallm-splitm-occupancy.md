# Agent Note: small-M split-M2 warp occupancy for low-N projections

Status: implemented

## Problem

`bf6dc0f`（FP16 LM head input lane permutation）之后，RTX 5070 Ti/sm_120、Qwen2.5-0.5B
Q4_K_M、固定 prompt448 paged batch B=8 decode 的剩余主要 device-time 段约为：
gate/up 447 μs、attention 424 μs、down pairinput residual 402 μs、LM head 329 μs、
oproj laneinput 142 μs、QKV laneinput 133 μs。down 与 oproj 的输出列 N=896，而
[down pairinput residual](./2026-12-24-down-input-pairwide-vector-load.md) 与
[oproj laneinput](./2026-12-24-oproj-input-lane-permutation.md) 都是“一 warp 一输出列、
寄存器持有全部 M 行累加器”，整个 kernel 只有 896 warps；在 RTX 5070 Ti 级 GPU 上
平均约 9 warps/SM，长 K 循环（down K=4864=19×256）难以隐藏指令/访存延迟。

split-K 能增加并行度但会改变 fp32 归约顺序；此前 M=1 split-K 探针也因 K=896 形状
收益不一致和 bitwise 契约问题未生产化。另一条不改变数值的路径是按 **输出行 M** 拆分：
同一输出列由同一 block 内 2 个 warp 负责，每个 warp 仍执行与现行 kernel 完全相同的
lane-k 子集、k 升序累加、warp 树归约与 epilogue，只是分别处理 M 的一半行。两 warp
放在同一 block，重复读取的同一列权重期望由 L1 共享，同时把总 warp 数从 896 提升到
1792、寄存器累加器减半。

## Decision

生产现在在低 N 形状（`N<=1024`）启用 split-M2；`N>1024` 保留原一 warp 一列 kernel，
避免宽输出在并行度已充足时承担重复权重 decode：

1. down pairinput residual：`w8a16_matmul_smallm_pairinput_permuted_residual_splitm2_kernel`
   服务 M=4/8。block 4 warps 负责 2 个输出列，每列 2 warp；M=8 用 `MVAL=4`（每 warp
   4 行），M=4 用 `MVAL=2`（每 warp 2 行），grid=`ceil(N/2)`。每行仍按原 pair 顺序
   累加 8 个 activation，residual fp32 add+round 不变。N>1024 回退原
   `w8a16_matmul_smallm_pairinput_permuted_residual_kernel` M4/M8。
2. oproj laneinput non-residual：M=8 且 `N<=1024` 使用
   `w8a16_matmul_smallm_laneinput_permuted_splitm2_kernel<4>`（每列 2 warp 各算 4 行）；
   M=4 与 N>1024 保留原一 warp 一列 kernel。
3. 不改变任何公开 API 参数/返回契约，不新增 kernel 节点，不改变 input/weight layout；
   QKV、gate/up、LM head、M=1/2、prefill、scalar/continuous decode 均保持原路径。
4. bitwise 由逐行独立性保证：每一行的 lane-k 子集、j 升序累加、warp 树归约、GEMV half
   round 与 residual fp32 add+round 都和原 kernel 相同。

isolated 24 层冷权重 CUDA Graph 原型（每层不同权重，交替测量，全部 `bad_bits=0`）：

| 形状 | baseline median | split-M2 median | ratio | 生产 |
|------|----------------:|----------------:|------:|------|
| down M=8 | 0.389696 ms | 0.352928 ms | **1.104×** | 启用 |
| down M=4 | 0.296928 ms | 0.234112 ms | **1.268×** | 启用 |
| oproj M=8 | 0.110304 ms | 0.079584 ms | **1.386×** | 启用 |
| oproj M=4 | 0.066048 ms | 0.067104 ms | 0.984× | 不启用 |
| QKV M=8 | 0.101632 ms | 0.102944 ms | 0.987× | 不启用 |
| QKV M=4 | 0.085472 ms | 0.088064 ms | 0.971× | 不启用 |

实现与测量证据见
[RTX 5070 Ti small-M split-M2 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-smallm-splitm-occupancy.md)。

## Alternatives considered

- **split-K 增加并行度** — 最强理由是可直接把单列长 K 分给多 warp，M=1 探针在 down 上
  曾约 1.25×；但 split-K 改变 fp32 累加顺序，破坏 bitwise 契约，且 K=896 形状收益不
  一致，否决。
- **split-M4（4 warp/列）** — 最强理由是并行度更高、每 warp 累加器更少；但原型 down
  M=8 为 0.440128 ms、M=4 为 0.387488 ms，均明显慢于 baseline，重复权重 decode/调度
  成本超过延迟隐藏收益，否决。
- **对所有 small-M 投影统一 split-M2** — 最强理由是 dispatch 简单一致；但 oproj M=4、
  QKV M=4/8 原型均退化，gate/up/LM head 也没有正证据，不能外推。
- **对任意 N 都启用 split-M2** — 最强理由是代码最简；但 N=896 之外没有证据，宽输出
  并行度已充足，重复权重 decode 可能退化，因此保留原 kernel 作为 `N>1024` fallback。
- **保持一 warp 一列不变** — 最安全且代码最少；但 down/oproj 的低 warp 数问题在
  isolated 与真实模型都有稳定正收益，放弃会留下明确空间。
- **显式 shared memory 共享重复权重** — 最强理由是避免两 warp 重复全局读取；但同 block
  两 warp 读同一地址可利用 L1，显式 shared 会增加同步/拷贝指令并改变 codegen，暂不引入。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch workload：
  B=8 eager CUPTI 中 down pairinput residual `401.764 → 294.984 μs/step`（kernel-only
  约 **1.362×**），oproj `141.805 → 105.107 μs/step`（约 **1.349×**）；step kernel
  duration 算术和 `2087.908 → 1946.353 μs`（**-141.555 μs，-6.78%**）。
- B=4 eager CUPTI 中 down pairinput residual `308.549 → 246.026 μs/step`（约
  **1.254×**），oproj M=4 按设计不变；total `1650.370 → 1588.246 μs`（**-62.124 μs，
  -3.76%**）。
- production CUDA Graph paired wall：B=8 6/6 轮为负，median **-5.817%**、mean -5.317%、
  range -6.942%..-2.978%；B=4 6/6 轮为负，median **-3.731%**、mean -4.092%、range
  -7.847%..-1.589%。final checksum 全部一致。
- kernel 数不变：B=8 199→199/step、B=4 198→198/step；没有新增节点、pack 或布局。
- codegen：down M=8 从旧 pairinput residual 54 regs 降到 split-M2 40 regs；down M=4
  与 oproj M=8 保持 40 regs，均无 spill/local。静态 instruction line 只作上下文，
  不能直接当动态总指令（split-M2 总 warp 数翻倍）。
- 既有 67 个 `w8a16_matmul.cu.o` baseline device function normalized SASS 全部保持
  一致；新增 3 个 split-M2 instantiation。测量 binary 的 114/114 device streams 与
  最终 build 一致，最终 build 额外保留 3 个 `N>1024` fallback kernel。
- 重复权重 decode 依赖同 block L1 共享假设；若 GPU/调度器或编译器 codegen 变化，
  必须重测。收益只绑定上述 GPU/模型/量化/workload/cc12 与当前 nvcc 13.3 生成代码。

验证记录：down pairinput residual M=4/8 与 oproj laneinput M=4/8 在生产形状、附加
conforming 形状、奇数 N=513 尾列与 N=2049 fallback 上全部 bitwise 一致；非 conforming
M/K/group_size、null、alias 拒绝路径保持通过。真实 Qwen fixture 下完整 ctest 0 failed
out of 320（仅可选第二模型 fixture skip）；targeted FFI/paged/CUDA Graph 12/12；全部
W8A16MatMulTest 39/39；compute-sanitizer memcheck 0 errors、racecheck 0 hazards；
B=4/8 eager 与 wall final checksum 均一致。
