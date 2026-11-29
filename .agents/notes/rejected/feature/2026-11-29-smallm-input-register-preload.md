# Agent Note: small-M W8A16 输入寄存器预载

Status: rejected — 热 cache 孤立 kernel 有收益，但冷权重组合链与合成 FFI 无收益且寄存器占用上升

## Problem

batch decode 的 W8A16 small-M kernel 已摊薄权重读取，但 RTX 4090 实测仍占大几何 FFI batch graph step 的主要时间。每个 lane 在内层循环中对 M 个 accumulator 交错执行 input load + FMA；input load 不依赖 output column，初看可以把它们提升成稳定的行寄存器组，改善指令调度与内存延迟重叠。

## Proposal

在 `w8a16_matmul_smallm_transposed_kernel` 的每个 k 步先把 M 个 input 值载入 `float a[MVAL]`，再读取权重/scale 并复用这些寄存器完成 FMA。该改动只改变 load 调度，不改变每个 accumulator 的乘加顺序，因此 prototype 初看是低风险 bitwise-noop。

## Evidence

RTX 4090 审计结果见 `docs/performance/results/2026-11-29-rtx4090-smallm-preload-audit.md`：

- 孤立 `tiny_llm_kernel_bench --smallm`：M=4/8 多个形状稳定加快，最高约 1.226×；这是支持该方案的最强证据。
- 24 层、每层不同权重的 CUDA Graph q/k/v/o/gate/up/down 组合链：两种运行顺序下 preload 都没有收益，median 反而略慢。
- 合成大几何 FFI batch graph：3 轮结果重叠，median 也未改善。
- `cuobjdump` 显示寄存器占用上升：M=8 40→44 regs，M=4 40→43 regs，M=2 37→39 regs。

因此热 cache 单形状收益不能迁移到更接近生产的冷权重流式读取口径；不采纳。生产 kernel 未改动。

## Alternatives considered

- **采纳 input preload**：最强理由是实现很小且不改变乘加顺序，孤立 kernel 最高约 1.23×；但组合链与 FFI 反证优先，且寄存器压力上升，故否决。
- **vec4 权重加载**：实现简单，四个真实形状约 1.03×–1.04×；但改变归约顺序，收益不足。
- **split-K 到多个 warp**：q/k/v/down 单形状最高约 2.65×；但 gate/up 明显回退，且必然改变浮点归约顺序，不值得为它引入形状门控和数值契约变化。
- **每 warp 多列复用 input**：不改变归约顺序；但 C2/C4 的收益随 M/N/K 与寄存器压力反转，多个形状明显退化，没有简单一致的 dispatch 规则。
- **保持现状**：缺少新的 kernel-level 收益；但这是本轮证据支持的选择。

## Consequences

后续不要仅凭 `kernel_bench --smallm` 的热 cache 单形状结果采纳 small-M GEMM 优化。任何新方案必须先通过 24 层不同权重 CUDA Graph 组合链，再看合成 FFI batch graph；否则容易把指令调度/缓存假象误认为生产收益。若重新考虑 split-warp，还必须先明确是否接受 batch/scalar 数值契约变化。
