# Agent Note: 融合共享输入的 small-M W8A16 投影

Status: implemented

## Problem

batch decode 的 Q/K/V 与 gate/up 投影共享同一个输入，但原本作为独立 small-M GEMM 顺序发射。K/V 投影 N=128 时并行度很低；即使 CUDA Graph 已消除 launch CPU 开销，串行 kernel 边界仍阻止这些列共享一次更大的 warp 池，导致冷权重流式读取下 SM 利用不足。

## Decision

`w8a16_matmul3_same_input_transposed` 与 `w8a16_matmul2_same_input_transposed` 把 Q/K/V 或 gate/up 的列放入一个扁平 column space；一个 warp 仍负责一个输出列，并保持现有 small-M kernel 的 k 维乘加顺序。只在 M∈{2,4,8}、全部转置权重/scale 可用且 group_size 一致时启用；其他情况保留原有逐投影 dispatch。prefill 大 M 与非转置布局语义不变。M=1 融合曾做 prototype，bitwise 可保持，但本机（RTX 4090）冷权重组合链收益不稳定且可低于 1.0，因此不在本架构启用；该结论后被证实为架构相关——sm_120 上同机制稳定为正，现按 cc 12.x 门控启用，见 [2026-12-22-m1-fused-projections-arch-gated](2026-12-22-m1-fused-projections-arch-gated.md)。

## Evidence

RTX 4090 证据见 `docs/performance/results/2026-11-29-rtx4090-fused-shared-input-smallm.md`：kernel 级 fused/separate bitwise 一致；ctest 279/279；24 层不同权重 CUDA Graph 组合链 1.213×；合成大几何 FFI batch graph 3.082196→2.697708 ms/step（1.143×）。不声称真实 GGUF 端到端 TPOT/TTFT。

## Alternatives considered

- **split-warp 增加单投影并行度**：单形状收益更高，但改变浮点归约顺序并引入数值契约变化；已否决。
- **input preload**：不改变乘加顺序，但冷权重组合链无收益且寄存器占用上升；已否决。
- **只融合 Q/K/V，不融合 gate/up**：范围更小；但二者属于同一共享输入边界，且 prototype bitwise 对齐、组合链收益稳定。
- **保持现状**：契约最简单；但冷权重组合链和合成 FFI 均有稳定收益。

## Consequences

Q/K/V 与 gate/up 的 small-M dispatch 多了一层形状/契约门控，group_size 不一致或 M 非 {2,4,8} 时必须保留 fallback。收益只在 batch decode small-M 路径成立；M=1 在 cc 12.x 走门控融合（见上链），其余架构仍是原逐投影 transposed GEMV 快路径。后续优化评测必须先使用冷权重组合链，不能只看热 cache 单形状 kernel。
