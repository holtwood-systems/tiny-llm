# Agent Note: M=1 融合投影扩展（arch 门控 cc 12.x）

Status: implemented

## Problem

B=1 单流 decode 完全未走融合投影路径：`launchSmallMFused` 的 `switch(M)` 只实例化
M∈{2,4,8}，M=1 显式回退逐投影。CUPTI 归因显示每 step 389 个 kernel 中 169 个未融合
GEMM 占 GPU 时间 65.1%；K/V 投影（N=128）仅 128 个 warp，并行度严重不足。但
[2026-11-29-fused-shared-input-smallm](2026-11-29-fused-shared-input-smallm.md)
明确记录：M=1 融合在 RTX 4090 prototype 中"冷权重组合链收益不稳定且可低于 1.0，
因此明确不启用"——直接对全部架构启用会退化 sm_89 已验证行为。

## Decision

`launchSmallMFused` 增加 `case 1`（permuted 与 transposed 两路），但仅在
compute capability major == 12 时启用（`cudaDeviceGetAttribute` 静态缓存查询），
其余架构返回 false 保持逐投影回退。融合 kernel 模板实例化 MVAL=1 后与逐投影
m1 入口同 lane-k 子集、同归约顺序、同树归约，bitwise 等价是结构性的。
测试扩展：`expectFusedSharedInputBitwise(1)`（cc 12.x 上跑，其他架构 GTEST_SKIP）
与 `FusedSharedInputM1ArchGate`（断言门控方向与设备 cc 一致）。

## Evidence

`docs/performance/results/2026-12-22-rtx5070ti-m1-fused-projections.md`（RTX 5070 Ti,
Qwen2.5-0.5B Q4_K_M）：探针 fused vs unfused bitwise bad_bits=0；冷权重组合链
配对 median 1.345x（8 轮 1.322-1.377）；生产 CUDA Graph 每 step kernel 数
389→317（-72=3/层×24）；逐 token checksum 与基线逐位一致；`tiny_llm_bench`
TPOT 配对 median 1.077x（base 2.003-2.017 vs gated 1.858-1.883ms）；ctest 287/287。

## Alternatives considered

- **全架构无条件启用**：实现最简单；但 sm_89 时代实测收益不稳定且可退化，
  机器已回收无法重测——拿已验证行为冒险不可接受。
- **split-K 提升单投影并行度**：kernel 级 down proj 1.25x，但 K=896 投影撞
  launch 地板反而更慢，且改变浮点归约顺序破坏 bitwise 契约；端到端上限
  ~2%，维持否决。
- **lm_head GEMV 优化**：实测 fp16 已达 821 GB/s（峰值 92%），无 kernel 级
  headroom；q4 直读涉及精度契约，超出本次范围。

## Consequences

收益：B=1 decode TPOT 约 -7%（sm_120 实测），kernel 数 -72/step，数值契约零变化。
代价：dispatch 引入首次调用的 device 查询（静态缓存）与一条架构分支；cc 12.x 之外
用户无变化也无收益。跨代结论反转已成系统内第二次（trifuse gated_mlp 同型）——
本仓任何"某架构上否决过的优化"重访时必须先查 arch 门控而非直接放弃。重访触发：
实测 sm_89/sm_90 机器、hidden 明显更大的模型几何、或 batch decode 普及后 B=1
路径权重下降。与
[2026-11-29-fused-shared-input-smallm](2026-11-29-fused-shared-input-smallm.md)
互链：该篇 M∈{2,4,8} 融合决策不变，本篇部分取代其"M=1 明确不启用"条款
（限定为 sm_89 证据，非普遍结论）。
