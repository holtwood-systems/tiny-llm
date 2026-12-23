# Agent Note: split-KV combine 融合到最后一个 partial block

Status: implemented

## Problem

split-KV decode 原本在每个 qhead 的 `num_splits` 个 partial block 写 `(m,l,acc)` 后，
统一等待整个 partial kernel 结束，再由独立 combine kernel 对每个 qhead 做跨 split 归约。
该结构把所有 qhead 的 straggler 拉成同一个 kernel 边界；即使某个 qhead 的 split 已先完成，
也不能提前合并。RTX 5070 Ti 真实模型归因显示，combine kernel 自身约 60 μs/step，而
独立 kernel 边界造成的等待比这个小量算术更大。

[continuous split-KV 默认化](2026-12-24-contiguous-splitkv-default.md)已证明 split8 的
长上下文收益，但也把每层 attention 从 1 个 kernel 变成 2 个。原 split-KV 设计曾否决
单 kernel 信号量归约；新原型测量推翻的是其中的收益假设，而不是 memory-ordering 审计
顾虑，因此本项以生产级 workspace 所有权与 canonical fence/ticket 协议重访该否决。

## Decision

continuous、paged 单条与 paged batch split-KV decode 现在都使用 fused-combine 入口；
既有两段式入口保留，不作为 production 路径，但继续作为 bitwise oracle 与诊断工具。

fused partial kernel 仍先写与原实现完全相同的 `(m,l,acc)` partial。随后每个 block 执行
caller-owned counter ticket：

1. block 内先 `__syncthreads()`，确保本 block 所有线程的 partial 写完成；
2. thread 0 按 CUDA `threadFenceReduction` canonical 协议执行
   `__threadfence() → atomicAdd(counter,1) → __threadfence()`；
3. 第二个 `__syncthreads()` 把 ticket 传播给全 block；
4. 读到 `num_splits-1` 的最后一个 block 执行与原 combine kernel 相同的 M/L/acc 循环，
   写 output，然后用 `atomicExch(counter,0)` 复位 counter。

counter 由 `LayerWorkspace` 按 batch row × qhead 分配。分配后 `cudaMemset` 清零并显式
`cudaDeviceSynchronize()`，因为 `cudaMemset` 对 device memory 不保证 host-side 同步；
不能把未确定完成的初始化交给任意（包括 non-blocking）stream。kernel 不分配内存，也不使用
device-global 状态。正常完成的 fused kernel 会把 counter 复原为 0，因此 CUDA Graph
capture/replay 不需要额外 memset 节点。

partial 布局、split 边界、online softmax、combine arithmetic、输出位模式、`num_splits=1`
数值 rollback 与 CUDA Graph launch 形状都不变。production 没有提供 fused/unfused 运行时
开关；显式 `TLLM_ATTN_SPLITKV=1` 仍是数值 rollback，但不是 split8 性能等价 fallback。

## Alternatives considered

- **维持独立 combine kernel** — 最简单、无跨 block 同步协议，也是原设计；但实测显示
  kernel 边界本身丢掉 per-qhead 提前合并机会，长上下文 split8 attention 成本被高估
  最多约 40%，否决。
- **prototype 的 device-global counter 直接生产化** — 改动最小且性能曾验证；但不同模型
  实例/并发 stream 会共享隐式状态，违反 kernel 零状态与所有权边界，否决。
- **每次 attention 前 memset counter** — 协议易懂；但每层新增 memset 节点会抵消融合收益，
  CUDA Graph 中还要处理 capture/replay 初始化，否决。
- **CUDA thread block cluster / cluster sync** — 语义更结构化；但 cluster 尺寸、launch
  attribute、架构可用性与 graph capture 约束扩大移植面，且 `num_splits` 是运行时 host
  参数，否决。
- **把 combine 融入后续 O projection GEMM** — 可再少一个边界；但每个 GEMM warp 会重复
  combine 输入元素或需要跨 block 先决同步，反而扩大数值 kernel 契约，否决。
- **只在连续路径做，paged 留两段式** — 范围最小；但三条 split 路径共享 combine 算术和
  workspace 所有权。统一 fused 后行为与测试矩阵更一致，未采纳分裂方案。
- **`cuda::atomic_ref` 显式 acquire/release** — 语义表达更现代；但 CUDA 11.6 才可用，
  高于项目 CUDA 11.0/cc7.0 下限。canonical `atomicAdd`+fence 是兼容下限的选择。

## Consequences

收益：RTX 5070 Ti CUDA Graph continuous attention 微基准中，split8 在 visible 448/1024/2048
分别约 1.412×/1.532×/1.647×；真实模型 eager CUPTI 归因中 attention device time 从约
333 μs/step 降到约 193 μs/step，kernel 数从 245/step 回到 221/step，fixed-input checksum
不变。production CUDA Graph bench 在 prompt449+decode64 workload 中 TPOT median 改善
**6.28%**（四轮全负，范围 -7.25%..-4.42%）。短 prompt median 仅约 -1.35%，不作为主要收益声明。

代价与边界：production kernel 增加跨 block ticket 协议，正确性依赖 canonical fence 顺序、
caller workspace 串行复用和 counter 正常复位。既有 partial workspace 本来就不支持同一
workspace 并发多 stream，本设计没有扩大该约束。paged batch 已接入并有 bitwise correctness
证据，但本批性能测量只覆盖 continuous B=1，不对 paged batch 做性能声明。

重访触发：若项目最低 CUDA 提升到 11.6+，可重访 `cuda::atomic_ref`；若未来实现 thread block
cluster、改变 split 自适应策略、允许 workspace 并发 stream，或重写 attention partial，必须
重新审计 memory ordering 并用同一 graph harness 重测。不要把本批 ratio 外推到其他 split 值、
GPU、batch 或上下文窗口。

## Verification

- fused vs 两段式 continuous/paged：split1/2/4/8 bitwise 一致，counter 归 0；batch fused
  与 row-wise 两段式 bitwise 一致，batch×qhead counter 归 0。
- targeted split-KV 14/14；CUDA Graph 捕获后改变 visible length 并多次 replay，graph 与
  eager fused bitwise 一致且 counter 全 0；真实模型 graph/non-graph 与 env invalidation
  targeted tests 7/7。
- targeted compute-sanitizer memcheck **0 errors**、racecheck **0 hazards**。
- FFI eager CUPTI 两轮 fixed-input final checksum 均为 `10143092167174866767`。
- 完整 `ctest` 300/300 通过；仅有既有 `SecondModelTest.LoadsAndGeneratesWithDistinctGQA`
  因缺模型跳过。
- 原始数据、harness、分析脚本与完整测试日志归档在
  [证据报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-splitkv-fused-combine.md)
  与 [数据目录](../../../../docs/performance/results/data/2026-12-24-splitkv-fused-combine/)。
