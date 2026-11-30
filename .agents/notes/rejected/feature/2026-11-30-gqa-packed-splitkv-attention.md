# Agent Note: GQA-packed split-KV attention（原型评估，不生产化）

Status: rejected — 最优配置对比仍慢 7%，sync 结构成本抵消内存共享收益

## Problem

attention splitkv B=8 生产配置 492us/step（graph 口径），KV 读取有效带宽
~652GB/s 近带宽地板；GQA group=7 的 KV 重复读取（321MB/step vs 理想 46MB）
疑似最大可压缩项。

## Proposal

被否决的方案：GQA-packed kernel——每 block 处理一个 kv_head，K/V tile 预载
smem 一次服务 group 内 7 个 q_head，bitwise 设计（每 head 数学独立、归约
逐 head 串行复用生产原语、tile 边界一致）。

## Evidence

原型（`docs/performance/results/data/2026-11-30-attention-splitkv-decomp/bench_gqa_pack.cu`）：

- **bitwise 论证实证成立**：partial 输出 bad=0/59136 maxabsdiff=0。
- 性能（graph 口径，24 层，交替两轮稳定）：
  - B=8：packed 最优 splits16=528us 仍慢于 prod 最优 splits8=492us（+7%）。
  - B=1：packed splits32=251 vs prod splits32=232（+8%）。
  - 同 split 对比 packed 快 22%（s16 528 vs 677）——内存共享收益真实存在，
    但 block 数降 7 倍（B8/s8 仅 128 blocks）且每 tile 归约 sync 增 7 倍，
    并行度×sync 的 structural overhead 在最优配置点无法补偿。
- 归因：同步结构成本主导（v4/v7 同类教训的第三次复现——内存收益必须
  超过结构成本才成立）。

## Alternatives considered

- 归约重构（7 head 并行归约消除串行 sync）：即便乐观改善 20%（~420us），
  相对 prod 收益仅 ~15% kernel 级（B=8 wall ~2.3%），B=1 仍无收益；
  工程量中 large，收益/成本不对等，放弃。
- split 数自适应：packed 需要高 split 补偿并行度但 prod 不需要——配置
  分叉增加维护矩阵，且仍不解决 B=1 负收益，放弃。

## Consequences

- 不生产化。bitwise 原型代码与全部分解数据归档，若未来 attention 成为
  更大瓶颈（如 GEMM 进一步优化后）或 batch 规模增大（B>8 并行度条件
  改变），可用本笔记数据直接重估。
- 方法论沉淀：内存共享类优化的收益上限 = 重复读取消除量，但结构成本
  （sync×串行化×并行度下降）必须先量化——同 split 对比有收益不代表
  最优配置对比有收益。
