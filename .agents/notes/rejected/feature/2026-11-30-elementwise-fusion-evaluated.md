# Agent Note: elementwise 小 kernel 融合（evaluated，不立项）

Status: rejected — graph 口径取证显示收益上限低于测量噪声，epilogue 融合复杂度不对等

## Problem

eager CUPTI 归因显示 elementwise/norm 小 kernel 群固定约 380-500us/step
（B=1 kernel time 23%），疑似延迟/占用率地板，存在合并空间。

## Proposal

被否决的方案：合并 elementwise 小 kernel 减少启动固定成本。三个具体方向：
①连续对 bias_qkv+rope 融合（省 24 kernel/step）；②bias/rope 融入 QKV GEMM
epilogue；③rmsnorm 多 block 分段归约提高并行度。

## Evidence

graph 口径取证（`docs/performance/results/2026-11-30-rtx4090-elementwise-graph-cost.md`，
生产 kernel 入口+生产参数 24 层 144 kernel 序列，CUDA graph capture+replay）：

- graph 内真实固定成本 **190us/step**（B=1）/196us（B=8），recheck 极稳定——
  eager CUPTI kernel duration 口径（380us）**高估约 2 倍**（启动斜率/时钟效应）。
- 真实占比：B=1 wall 1.69ms 的 ~11.2%，B=8 wall 3.06ms 的 ~6.4%。
- 层内 kernel 顺序被 GEMM/attention 隔开，唯一连续可融合对 bias_qkv+rope
  上限 ~31us/step（B=1 wall 1.8%），低于 FFI 交替 A/B 测量噪声水平。
- epilogue 融合理论上限 ~63us/step（~3.7%），但 rope 的 head_dim pair 旋转与
  一 warp 一列 GEMM 结构不匹配，寄存器/复杂度风险与收益不对等。

## Alternatives considered

- bias_qkv+rope 连续对融合：上限 1.8%，低于测量噪声，放弃。
- GEMM epilogue 融合：上限 ~3.7%，结构不匹配、风险高，放弃。
- rmsnorm 多 block 分段归约：896 元素太小，跨 block 归约同步成本不划算，放弃。

## Consequences

- 不立项。方法论教训记录：**eager CUPTI kernel duration 不能直接当作 graph
  内时间占比**——小 kernel 的 graph 口径成本约为 eager 口径一半；后续归因
  涉及小 kernel 占比判断时须用 graph capture+replay 微基准口径复核。
- 重开条件：若未来 B=1 wall 降至 1ms 以下使 elementwise 占比相对升至 ~19%，
  可用本取证数据直接重开（kernel 序列未变前提下无需重新测量）。
