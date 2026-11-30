# RTX 4090 elementwise 小 kernel 群 graph 口径成本取证（融合立项决策证据）

日期：2026-11-30。commit：2b9cb9e。harness：`data/2026-11-30-elementwise-graph-cost/bench_elem_attrib.cu`。
方法：生产 kernel 入口 + Qwen2.5-0.5b 生产参数（hidden896/inter4864/heads14/kv2/dim64），
24 层 decode step 的 6 类 elementwise/norm kernel 序列（rmsnorm、add_bias_qkv、rope、
add_rmsnorm、silu_mul、add_inplace，共 144 kernel/step），对比 eager 连发 wall 与
CUDA graph capture+replay 时间（20 次 replay 均值，两轮复核）。

## 数据

| B | eager 连发 wall | graph replay | 结论 |
|---|----------------|--------------|------|
| 1 | 434.2/431.7us/step | **189.7us/step**（recheck 189.7/189.6 极稳定） | graph 口径 = eager CUPTI sum（380us）的一半 |
| 8 | 435.5/437.1us/step | **196.2us/step** | 几乎不随 B 增长，固定成本确认 |

平均 1.32us/kernel（graph 内）——kernel 启动/尾部固定成本主导（单 kernel 数据量
仅数 KB，纯传输时间纳秒级）。

## 结论（负结果：不支持独立融合立项）

1. **eager CUPTI kernel duration 口径高估 graph 内真实成本约 2 倍**（kernel 启动
   斜率/时钟效应）。elementwise 真实固定成本：B=1 wall 1.69ms 的 ~11.2%，
   B=8 wall 3.06ms 的 ~6.4%——显著但远小于 eager 口径暗示的 21%。
2. 层内 kernel 顺序被 GEMM/attention 隔开，**唯一连续可融合对为 bias_qkv+rope**
   （省 24 kernel/step ≈ 31us，B=1 wall 1.8%）——低于 FFI A/B 测量噪声水平。
3. 其余融合须进 GEMM epilogue（bias/rope 融入 QKV GEMM 尾部），理论上限
   ~63us/step（B=1 ~3.7%），但 epilogue 内 rope 需跨 head_dim pair 数据交换，
   与一 warp 一列的 GEMM 结构不匹配，工程复杂度/风险与 ~2-4% 上限不对等。
4. 决策：**不立项**。若未来 B=1 wall 显著下降使占比相对上升，可重开评估。

边界：该模型/硬件/kernel 序列口径；不含 attention 辅助 kernel（scatter/combine）。
