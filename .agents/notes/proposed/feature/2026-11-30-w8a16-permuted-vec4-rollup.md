# Agent Note: permuted vec4 推广至 wq/wk/wv/w1/w3（M=1 GEMV 与融合 kernel）

Status: proposed

## Problem

permuted vec4 落地后的新 CUPTI 归因（eager 口径，数据在
`docs/performance/results/data/2026-11-30-cupti-attribution-post-permuted/`）：

- B=1（kernel time 2155us/step）：qkv/gate/up 逐投影 m1 GEMV x120 = 713us（33%）；
  elementwise 小 kernel 群固定约 504us（23%）；lm head 289us 已贴带宽地板
  （272MB 权重 / 纯读带宽的 1.06-1.15×，空间 ≤15%，不立项）。
- B=8（3385us/step）：permuted oproj/down 1055us（31%）；融合 gate/up（Li2）
  651us + 融合 qkv（Li3）336us = 986us（29%）；attention 515us；lm head 313us；
  elementwise 约 504us 固定。

wq/wk/wv/w1/w3 的 data_t 仍是标准布局、解码走标量 stride-32 + 逐 k 整数除法
——与 oproj/down 优化前完全同构。permuted vec4 的收益机制（权重读取 4x 变宽
提高每 warp 在途字节 + 除法消除）对该类权重同样成立，且每 lane k 子集与
累加顺序不变的 bitwise 论证已在 oproj/down 落地中验证（ctest bitwise +
bad_bits=0）。融合 kernel（smallm_fused_transposed Li2/Li3）内循环与标量
smallm 逐行相同（已核对源码），同一置换语义直接适用。

## Proposal

将 permuted 布局推广到全部剩余 w8a16 权重（wq/wk/wv/w1/w3）：

1. loader：5 张权重改用 transpose_int8_permuted（wo/w2 已置换，即全量置换）。
2. M=1 逐投影 GEMV：transformer 调用点切到 w8a16_matmul_permuted（入口与
   kernel 已存在，已 bitwise 验证）。
3. 融合 kernel：新增 smallm_fused_permuted 变体（Li2/Li3），内层向量化解码
   与 smallm_permuted 相同；融合调度入口按同一 K%128/gs%128 规则 dispatch，
   非 conforming 回退走现有路径。
4. 验证链同前：kernel bitwise 测试（融合 permuted vs 融合标量 + M=1 路径）
   → ctest → FFI 交替 A/B B∈{1,2,4,8}。

收益预估（仅方向性，以实测为准）：B=1 qkv/gate/up GEMV 713us 与 B=8 融合
986us 均为权重流主导，参照 oproj/down 微基准 M=2/4 −23%/−46% 与 M=1 GEMV
已贴地板但 vec4 仍有 −23%（M=2 combo）的实测，预期 kernel 级 −15%~−30%。

## Alternatives considered

- lm head 优化：不立项。289-313us 已达纯读带宽地板的 1.06-1.15×。
- elementwise 小 kernel 合并（约 504us/step 固定）：候选但暂缓。单 kernel
  2-3.7us 而数据量仅 ~14KB（B=8），为延迟/占用率地板；graph 内真实占比
  小于 eager 口径，且 bias/rope/rmsnorm 合并涉及跨 kernel 数据依赖重排，
  收益证据不足。待 w8a16 推广闭环后再评估。
- dp4a/张量核重构 small-M 计算：放弃本轮。改变数值语义（int32 累加非
  bitwise），论证成本高、工程量大。
- 只做 M=1 推广不动融合 kernel：范围不完整——B∈{2,4,8} 融合路径仍消费
  同一 data_t，布局必须全路径统一，不可分割。

## Acceptance criteria

- 融合 permuted kernel 与 M=1 推广后 ctest 全量通过（含新增 bitwise 测试：
  融合 permuted vs 融合标量逐位一致，M∈{2,4,8}×生产形状）。
- FFI 交替 A/B 给出 B∈{1,2,4,8} 方向与幅度；负结果同样归档。

## Risks

- 融合 kernel 每 warp 跨 operand 寻址（flat_col→part 映射）与向量化交互可能
  增加寄存器压力；参照 v4/v7 负结果教训，若实测变差则保留标量融合路径
  仅推广 M=1。
- M∉{1,2,4,8} 逐行 fallback 消费 permuted data_t 走 m1_permuted（bitwise
  等价已证），prefill 大 M 走非转置路径不受影响。
