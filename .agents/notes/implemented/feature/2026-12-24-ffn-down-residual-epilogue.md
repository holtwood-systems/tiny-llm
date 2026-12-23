# Agent Note: FFN down projection residual epilogue 融合

Status: implemented

## Problem

decode 每层 FFN 末尾原本执行两个小 kernel：
`w8a16_matmul_permuted(ffn_gate, w2) -> ffn_output` 与
`add_inplace(hidden_states, ffn_output)`。`add_inplace` 只有 hidden_dim=896 个元素，
主要成本是 kernel 边界；24 层后形成固定开销。该 residual add 可以在层内闭合，
不需要跨 layer API 重排。

## Decision

`kernels/w8a16_matmul.cu` 新增显式 residual epilogue 入口
`w8a16_matmul_permuted_residual`。fast permuted small-M kernel 完成输出元素的原有
fp32 归约后，先按原 matmul 契约 round 到 half，再按 `add_inplace` 的操作数顺序执行
fp32 加法并 round 写回 `hidden_states`。每个输出元素仍由 warp-per-output-column
的 lane0 完整拥有，不改变 lane-k 子集、归约顺序或数学输出。

仅在 M∈{1,2,4,8}、K%128==0、group_size%128==0、转置/置换权重指针齐全且未启用
reference 诊断时启用；prefill、大 batch、非 conforming layout 或缺指针时回退原
`w8a16_matmul_permuted + add_inplace`。`TransformerLayer` 内部拆出
`feedForwardPreDown/feedForwardDown`，新增 `feedForwardResidual` 集中封装该选择；
公开 FFI/InferenceEngine API 不变。fused 成功时不写 `ffn_output` 终值。

## Evidence

证据报告：`docs/performance/results/2026-12-24-rtx5070ti-ffn-residual-epilogue.md`。
RTX 5070 Ti、Qwen2.5-0.5B Q4_K_M 上：M=1/2/4/8、生产 down 形状及尾形的
fused-vs-chain 全量 bitwise 一致；非 conforming 输入拒绝并回退；完整 `ctest`
293/293；targeted sanitizer 0 errors；真实模型 CUDA Graph on/off greedy 逐 token
一致；FFI strategy 2 逐 step 与 final checksum 一致。24 层 CUDA Graph down+residual
段 0.15159→0.13927 ms（1.088×，节省 12.32 μs/step，约 0.51 μs/层）。真实模型
FFI eager kernel 数稳定 245→221/step（-24=1/层×24）；按执行顺序分离 attention/down
两类 m1 kernel 后，base 的 down+add 子链 261.274/261.395 μs/step，fused residual
235.123/234.430 μs/step（约 1.111×/1.115×，稳定节省 26.2–27.0 μs/step）。CUPTI
step 内 total kernel duration 算术和两轮分别 -0.287%/-0.828%，方向一致但处于既有
噪声 floor 量级，**不声称 production graph TPOT 已稳定改善**。

## Alternatives considered

- **做跨层 FFN add + 下一层 attention RMSNorm** — 理论上也能消除 kernel；但需要让
  上一层知道下一层 norm 权重、跳过下一层入口 norm，并改变 final norm/layer loop
  契约。复杂度和回归半径明显大于层内 GEMV residual epilogue，继续推迟。
- **保持独立 `add_inplace`** — 实现最简单且数值契约现成；但每层固定多一个
  kernel 节点，24 层后仍是可消除边界，否决。
- **把 residual 参数塞进通用 matmul 输出** — 可以避免新增专用入口；但通用 GEMM
  API 会隐藏“输出即隐藏态就地更新”的副作用，也容易误用于 tiled/reference 路径，
  否决。
- **同批融合 gate/up 后的 SiLU-mul** — 也能再少一个 kernel；但它要求同一 warp
  同时归约 gate/up 两列或引入配对调度，性能取舍与 bitwise 证据独立。未混入本批，
  后续单独评估。

## Consequences

收益：满足门控的 decode 每层少一个 kernel 节点，并省掉 `ffn_output` 终值的一次
写回/读取；数值输出与原链逐位一致。代价：W8A16 kernel 家族增加一个专用变体，
`ffn_output` 在 fused decode 中不再持有 down projection 终值，调试者不能依赖该
scratch；收益小于当前 production TPOT 噪声 floor，单独作为端到端性能声明不成立。

重访触发：实现 gate/up+SiLU-mul 或跨层 add+RMSNorm 后整体复测 FFN 小 kernel 链；
W8A16 fast permuted 布局、small-M 归约结构或 `add_inplace` 舍入契约变化；出现
in-process base/fused harness 或可锁频环境后重测端到端收益。
