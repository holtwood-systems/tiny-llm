# Agent Note: continuous KV decode 接入 split-KV attention

Status: implemented

## Problem

`InferenceEngine` 与 FFI strategy 2 的连续 `KVCacheManager` decode 原先走单遍
`attention_decode`：每层只有 `num_q_heads=14` 个 block，长上下文并行度不足。RTX 5070 Ti
FFI strategy 2 归因中 attention 约 2.09–2.11 ms/step，占 3.37 ms kernel-time 算术和的
约 62%。同一仓内 continuous split-KV kernel、combine kernel 与
`LayerWorkspace::attn_partial` 已存在，并已在 paged direct 默认路径生产使用，但
continuous 入口没有接线。

## Decision

continuous decode 接入既有 `attention_decode_splitkv`。`TLLM_ATTN_SPLITKV` 未设置时默认
split=8；显式 `0/1` 回退旧单遍；显式 `2..32` 使用对应 split；非法取值显式报错。prefill
不使用该开关。 **2026-12-24 后续更新**：env 未设置时，continuous decode 按 host
visible_len=`position+1` 选择 `>=384 ? 16 : 8`；显式 env 仍覆盖，短窗口仍为8，详见
[continuous split-KV visible threshold](./2026-12-24-continuous-splitkv-visible-threshold.md)。选择固定 8 而不是 4 或 16 是折中：当前 RTX 5070 Ti 完整模型 sweep 中，
短 prompt（1 token + 64 decode）split8 mean-of-means 1.597 ms，略优于 split4 的
1.606 ms 与 split16 的 1.622 ms；长 prompt（449 tokens + 64 decode）split8 为
1.827 ms，落后 split16 的 1.766 ms 约 3.4%，但显著优于 split4 的 1.992 ms。它与
[paged direct split8 默认](2026-11-29-direct-splitkv8-defaults.md)保持同一数值语义。

split>1 改变 fp32 归约顺序，不承诺与旧单遍逐位相同；`num_splits=1` 仍是逐位锚点，
split>1 由独立 oracle、边界测试和真实模型 greedy canary 分层验证。需要旧数值序列的
调用方显式设置 `TLLM_ATTN_SPLITKV=1`。

`InferenceEngine` CUDA Graph 捕获时记录 `TLLM_ATTN_SPLITKV` 原始字符串；replay 前发现
env 变化则销毁旧 graph，先按当前 env 直接执行再重录。测试诊断计数
`debugDecodeGraphInvalidationsForTesting()` 只用于验证销毁重录确实发生。

## Alternatives considered

- **保持 continuous 单遍** — 数值契约最保守、kernel 数最少；但当前真实模型归因显示
  attention 是最大瓶颈，长 prompt production TPOT 约 3.8 ms，而 split8 约 1.8 ms，继续
  保持单遍放弃决定性收益，否决。
- **默认 split=4** — 短窗口 isolated attention 更快；但长 prompt 完整模型 mean TPOT
  1.992 ms，落后于 split8 的 1.827 ms，否决。
- **默认 split=16** — visible≥384 的 isolated attention 与长 prompt TPOT 最优；但短
  prompt 比 split8 慢，且 split8 长 prompt 只落后约 3.4%，选择更平衡的 8。
- **按 visible 动态选择 split** — 理论最优；但 CUDA Graph 会固化 launch grid，必须引入
  bucket invalidation/多 graph 生命周期。它是后续优化，不混入本次默认切换。
- **只做显式 opt-in、不翻默认** — 短窗零风险；但普通用户和 benchmark 得不到约一半的
  长 prompt TPOT 收益，不能解决主瓶颈，否决。
- **重写 GQA-packed 或 warp-per-token attention** — 前者已有负收益记录，后者改变每
  token 归约顺序且工程半径更大；本方案复用已生产 kernel，不重开。

## Consequences

收益：continuous 与 paged direct 默认使用同一 split 归约语义；FFI strategy 2 eager
CUPTI 口径 attention device-time 算术和从约 2.09–2.11 ms/step 降至 0.333–0.335
ms/step（约 6.24–6.33×）；production CUDA Graph bench 在 prompt449+decode64  workload
中 TPOT median 从约 3.68–3.72 ms 降至 1.78–1.84 ms（四轮 median delta -51.15%），
prompt1+decode64 短 workload 也下降 3.85–6.59%。

代价：每层 attention 从 1 个 kernel 变为 partial+combine 两个 kernel，真实模型每 step
kernel 数从 221 增至 245；split>1 不承诺与旧单遍 bitwise；graph 需要承担 env
invalidation 责任。固定 split8 不是各 visible length 的理论最优点：isolated attention
段中 split4 更偏短窗、split16 更偏长窗。

重访触发：长上下文成为主要 workload、实现多 bucket graph 或单 kernel split-combine、
attention kernel/K/V 向量结构变化，或 batch continuous 成为生产路径时，应重新测量默认
split 值。

## Verification

- `ContiguousSplitKvDispatchTest.*` 5/5：默认等价显式 split8 且 partial 真写入；`0/1`
  不碰 partial 且逐位相同；非法 env 显式失败；数值差异小于 2e-3；prefill 不受影响。
- `InferenceEngineTest.AttnSplitKvEnvChangeInvalidatesDecodeGraph`：同一 engine 中
  `1→8→unset` 各触发一次 graph 销毁重录，env 不变不重复销毁；运行中改成非法值
  也会先销毁旧 graph 并显式失败，恢复默认后可重新捕获。
- 完整 `ctest`（含真实模型门控）299/299 passed，0 failed；仅既有第二模型测试缺模型跳过。
- targeted compute-sanitizer memcheck：continuous dispatch、num_splits=1 锚点、oracle、
  graph 变长 replay 与空段用例均 0 errors。
- 真实模型 greedy canary：`TLLM_ATTN_SPLITKV=1` 与默认 split8 生成 64 token 的文本一致；
  FFI fixed-input 20-step checksum 两轮四进程一致。这些是 canary，不改变 split>1 的
  非 bitwise 契约。
- 性能证据与原始数据归档在
  `docs/performance/results/2026-12-24-rtx5070ti-contiguous-splitkv.md` 与
  `docs/performance/results/data/2026-12-24-contiguous-splitkv/`。
