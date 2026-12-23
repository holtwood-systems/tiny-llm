# Agent Note: 连续 KV decode epilogue 融合（bias+rope+append）

Status: implemented

## Problem

`InferenceEngine` 与 FFI strategy 2 的连续 `KVCacheManager` decode 在 qkv 投影后串行
三个小 kernel：`add_bias_qkv_inplace`、`apply_rope_inplace`、`append_kv_at`。
[2026-12-23-qkv-epilogue-fusion](2026-12-23-qkv-epilogue-fusion.md) 只覆盖分页 pool；
连续路径仍是 `tiny_llm_bench` 的主 scalar decode 路径，每层保留两个可消除的 CUDA Graph
节点。连续 cache 的 append 写位置来自 device int，若融合时绕过 KVCacheManager 的容量
与序列校验，graph replay 会在超长上下文下静默越界写。

## Decision

`kernels/qkv_epilogue.cu` 增加连续 cache 单 token decode 入口
`qkv_bias_rope_append_decode`。线程空间沿用 `[q pair][k pair][v element]`；q/k 线程
完整拥有 `(d,d+half_d)` 对角对，bias 加法显式 round-trip 到 half，再使用共享显式
RoPE contraction helper。q 写回 `q_buf`；K/V 终值由同一线程直接写入连续 cache 的
`*append_position` 行，不写回 `k_buf/v_buf` 终值。RoPE 位置与 append 写位置是两个
独立 device int；即使当前 decode 中数值相同，kernel 契约也不依赖该相等性。

生产路径只在三组 attention bias 齐全、device RoPE/append 位置齐全、`decode_len`
非空、`num_tokens == 1` 且 `head_dim` 为偶数时启用。prefill attention 仍直接消费
连续 scratch，因此 prefill、缺 bias 与 host-position 路径保留原 bias → RoPE →
`appendKV` 串行链。融合分支在 launch 前显式调用 `validateAppendSpace` 与
`getCacheChecked`，不绕过 KVCacheManager 的序列/容量边界；graph replay 前既有的
`decodeStep` 容量检查不变。

## Evidence

证据报告：`docs/performance/results/2026-12-23-rtx5070ti-contiguous-kv-epilogue-fusion.md`。
RTX 5070 Ti、Qwen2.5-0.5B Q4_K_M 上：连续 fused-vs-chain 单测的 q、K cache、V cache
全量 bitwise bad_bits=0；容量耗尽集成用例返回 overflow 且 sanitizer 0 errors；完整
`ctest` 291/291；真实模型 CUDA Graph on/off greedy 逐 token 一致。24 层 CUDA Graph
epilogue 段 0.05345→0.02069 ms（2.583×，节省 32.76 μs/step）。真实模型 FFI
strategy 2 eager decode 每 step kernel 数稳定 293→245（-48=2/层×24），逐 step 与
final checksum 一致；CUPTI median total kernel time 两轮分别减少 48.895/51.242 μs
（-1.408%/-1.474%），epilogue 子集 96.224/97.143→37.132/37.188 μs（2.591×/2.612×）。

`tiny_llm_bench` 现在确实会执行该 kernel，但本机邻居负载/时钟噪声使跨进程 TPOT
配对不能稳定分辨约 1.5%–3% 的预期收益：三组 base/fused 的 median delta 从
+1.993% 到 -3.952% 不等，base/base 平静窗口约 ±0.8%，而同一 base binary 跨批次自身
漂移最高超过 20%。因此本轮只声称 kernel 数、graph 段与 eager device-time 收益，
**不声称已稳定测得 production graph TPOT 改善**。

## Alternatives considered

- **复用 paged epilogue kernel 加“连续/paged”寻址模式** — 表面少一个入口；但分页
  版本需要 block table/越界语义和 batch stride，连续版本只需要线性 cache 行。把两套
  寻址塞进同一 kernel 会让最热门 decode kernel 携带无用分支与参数，且 bitwise 测试
  更难阅读，否决。
- **把 bias/RoPE 参数塞进 KVCacheManager::appendKV** — 可以不复制 cache 校验逻辑；
  但 KV cache 所有者将被迫理解 attention bias、RoPE cache 与 head 布局，职责方向错误，
  后续非 Qwen2 模型会污染通用接口，否决。
- **维持连续路径现状** — 不需要新增 kernel；但真实模型连续 decode 每层固定多两个
  kernel，CUPTI 与 graph 段均显示该边界不是零成本，否决。
- **等待低噪声端到端证据再落地** — 能避免任何“未证实 TPOT”争议；但数值逐位等价、
  kernel 数和 device-time 收益已经稳定，等待只会因为不可控邻居负载无限推迟一个
  结构性减工作改动。选择落地，同时在证据中明确 production graph TPOT 未闭合。

## Consequences

收益：满足门控的连续 decode 每层少两个 kernel 节点，K/V epilogue 终值不再经过
连续 scratch 写回；数值输出与原链逐位一致。代价：连续/paged 两个 epilogue 入口并存，
kernel 家族和回退矩阵扩大；没有运行时开关，回归回滚粒度是整批改动。连续路径的
production graph TPOT 证据仍是开放项，不能把本笔记中的 2.583× 段加速或 eager
device-time -1.4% 外推为稳定端到端百分比。

重访触发：机器可锁频或邻居负载消失后重测 `tiny_llm_bench`；出现 in-process
base/fused harness；prefill 也要消除该链；连续 cache 布局、append 位置语义或
KVCacheManager 校验边界变化。与
[2026-12-23-qkv-epilogue-fusion](2026-12-23-qkv-epilogue-fusion.md)
互链：两者共享 bias round-trip 与 RoPE contraction 契约，但写回目标分别是无分页
连续 cache 与分页 pool。
