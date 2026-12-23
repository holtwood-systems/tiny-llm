# Agent Note: sm_120 重审 batch small-M 多列 input 复用

Status: rejected — sm_120 冷权重 CUDA Graph 复测仍显示列阻塞退化

## Problem

gate/up + SiLU epilogue 落地后，RTX 5070 Ti B=8 paged batch decode 的剩余 GEMV 时间集中在
非融合 small-M 投影：eager CUPTI 归因中 down residual 约 1105 μs/step、o projection 约
230 μs/step、QKV 约 290 μs/step。尤其 down projection（K=4864→N=896）每层约 46 μs，
明显大于 gate/up+SiLU 融合后的约 24 μs/层。

这些 kernel 仍是一个 warp 负责一个输出列。M=8 时同一 input lane 值在每个列 warp 中重复读取；
如果让同一 warp 负责多个输出列，就可以在不改变任一输出的 lane-k 子集、累加顺序或 warp 树
归约的情况下复用 input，并让多条独立权重流同时处于在途状态。

问题是该方向已有强负证据：
[small-M 输入寄存器预载](../../rejected/feature/2026-11-29-smallm-input-register-preload.md)
在 RTX 4090 上否决过每 warp 多列复用 input；[oproj/down small-M 列内置换向量化](../../implemented/feature/2026-11-29-oproj-down-smallm-efficiency.md)
也记录 v7/v8 列阻塞“全面更差”。但 gate/up + SiLU 的同 warp 双矩阵结果说明，sm_120 上
“多权重流 + input 复用”在 batch small-M 中可能反转：M=8 isolated dual 相对 chain 约 1.512×。
自然矩阵配对与人为列阻塞不完全相同，因此不能直接外推；需要用同一冷权重 CUDA Graph 口径
在 sm_120 上重审，而不是凭直觉实施。

## Proposal

先做测量驱动的 scoped 重审，不直接改生产 kernel：

1. 在 RTX 5070 Ti/sm_120 上重新编译并运行既有
   `bench_smallm_decomp2.cu`，重点比较 bitwise 候选 `v6_permvec4`（现行生产形态）与
   `v8_permvec4c2`（每 warp 2 列）在 down-only、oproj-only、oproj+down combo 的冷权重
   CUDA Graph 表现；同时记录 v7/v8 是否仍满足 bad_bits=0。
2. 只有当 v8 在 M=8 down/combo 中稳定且幅度有实际意义时，才实现生产 scoped 变体：
   优先限定 M=8 fast permuted small-M down/o projection，保留 M=1/2/4 与其他形状原路径；
    bitwise、fallback、graph 与真实模型 checksum 门禁口径与 gate/up epilogue 相同。
3. 若 v8 仍退化或只在孤立口径为正，则不实施；把 sm_120 反证写回笔记并关闭该方向。
4. 不把 dp4a、split-K 或 tensor core 混入本提案：它们改变数值或工程范围，需独立立项。

## Evidence

RTX 5070 Ti/sm_120 复测使用既有 `bench_smallm_decomp2.cu`（源文件仍在
`docs/performance/results/data/2026-11-30-smallm-oproj-down-decomp/`），编译为 sm_120；完整
stdout 归档在 `docs/performance/results/data/2026-12-24-smallm-column-reuse-sm120/decomp2_result.csv`。
v7/v8 对所有验证形状仍 bad_bits=0，因此失败不是数值问题，而是性能形态问题。

关键 median（per-kernel μs）：

- down M=8：现行 v6_permvec4 33.936，v8_permvec4c2 44.206（慢约 30%）；标量列阻塞 v7 71.482。
- oproj+down combo M=8：v6 20.782，v8 26.423（慢约 27%）；v7 42.159。
- M=2/M=4 的 v8 也分别比 v6 慢约 5%–9%，没有任何一个 M 或形状支持生产 dispatch。

这复现并加强了 RTX 4090 的旧负证据：即使 sm_120 上 gate/up 同 warp 双矩阵配对为正，人为把
同一矩阵两个相邻列塞进一个 warp 仍不成立。可能差异在于 gate/up pairing 合并的是两个本来就
独立的矩阵/输出空间并保持总列覆盖形态，而列阻塞直接减半单矩阵 warp 并行度并提高寄存器压力；
本提案不进一步推测因果，只冻结实证结论。

同一 harness 仍显示非 bitwise v5_vec4w 在 down M=8 为 25.126 μs，显著快于 v6 的 33.936 μs。
这说明剩余 headroom 更可能来自 input 连续向量读取/布局，而不是多列复用；该线索另立提案，
不能用来复活本列阻塞方案。

## Alternatives considered

- **直接按 gate/up dual 经验实现每 warp 2 列** — 最强理由是同 warp 双矩阵已在 sm_120
  M=8 上大胜；但 RTX 4090 对人为列阻塞有明确负证据，且减少 warp 数可能降低并行度，
  所以必须先重测。
- **输入打包/置换后向量读取** — 可减少 input scalar load 指令；但需要跨 kernel 布局契约或
  每层额外 pack kernel，复杂度和回归半径大于先测列复用，暂缓。
- **更宽的跨 128-group 权重向量布局** — 可能进一步减少权重 load 指令；但会改变 loader/layout
  契约并影响全部消费方，必须先证明列复用不是更简单收益，暂缓。
- **shared memory 预载 input** — 可降低全局重复读取；但 down K=4864、M=8 输入约 78KB，
  会显著牺牲 occupancy，且 input 已在 L1/L2 中高度复用，暂缓。
- **split-K 或 tensor core** — 可能提高并行度/计算密度；但改变归约顺序或数值契约，工程与
  论证成本高，不属于本次 bitwise 重审。
- **维持现状** — 最安全；但 B=8 归因显示 down projection 已成为最大单段，若 sm_120 条件
  确实反转会错过明显收益。

## Acceptance criteria

- 原型 harness 中 v7/v8 对所有测试形状/M 仍 bad_bits=0；若 bitwise 不成立直接否决。
- 冷权重 CUDA Graph down-only 与 oproj+down combo 在 M=8 给出逐轮稳定结果；不接受热 cache
  单形状或单次中位数作为依据。
- 只有当 v8 相对现行 v6 在 sm_120 上有清晰、可复现收益时才进入生产实现；否则本提案转
  rejected，并记录与 RTX 4090 负证据是否一致。
- 若实施：M∈{1,2,4,8} 回归矩阵、非 conforming fallback、完整 ctest、targeted sanitizer、
  真实模型 checksum 与 B=8 production graph wall 全部闭合；性能报告分离微基准、CUPTI 归因
  与生产路径 wall。

## Risks

- v8 减少 warp 数并增加寄存器压力，可能在 sm_120 上仍退化；这正是先测原型的原因。
- down 与 oproj 的 N/K 比例不同，dispatch 可能需要形状门控；不能用单一形状结果推广。
- 即使 kernel 微基准为正，CUDA Graph 内相邻节点调度也可能吞掉收益；必须补真实模型归因
  与 production wall。
