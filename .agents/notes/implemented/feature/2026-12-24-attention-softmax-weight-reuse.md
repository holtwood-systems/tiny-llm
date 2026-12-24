# Agent Note: attention online-softmax 权重复用

Status: implemented

## Problem

decode 与 prefill 的 online-softmax tile 循环先为每个 score 计算一次
`__expf(scores[i] - m_new)` 来求 `sum_tile`，随后在 V 累加内层循环又对同一个
`(score, m_new)` 重新计算同一个指数。对 `head_dim=64` 的生产形状，V 累加阶段会按
head_dim 条线程重复计算同一组 tile 权重；这是纯冗余计算。但是否值得消除冗余取决于
kernel 并行度：split-KV partial 已用更多 block 隐藏访存与指令延迟，额外 shared store
未必免费。

## Decision

采用**条件化**复用：

- 单遍 decode（`decode_online_softmax_range<..., kFinalize=true>`）在求 sum 时把
  fp32 weight 写回 `scores[i]`，V 累加复用该值；
- prefill 做同样复用；
- split-KV partial（`kFinalize=false`）保留原样重算，不写回 `scores`。

该改动不改变 tile 顺序、max/sum 归约顺序、online rescale、split 边界、final normalize
或 launch 形状。fixed-input 跨版本 probe 证明复用第一次 `__expf` 的结果与原两次计算
在 CUDA 13.3/sm_120 输出 bitwise 一致；不能把该 probe 外推成所有未来 CUDA 版本的
数学库契约，因此保留本仓回归门禁。

split partial 不改成复用是测量结果：无条件复用在 visible=448/512 的 split8 CUDA Graph
微基准中出现约 +1% 到 +5% paired 退化。条件化后
`attention_decode_splitkv_kernel` 的 SASS section 与 baseline 完全相同，默认 split8
production decode 路径不应因本项发生 kernel 内性能变化。

## Alternatives considered

- **保持现状** — 实现最简单；但单遍 decode 和 prefill 的重复 transcendental 是实测
  成本，且 bitwise probe 已证明可零数值代价消除，否决。
- **所有 decode 路径无条件复用** — 源代码最简单，单遍收益更大；但 split partial 的
  额外 shared store 在生产 split8 关键窗口有实测退化，否决。
- **把权重放到额外 shared buffer** — 不覆写 `scores`，语义更直观；但 `scores` 在
  max/sum 后不再被其他用途需要，额外 buffer 增加 shared memory 占用而没有任何数值收益，
  否决。
- **重排 V 累加为线程-owned token** — 可自然持有 weight，但会改变 output ownership、
  访问模式并可能引入跨线程归约，工程半径远超本次复用，否决。
- **同时重写 combine kernel 的 exp 复用/广播** — combine 固定开销值得独立评估；但其
  每 head 只处理 `num_splits` 个权重，且主要成本更像 kernel/访存延迟，不混入本次。

## Consequences

收益：显式 `TLLM_ATTN_SPLITKV=1` rollback、legacy/direct 单遍路径与 prefill 消除重复
指数计算。RTX 5070 Ti CUDA Graph attention 微基准中，单遍 decode 在 visible 32–2048
约 1.09–1.24×；prefill attention 在 seq≥128 约 1.01–1.04×。数值输出 bitwise 不变。

代价与边界：源码在共享 decode 循环中增加一个 `kFinalize` 编译期分支；默认 split8
decode 不是收益对象，production TPOT/TTFT 未做也不应做端到端声明。`scores[i]` 被覆写
后，kernel 内部调试时不能再从 shared memory 观察原始 logits；外部契约不变。

重访触发：如果 split partial 的瓶颈从延迟隐藏转为 compute 受限、shared-memory 成本结构
变化，或 combine/partial 被重写为单 kernel，应重测“split 也复用”；不要凭本项单遍收益
直接推广。

后续内层负证据（均真实模型退化并回退）：shared-Q `uint4` 读取、split partial 权重
寄存器+shfl 广播、V-loop `#pragma unroll 4`、q_smem 存 float；见
[shared-Q](../../rejected/feature/2026-12-24-attention-qk-vector-q-smem.md)、
[shfl broadcast](../../rejected/feature/2026-12-24-attention-shfl-weight-broadcast.md)、
[V-loop unroll](../../rejected/feature/2026-12-24-attention-vloop-unroll.md)、
[q_smem float](../../rejected/feature/2026-12-24-attention-q-smem-float.md)。

## Verification

- fixed-input 跨版本 probe：连续 decode 单遍与 split1/4/8/16、paged decode 单遍与
  split1/8、prefill seq=131，baseline/reuse 输出 249088 bytes sha256 均为
  `2ec25afff07826356ee46784efcb7160661a0653bacb0c722dca0a022149ea02`。
- `attention_decode_splitkv_kernel` baseline/conditional SASS section sha256 均为
  `900ab9a0c0b4094eef22bc719215220ba56d337e75c50a1052fd63113fea49b2`。
- targeted attention/splitkv/paged tests 52/52；完整 `ctest` 299/299；targeted
  compute-sanitizer memcheck 0 errors；真实模型 CUDA Graph on/off greedy 生成文本一致。
- 性能原始数据、probe/harness 源码与汇总归档在
  `docs/performance/results/2026-12-24-rtx5070ti-attention-weight-reuse.md` 与
  `docs/performance/results/data/2026-12-24-attention-weight-reuse/`。
