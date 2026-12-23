# 2026-12-23 RTX 5070 Ti：QKV epilogue 融合落地（bias+RoPE+paged scatter）

> Qwen2 paged decode 每层 `add_bias_qkv_inplace → apply_rope_inplace →
> paged_scatter_blocks_kv` 三个小 kernel 合并为一个 epilogue kernel。本文记录
> bitwise 契约闭合方式、生产门控、kernel 数归因、graph 段与真实模型 decode
> 配对测量。**单模型、单硬件、单量化变体快照；机器无法锁频且存在邻居 GPU
> 负载，所有性能数字只按同轮配对解释。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-23 |
| GPU | NVIDIA GeForce RTX 5070 Ti（16303 MiB），compute capability 12.0 |
| 驱动 / CUDA | 616.56 / driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，inter 4864） |
| 基线 | master `3bd4cc9`（M=1 融合投影已启用）；对照二进制由同一 HEAD 的 clean copy 构建 |
| 被测改动 | 工作树中的 QKV epilogue 融合实现 |
| 邻居负载 | 测量期间 `nvidia-smi` 常见 GPU util 约 25–30%；无法锁频（无权限） |
| 原始数据 | `data/2026-12-23-qkv-epilogue-fusion/`（探针源码、段输出、CUPTI CSV、配对 JSONL） |

## 2. 数值契约：为什么可以做到逐位一致

原串行链的舍入序列不是“fp32 一直算到最后”：

1. bias 加法在 fp32 中求值后先写回 half，发生一次 half 舍入；
2. RoPE 再读回 half、转 fp32 旋转；
3. sm120 上现行 RoPE kernel 的两条对角线实际等价于
   `fma(x1, cos, -(x2 * sin))` 与 `fma(x1, sin, x2 * cos)`。

融合 kernel 用 `add_bias_rounded_to_half` 显式保留第 1 步的 half round-trip；
`kernels/rope.cuh` 的 `detail::rope_rotate_first/second` 用
`__fmaf_rn/__fmul_rn` 显式固定第 3 步 contraction 顺序，独立 RoPE kernel 与
融合 kernel 共用同一 helper。显式化只固定既有 sm120 输出，不改变基线数值：
当前实现与 HEAD 版本在 179200 个 Q/K 元素上的比较为 `bad_bits=0`
（`rope-baseline-check.txt`）。

早前探针的稀疏 1-ULP 差异由两层问题组成：参考链 K 分支索引 bug 先污染
pool；修正后剩余差异来自编译器在不同 kernel 上下文中选择不同 FFMA 合并
顺序。两者都不是融合设计本身的数值分叉。

## 3. 生产集成范围

`kernels/qkv_epilogue.cu` 提供两个入口：

- `qkv_bias_rope_scatter`：scalar/paged decode；q 的 bias+RoPE 写回 `q_buf`，
  K/V 终值由同一线程直接写入分页 pool，不再经过 `k_buf/v_buf` 的最终结果往返；
- `qkv_bias_rope_scatter_batch`：batch decode；一行一个 token，`positions[row]`
  同时驱动 RoPE 与 scatter，连续 block table 一次处理全 batch。

生产路径只在语义完全可保持时启用：

- scalar：`wq/wk/wv_bias` 全部存在、`rope_pos` 与 device scatter 位置齐全、
  `num_tokens == 1`、`head_dim` 为偶数；
- batch：三组 bias 全部存在、block table 连续、`head_dim` 为偶数。

prefill、缺 bias 模型、host 位置路径与非连续 block table 仍走原
bias → RoPE → scatter 串行链。非法 block id 跳过 K/V 写入的语义与旧 scatter
一致。

## 4. 正确性证据

| 证据 | 结果 |
|------|------|
| `QkvEpilogueTest.ScalarMatchesBiasRopeScatterChainBitwise` | q / pool_k / pool_v 全量逐位一致 |
| `QkvEpilogueTest.BatchMatchesBiasRopeScatterChainBitwise` | batch q / pool_k / pool_v 全量逐位一致 |
| FFI paged dispatch 合成 fixture | 补上 Qwen2 attention bias，避免测试静默只覆盖回退链 |
| 真模型 `FFITest.PagedKVStrategyMatchesContiguous` | paged 与 contiguous 逐 token 一致 |
| `FfiPagedDispatchTest.ScalarDecodeGraphMatchesEagerAcrossBlockGrowth`（带 bias 合成 fixture） | CUDA graph 与 eager 逐 token/logprob 一致，覆盖跨块增长 |
| `compute-sanitizer` 跑 QkvEpilogueTest | 0 errors |
| 完整 `ctest` | 289/289 通过 |
| CUPTI harness 逐 step checksum | base 与 fused 每步均为 `4952952250420670809` |
| CUPTI harness 50-step final checksum | base 与 fused 均为 `13648583023351909372` |

## 5. graph 段测量（机制证据，不是端到端承诺）

`bench_qkv_epilogue_prod.cu` 捕获 24 层 epilogue 段为 CUDA graph，CUDA event
计时，每个数据点为重放 20 次均值，9 轮取中位数。activation buffer 按生产
decode 方式跨层复用：

| 24 层段 | median |
|---------|--------|
| 原三 kernel 链 | 0.05960 ms |
| 融合单 kernel | 0.02694 ms |
| 段加速比 | **2.212×** |
| 折算节省 | 32.66 μs/step，约 1.36 μs/层 |

该段测量只含 epilogue，不包含 GEMV、attention、采样与 host 逻辑；它证明
kernel 边界确实被消除，但不能单独外推端到端百分比。逐轮输出见
`segment-output.txt`。

## 6. 真实模型 CUPTI 归因与 decode step wall

`bench_ffi_kernel_attrib.cu` 使用真实 GGUF、B=1、prompt 448、CUDA Graph 开；
每进程 4 个 warmup step 后测量 50 个 decode step。基线/融合二进制按
`base→fused`、`fused→base` 交替跑 4 轮。稀有 6–7 ms outlier 是邻居负载/
抢占噪声，表内使用每进程 50-step median。

| round | base median (ms/step) | fused median (ms/step) | base→fused |
|-------|----------------------:|-----------------------:|-----------:|
| 0 | 1.682075 | 1.621676 | **-3.591%** |
| 1 | 1.658104 | 1.610724 | **-2.857%** |
| 2 | 1.678486 | 1.606932 | **-4.263%** |
| 3 | 1.668621 | 1.618313 | **-3.015%** |

汇总：round delta median **-3.303%**（mean -3.432%，范围 -2.857% 至 -4.263%）。
每 step kernel 数在所有进程、所有 step 均为 **317 → 269**，正好减少
48 = 2 个被消除的 epilogue kernel × 24 层。逐 step checksum 与 final checksum
完全一致。原始汇总见 `paired-attrib-output.jsonl`，kernel activity CSV 为
`attrib_{base,fused}_r*.csv.gz`（SHA256 登记在 `data/SHA256SUMS`）。

孤立段的 32.66 μs 节省相对于 1.67 ms baseline 约为 2.0%，低于表中 3.3% 的
实测 median。两者测量对象不同：段测试在暖 buffer、无相邻 GEMV/attention 节点
的干净 graph 中重放；完整 decode graph 的节点调度、依赖空隙与邻居负载会改变
每个 kernel 边界的实际代价。本文不把差额继续归因到某一机制，只报告该环境下
的配对实测，并把 2.0% 视为孤立段给出的保守量级参考。

## 7. 为什么不用 `tiny_llm_bench` 做本改动的端到端证据

`tiny_llm_bench` 走 `InferenceEngine` 的连续 `KVCacheManager` 路径：
`TransformerLayer::attention` 在 RoPE 后调用 `appendKV` 写连续 cache，不经过
`attentionPaged` / paged scatter。因此该二进制即使包含本批代码，也不会执行
`qkv_bias_rope_scatter`；对它做 base/fused 对比只能测到二进制布局、时钟与邻居
噪声，不能作为本优化的正负证据。本文不使用该口径。

这也限定了收益范围：本次优化面向 FFI paged decode（scalar 与 batch），不是
`InferenceEngine` 的连续 KV decode。若要把同类融合扩展到连续 cache，需要另写
bias+RoPE+appendKV kernel，并重新证明 bitwise 与端到端收益。

> 后续更新（2026-12-24）：连续 KV 版本已在
> [2026-12-23-rtx5070ti-contiguous-kv-epilogue-fusion](2026-12-23-rtx5070ti-contiguous-kv-epilogue-fusion.md)
> 落地。本节描述的是 paged 提交当时的适用范围；不要把 paged 的 3.3% wall 结果
> 与连续路径的独立证据混用。

## 8. 边界与重访触发

- 收益绑定 Qwen2.5-0.5B 的几何（24 层、head_dim 64、kv heads 2）与 sm120；
  hidden/head 数更大的模型中 epilogue 占比会变化。
- prefill 路径不变；只有满足第 3 节门控的 FFI paged decode 使用融合 kernel。
- `InferenceEngine` 连续 KV 路径不变（见第 7 节）。
- 显式 RoPE contraction 在 sm120 上与旧二进制逐位一致；其他架构若原本由
  编译器选择了另一种合并顺序，独立 RoPE kernel 相对旧版本可能有 1-ULP 差异。
  这是为了得到跨 kernel 可审计的单一舍入契约。
- 融合 kernel 没有运行时开关；若后续发现回归，回滚粒度是本批改动。
- 不能锁频且存在邻居 GPU 负载。若机器空闲或未来支持锁频，应重测第 6 节
  FFI paged decode 口径；当前最可信的数字是 50-step median 的配对结果。
- 下一步同族候选是跨层 `add_rmsnorm` 边界合并。它不应在没有同等 bitwise
  与 graph 证据的情况下直接叠加进本结论。
