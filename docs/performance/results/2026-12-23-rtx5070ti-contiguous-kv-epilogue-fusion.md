# 2026-12-23 RTX 5070 Ti：连续 KV QKV epilogue 融合（bias+RoPE+append）

> 本报告记录连续 `KVCacheManager` decode 路径的三 kernel epilogue 融合：数值契约、
> 正确性门禁、graph 段收益、真实模型 FFI kernel 归因，以及为什么本轮 `tiny_llm_bench`
> 只能作为噪声审计而不能作为稳定端到端结论。**单模型、单硬件、单量化变体快照；
> 不外推到其他 GPU、模型或 batch。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-23/24（跨午夜测量） |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，14 Q heads，2 KV heads，head_dim 64） |
| baseline | `cb20fd7`（paged epilogue 已落地；连续 KV epilogue 尚未融合） |
| fused | 本补丁工作树；除连续 epilogue 外与 baseline 相同 |
| 时钟 | 无法锁定；测量期存在邻居 GPU 负载，所有解释均区分同进程 tightly paired、跨进程配对与噪声审计 |
| 原始数据 | `data/2026-12-23-contiguous-kv-epilogue/` |

## 2. 数值契约与生产门控

连续 epilogue 与 paged 版本共用同一数值契约：

1. bias 加法先按 fp32 执行，再显式 round-trip 到 half，复现原
   `add_bias_qkv_inplace` 的内存往返舍入；
2. Q/K RoPE 两条对角线固定使用共享显式 helper：
   `fma(x1,cos,-(x2*sin))` 与 `fma(x1,sin,x2*cos)`；
3. V bias 后直接写连续 cache，不再先写回 `v_buf` 终值；
4. RoPE 位置与 append 写位置是两个独立 device int；当前 decode 中二者数值相同，
   但 kernel 契约不依赖该相等性。

生产门控只在三组 attention bias 齐全、`num_tokens == 1`、device RoPE/append 位置、
`decode_len` 齐全且 `head_dim` 为偶数时启用。prefill 直接消费连续 `k_buf/v_buf`，
缺 bias 模型和 host-position 路径全部保留原 bias → RoPE → `appendKV` 链。融合分支
仍显式调用 `validateAppendSpace` 与 `getCacheChecked`；CUDA Graph replay 前既有的
`decodeStep` 容量检查不变。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `QkvEpilogueTest.ContiguousDecodeMatchesBiasRopeAppendChainBitwise` | q、K cache、V cache 全量 bitwise bad_bits=0 |
| `TransformerTest.ContinuousFusedEpilogueRejectsCacheOverflow` | 融合分支在 append 容量耗尽时返回错误，不写越界 cache |
| 完整 `ctest` | **291/291 passed**（`ctest-output.txt`） |
| targeted `compute-sanitizer` memcheck | 2/2 passed，`ERROR SUMMARY: 0 errors`（`sanitizer-output.txt`） |
| 真实模型 `InferenceEngineTest.CudaGraphsGenerateMatchesNonGraph` | graph on/off greedy 逐 token 一致（`realmodel-graph-output.txt`） |
| FFI strategy 2 真实模型 decode checksum | base/fused 每步 checksum 相同；20-step final checksum 均为 `10143092167174866767` |

## 4. 24 层 CUDA Graph epilogue 段

`bench_contig_epilogue_prod.cu` 捕获 24 层 epilogue，event 计时、每次重放 20 次、
9 轮取 median。原链为 `add_bias_qkv_inplace + apply_rope_inplace + append_kv_at`，
新链为单个 `qkv_bias_rope_append_decode`：

| 口径 | 原三 kernel 链 | 融合单 kernel | ratio |
|------|---------------:|--------------:|------:|
| 24 层 graph replay median | 0.05345 ms | 0.02069 ms | **2.583×** |

折算节省 **32.76 μs/step**（约 1.37 μs/层）。边界：这只是 epilogue 段，不包含
GEMM、attention、FFN 或采样；q/k/v scratch 复用与生产 workspace 一致，但 cache 行
在同一 backing pool 中重复写，未建模生产层间 pool 偏移的完整 cache 效应。

## 5. 真实模型 FFI strategy 2 kernel 归因

`bench_ffi_contig_attrib.cu` 强制 `max_num_blocks=0`（连续 KV）、B=1、prompt 448、
4 个 warmup step 后测 20 step；base/fused 交替两轮。FFI strategy 2 本身不走 CUDA
Graph，因此这里的 wall 不作为生产 graph TPOT；CUPTI kernel 数与 kernel duration
用于验证真实权重下的 device-side 结构变化。表中 total kernel μs 是**同一 step 内所有
CUPTI kernel duration 的算术和**，不是墙钟，也不包含 launch gap。

| round | base kernels/step | fused kernels/step | base median total kernel μs | fused median total kernel μs | total delta |
|------:|------------------:|-------------------:|----------------------------:|-----------------------------:|------------:|
| 0 | 293 | 245 | 3472.074 | 3423.179 | -48.895 μs（-1.408%） |
| 1 | 293 | 245 | 3477.262 | 3426.021 | -51.242 μs（-1.474%） |

epilogue 子集（base 的三个 kernel vs fused 的单 kernel）：

| round | base epilogue μs/step | fused epilogue μs/step | ratio |
|------:|----------------------:|-----------------------:|------:|
| 0 | 96.224 | 37.132 | **2.591×** |
| 1 | 97.143 | 37.188 | **2.612×** |

所有进程、所有 step 的 kernel 数均为 **293→245**，正好减少 48 = 每层少 2 个
kernel × 24 层；融合 kernel 名称在 fused CSV 中出现，base 的 bias/RoPE/append 三个
kernel 消失。epilogue 节省约 59–60 μs/step 与 total kernel median 的 49–51 μs/step
差值不应过度解读为非 epilogue 回归：total 包含其他 kernel 的时钟/占用噪声，且两轮
独立采样的中位数并不按 kernel 对齐。原始分析见 `attrib-analysis.txt`；CSV gz 与 stdout 全部归档（stderr 均为空，未保留空文件）。

## 6. `tiny_llm_bench` 端到端测量：为何不定量宣称

本轮确实测量了 production `InferenceEngine`（连续 KV、CUDA Graph 开）的 base/fused
`tiny_llm_bench` TPOT，并做了 base/base 噪声对照：

| 数据组 | 配对 median delta（负=更快） | 范围 |
|--------|-----------------------------:|------|
| 64 tokens，首轮 4 rounds | +1.993% | -3.693% .. +10.869% |
| 256 tokens，4 rounds | -1.211% | -6.447% .. +6.145% |
| 64 tokens，复测 4 rounds | -3.952% | -20.623% .. +16.820% |
| base/base 噪声对照（平静窗口） | -0.172% | -0.279% .. +0.776% |

这些结果不能合并成一个诚实 TPOT 结论。base/base 对照只证明平静窗口内配对精度约
±0.8%；但同一个 base binary 在其他测量批次的 p50 从 2.164 ms 漂到 2.742 ms，
说明邻居负载/时钟噪声是时间变的，且幅度远大于本轮预期的约 1.5%–3% 收益。
复测组中 round2 与 round3 的反向极端值也紧随 base 自身漂移出现，不能解释为融合
机制突然改变。原始 JSONL 与汇总见 `tinybench-analysis.txt`。

因此本报告采用的最强端到端相关结论是：**真实模型连续路径 kernel 数稳定减少 48/step，
device kernel time 在 FFI eager 口径减少约 1.4%；production graph TPOT 未能在本机
噪声 floor 上得到稳定定量确认。** 这不是否定收益，而是测量能力不足；也不要把
`tiny_llm_bench` 的正负极端 round 当作回归或加速证据。

## 7. 边界与重访触发

- 连续 fused kernel 只覆盖 decode 单 token；prefill 必须保留原链，因为 prefill attention
  直接读连续 scratch。
- FFI strategy 2 归因是 eager 路径；CUDA Graph 形态由孤立 24 层 graph segment 与
  `InferenceEngine` graph/eager correctness 共同覆盖，尚无低噪声全 graph attribution。
- 连续 `KVCacheManager` 与 paged epilogue 的融合入口不同；不能把 paged 的 3.3% wall
  结果直接搬用到本路径。
- 没有运行时开关；base/fused 对比依赖两个二进制，回归回滚粒度是整批改动。
- 若未来机器可锁频、邻居负载消失，或出现可同时加载两个实现变体的 in-process harness，
  应重测 production `tiny_llm_bench` TPOT；若连续 cache 布局、append 位置语义或
  prefill scratch 契约变化，也必须重审该融合。
