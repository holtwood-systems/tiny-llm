# 2026-12-24 RTX 5070 Ti：continuous KV decode 接入 split-KV attention

> 本报告记录 continuous `KVCacheManager` decode 从单遍 `attention_decode` 切换到既有
> split-KV partial+combine 路径的数值边界、CUDA Graph 语义与性能证据。**单模型、单硬件、
> 单量化变体快照；端到端数字只适用于文中 prompt 长度与生成长度，不外推为所有 workload
> 的固定加速比。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| 驱动 / CUDA | driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，14 Q heads，2 KV heads，head_dim 64） |
| baseline | `2f608d4` 源码快照（FFN residual epilogue 已落地；baseline 构建前核对过源码树与提交一致） |
| split8 | 本补丁工作树；continuous decode 默认 `TLLM_ATTN_SPLITKV` 未设置时走 split=8 |
| 原始数据与分析脚本 | `data/2026-12-24-contiguous-splitkv/` |

## 2. 行为与数值契约

continuous decode 现在与 paged direct 使用同一开关语义：

- `TLLM_ATTN_SPLITKV` 未设置：默认 split=8；
- 显式 `0` 或 `1`：回退旧单遍 `attention_decode`；
- 显式 `2..32`：使用对应 split；
- 非整数、带尾字符或超范围值显式报错，不静默回退；
- prefill（`num_tokens > 1` 或无 device decode length）不使用 split-KV。

split>1 会改变 fp32 online-softmax 归约顺序，因此**不承诺与旧单遍逐位相同**。
`num_splits=1` 继续作为重构逐位锚点；split>1 的正确性门禁是独立 oracle 容差、边界测试、
真实模型 greedy canary，而不是逐位相等。需要旧数值序列的调用方可显式设置
`TLLM_ATTN_SPLITKV=1`。

CUDA Graph 语义也随本补丁闭合：continuous `InferenceEngine` 捕获 graph 时记录
`TLLM_ATTN_SPLITKV` 的原始字符串；replay 前发现 env 变化会销毁旧 graph，先按当前 env
直接执行，再重新捕获。否则运行中从 split8 改回 split1、或注入非法值，会被旧 graph 的
固化 launch shape 静默吞掉。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| kernel 级 split-KV oracle / 边界 / graph 变长 replay | 沿用 `SplitKvTest.*`，完整 ctest 全绿 |
| continuous 层级默认路由 | `ContiguousSplitKvDispatchTest.DefaultUsesSplitKv8AndWritesPartials`：未设置与显式 `8` 逐位相同，partial 槽位确实被覆写 |
| continuous 显式回退 | `ZeroAndOneUseSinglePassAndDoNotTouchPartial`：`0/1` 逐位相同且 partial 工作区保持哨兵 |
| 非法 env | `InvalidSplitKvValueFailsLoudly`：`abc`、`8x`、`99`、`+4` 均显式失败 |
| prefill 不受影响 | `SplitKvDoesNotAffectPrefill`：split off/on prefill 输出逐位相同 |
| InferenceEngine graph env invalidation | `AttnSplitKvEnvChangeInvalidatesDecodeGraph`：capture 后 `1→8→unset` 各触发一次销毁重录，env 不变不重复销毁；运行中改成非法值也不会被 stale graph replay 吞掉 |
| 完整 `ctest`（含真实模型门控） | **299/299 passed, 0 failed**；仅既有 `SecondModelTest.LoadsAndGeneratesWithDistinctGQA` 因缺第二模型跳过（`ctest-output.txt`） |
| targeted `compute-sanitizer` memcheck | continuous dispatch 5/5 + num_splits=1 锚点、splitkv kernel oracle/graph/空段 3/3，均 `ERROR SUMMARY: 0 errors` |
| 真实模型 greedy canary | `TLLM_ATTN_SPLITKV=1` 与默认 split8 各生成 64 token，generated text 完全一致（`realmodel-generate-*.out`） |
| FFI strategy 2 fixed-input checksum | 两轮 20-step final checksum 四进程均为 `10143092167174866767` |

checksum/generated-text 相同只是 canary：它说明这批 greedy 输入没有出现非预期 token 发散，
不改变“split>1 不承诺逐位相同”的契约。

## 4. CUDA Graph attention 形状微基准

`bench_contig_attention_graph.cu` 为每个 visible length 捕获“24 次单层 attention”的
graph；24 次调用使用 24 个独立 layer cache 区域，event 计时后折算 μs/层。这不是完整模型，
只用于比较 attention launch/shape 本身。

| visible | 单遍 μs/层 | split4 | split8 | split16 | 单遍/split8 | 单遍/split16 |
|--------:|-----------:|-------:|-------:|--------:|------------:|-------------:|
| 32 | 5.470 | 4.099 | 4.715 | 5.974 | 1.160× | 0.916× |
| 64 | 6.643 | 4.184 | 4.698 | 5.641 | 1.414× | 1.178× |
| 128 | 10.985 | 5.038 | 5.146 | 5.964 | 2.134× | 1.842× |
| 256 | 20.861 | 6.743 | 6.056 | 6.408 | 3.444× | 3.256× |
| 448 | 36.545 | 9.497 | 7.473 | 7.084 | 4.891× | 5.159× |
| 512 | 41.496 | 10.410 | 7.774 | 7.343 | 5.338× | 5.651× |
| 1024 | 80.567 | 18.260 | 11.529 | 9.492 | 6.988× | 8.488× |
| 2048 | 161.962 | 35.320 | 20.719 | 14.296 | 7.817× | 11.330× |

这张表修正了旧 sweep 的方向性判断：在当前 K-vec8 代码和 CUDA Graph replay 口径下，
split8 从 visible=32 起就没有慢于单遍；但 split4 在短窗口更快，split16 在长窗口更快。
固定 split8 是折中，不是理论最优点。

## 5. 真实模型 FFI strategy 2 kernel 归因

continuous FFI harness 强制 `max_num_blocks=0`，B=1、prompt 448，4 warmup 后测 20 step。
FFI strategy 2 不走 CUDA Graph；CUPTI tracing 的 wall time 只作诊断，不作为生产 TPOT。

| round | 单遍 kernels/step | split8 kernels/step | 单遍 attention kernel μs/step | split8 attention kernel μs/step | attention ratio |
|------:|------------------:|--------------------:|------------------------------:|--------------------------------:|----------------:|
| 0 | 221 | 245 | 2090.417 | 334.911 | **6.242×** |
| 1 | 221 | 245 | 2109.850 | 333.501 | **6.326×** |

split8 attention 内部为 partial 约 274 μs/step + combine 约 60 μs/step。kernel 数从 221
增至 245（每层多了一个 combine kernel），但 attention device-time 算术和下降约
1.76–1.78 ms/step；total kernel duration 算术和两轮分别下降 **52.58% / 52.76%**。

该结果证明瓶颈机制被移除，但它是 eager+CUPTI 口径，不直接等于 production graph TPOT。

## 6. production `tiny_llm_bench` 配对测量

`measure_tinybench_paired.py` 每轮交替 base/split8 进程顺序，`--warmup 2 --iters 8`、
`max_tokens=64`，CUDA Graph 默认开启。baseline 与 split8 都是 Release 构建。

### 6.1 短 prompt

prompt=`你好`，tokenizer 报告 `prompt_tokens=1`；decode visible window 从约 2 增长到 65。

| round | base TPOT p50 | split8 TPOT p50 | delta |
|------:|--------------:|----------------:|------:|
| 0 | 1.685400 ms | 1.608580 ms | -4.56% |
| 1 | 1.729520 ms | 1.615560 ms | -6.59% |
| 2 | 1.711890 ms | 1.645980 ms | -3.85% |
| 3 | 1.698150 ms | 1.622620 ms | -4.45% |

median p50 delta **-4.50%**（四轮范围 -6.59%..-3.85%）。即使这个极短窗口 workload，
默认 split8 在本机实测也没有回归。

### 6.2 长 prompt

prompt 为重复英文文本，tokenizer 报告 `prompt_tokens=449`；decode visible window 约为 450–513。

| round | base TPOT p50 | split8 TPOT p50 | delta |
|------:|--------------:|----------------:|------:|
| 0 | 3.694890 ms | 1.807230 ms | -51.09% |
| 1 | 3.724800 ms | 1.843440 ms | -50.51% |
| 2 | 3.724010 ms | 1.816860 ms | -51.21% |
| 3 | 3.684880 ms | 1.783980 ms | -51.59% |

median p50 delta **-51.15%**（四轮范围 -51.59%..-50.51%）。这是本文最强的端到端证据，
仍只适用于该 prompt/window 范围。

### 6.3 split 值 sweep

同一个 split8 二进制通过 `TLLM_ATTN_SPLITKV` 覆盖测量，2 轮 alternating order，
`mean_of_means` 如下：

| workload | split1 | split4 | split8 | split16 |
|----------|-------:|-------:|-------:|--------:|
| 短 prompt（1 token + 64 decode） | 1.703 ms | 1.606 ms | **1.597 ms** | 1.622 ms |
| 长 prompt（449 tokens + 64 decode） | 3.777 ms | 1.992 ms | 1.827 ms | **1.766 ms** |

因此选择 split8 不是因为它是所有窗口的最优值，而是因为它在短窗口最接近最优、在长窗口
只落后 split16 约 3.4%，同时与 paged direct 既有默认保持一致。按 visible 自适应选择
split4/8/16 理论上有进一步收益，但需要处理 CUDA Graph launch shape 固定与 bucket 重录，
本文不把它混入本次默认切换。

## 7. 边界与重访触发

- split>1 不承诺与旧单遍 bitwise；显式 `TLLM_ATTN_SPLITKV=1` 是数值回退路径。
- 每层 attention 从 1 个 kernel 变成 partial+combine 两个 kernel，graph 节点数增加；
  本次收益来自并行度提升显著超过固定开销。
- 微基准没有覆盖 visible 1–16 的孤立 attention 段；短 prompt 结论来自完整模型 TPOT，
  不是对每个短 visible length 的独立承诺。
- split16 在 visible≥384 的孤立 attention 微基准和长 prompt TPOT 中更快；若长上下文成为
  主要 workload，或实现多 bucket graph / 单 kernel split-combine，应重访默认 split 值。
  **2026-12-24 更新**：单 kernel split-combine 已在
  [fused combine 证据](2026-12-24-rtx5070ti-splitkv-fused-combine.md) 中落地，后续 split
  值重访必须以 fused fan-in 为新 baseline。
- 本报告不声称 batch>1 continuous 收益；FFI strategy 2 归因使用 B=1，production bench
  也是单序列 InferenceEngine。
- 若未来 attention kernel 结构、K/V 向量宽度或 LM head/FFN 时间占比明显变化，必须用
  同一 harness 重测，不能沿用本报告的 split 值排序。
