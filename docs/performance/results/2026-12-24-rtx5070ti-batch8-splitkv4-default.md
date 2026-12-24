# 2026-12-24 RTX 5070 Ti：batch-8 paged decode 默认 split-KV=4

> 本报告记录只改 paged batch decode 默认 split-KV 配置、不改任何 attention kernel 的
> 优化：`TLLM_ATTN_SPLITKV` 未设置且实际走 batched fused split-KV 的 B=8 路径默认从
> split8 改为 split4；B=2/B=4、scalar、continuous、legacy 与显式 env 路径不变。
> **结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定合成 paged batch workload
> 与当前 nvcc 13.3 生成代码。B=8 eager CUPTI total -2.26%；production wall 合并 10 轮
> median -2.650%、mean -2.625%、7/10 轮为负；B=4 对照不变。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `08ea2c1`（small-M split-M2 occupancy 已落地） |
| fused | 本补丁工作树；只改 `forwardPagedBatch` 的 B=8 默认 split 值与 FFI 默认路由测试 |
| 原始数据 | `data/2026-12-24-batch8-splitkv4-default/` |
| 机器限制 | 不能锁频；production wall 交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `08ea2c1` 的 `git archive` 快照独立编译；fused 测量 binary 来自当前
工作树。本补丁没有任何 device kernel 改动：`sass-baseline-vs-final.txt` 在归一化
anonymous-namespace hash 后显示 baseline 与最终 build 的 **117/117** device function
normalized instruction stream 全部一致；`sass-wall-measured-vs-final.txt` /
`sass-attrib-measured-vs-final.txt` 显示测量 binary 与最终 post-format build 的
**117/117** streams 全部一致。因此性能差异只来自默认 split 配置与 host dispatch。

## 2. 问题与方案边界

`08ea2c1` 后 B=8 paged batch attention 约 425 μs/step，是剩余第二大段。默认 split8
来自 `2026-11-29-direct-splitkv8-defaults` 与 `2026-12-24-contiguous-splitkv-default`
两份决策笔记，其证据是 RTX 4090 全 shape 与 RTX 5070 Ti continuous B=1 的平衡；但 B=8 已有
8×14=112 个 qhead，split4 已提供 448 blocks / 1792 warps，split8 的额外 blocks 可能只
增加 partial/combine/atomic 固定成本。

真实模型 RTX 5070 Ti、Qwen2.5-0.5B Q4_K_M、prompt448、eager CUPTI（通过显式
`TLLM_ATTN_SPLITKV` 覆盖）测得：

| batch | split2 attention | split4 attention | split8 attention | split16 | split32 |
|------:|-----------------:|-----------------:|-----------------:|--------:|--------:|
| B=8 | 544.117 μs | **381.322 μs** | 424.973 μs | 570.911 μs | 861.310 μs |
| B=4 | 511.216 μs | 319.064 μs | **251.703 μs** | — | — |
| B=2 | 501.286 μs | 295.211 μs | **231.507 μs** | — | — |

对应 total device-time 算术和：B=8 split4 1901.924 μs vs split8 1948.934 μs；B=4
split4 1655.130 vs split8 1591.407；B=2 split4 1668.527 vs split8 1603.104。因此不能
全局改 split4，只能按 batch 选择。

最终契约：

1. `forwardPagedBatch` 中，当 `TLLM_ATTN_SPLITKV` 未设置、`use_direct` 为真、
   `batch==8` 且满足 contiguous block table/decode_len、same visible_blocks、
   `batch<=attn_partial_rows`（即实际会走 batched fused split-KV）时，默认
   `num_splits=4`。
2. B=2/B=4、非 contiguous/非 batch attention fallback、legacy 路径、scalar
   `forwardPaged`、continuous `forward` 与 prefill 保持原默认（direct 8 或 legacy 1）。
3. 显式 `TLLM_ATTN_SPLITKV` 始终覆盖默认；非法值仍显式失败；FFI graph env
   invalidation 语义不变。不改任何 kernel、API、layout 或 kernel 节点数。
4. split>1 仍是非 bitwise 归约契约，显式 `TLLM_ATTN_SPLITKV=1` 仍是逐位锚点；本补丁
   只改变 B=8 默认选中哪一个 split 值。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `FfiPagedDispatchTest.Batch8DefaultSplitKvMatchesExplicitSplit4` | B=8 默认 C ABI 输出与显式 split4 严格一致；B=4 默认输出与显式 split8 严格一致；两次运行均覆盖 eager + graph replay |
| 既有 split/env 路由测试 | `TLLM_ATTN_SPLITKV=1` 逐位锚点、显式 split 覆盖、非法值失败、graph env invalidation 保持通过 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 321**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **13/13 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 7 tests 覆盖新增 B=8 默认路由与既有 lane/pair/helper 路径；memcheck `0 errors`，racecheck `0 hazards` |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS 对照 | baseline 与最终 build 117/117 device streams normalized SASS 完全一致；测量 binary 与最终 build 117/117 一致 |

## 4. 真实模型 eager CUPTI device-time 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`。表中为 step median；
完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline（默认 split8） | fused（默认 split4） | delta |
|----|------------------------:|---------------------:|------:|
| attention batch splitkv | 425.198 μs/step | 379.471 μs/step | **-45.728 μs** |
| gate/up laneinput epilogue | 447.821 μs/step | 447.446 μs/step | -0.375 μs |
| LM head laneinput + pack | 329.404 μs/step | 329.659 μs/step | +0.254 μs |
| down pairinput splitM2 | 295.869 μs/step | 295.761 μs/step | -0.108 μs |
| oproj splitM2 | 105.056 μs/step | 105.615 μs/step | +0.559 μs |
| step kernel duration 算术和 | 1947.082 μs | 1903.052 μs | **-44.030 μs（-2.26%）** |

kernel 数保持 **199 → 199/step**；除 attention 外各段 ±0.1–1.0 μs 变化不作因果声明。
attention 段加速约 **1.121×**（425.198/379.471）。

### B=4（对照）

B=4 不命中 B=8 默认，仍使用 split8：attention `252.008 → 251.135 μs/step`，total
`1592.625 → 1590.809 μs`（-0.11%，噪声），kernel 数保持 **198 → 198/step**。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 fused 更快。

### B=8

正式测量分两批：main 6 轮与 extra 4 轮，合并 10 轮。逐轮 delta：

`-3.765%, -2.343%, +0.451%, +0.926%, -5.831%, -1.163%, -2.957%, -6.901%, -5.147%, +0.482%`

合并统计：**median -2.650%、mean -2.625%、7/10 轮为负**、range
`-6.901%..+0.926%`。main 6 轮单独 median -1.753%、mean -1.954%、4/6 负；extra 4 轮
median -4.052%、mean -3.631%、3/4 负。单轮幅值受本机时钟/系统噪声影响，不能把 mean
当精确物理收益；但方向与 eager CUPTI -2.26% 一致。

### B=4（对照）

B=4 6 轮 delta：`-0.267%, -0.362%, +0.428%, -0.391%, -8.561%, +0.583%`，median
-0.314%、mean -1.428%、4/6 轮为负；其中一轮 -8.561% 是明显系统噪声离群。eager
device-time 仅 -0.11%，且 B=4 默认未改，因此不把该 wall 偏移解释成收益，只作为对照。

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。

### 长上下文探索对照

在 `08ea2c1` binary 上直接比较默认 split8 与 `TLLM_ATTN_SPLITKV=4` 的 production
wall，用 prompt 长度扩展上下文（修改 harness 常量并重编译）：

| prompt | rounds | median delta | 负轮数 | range |
|-------:|-------:|-------------:|-------:|-------|
| 448 | 6 | -2.265% | 5/6 | -5.378%..+0.620% |
| 960 | 4 | -2.100% | 3/4 | -5.049%..+1.215% |
| 1920 | 4 | -2.234% | 4/4 | -5.358%..-0.944% |

这些探索样本较少、噪声较大，只支持“B=8 split4 在短/中/较长窗口未出现方向反转”，
不能替代正式 10 轮 prompt448 证据，也不能外推到远超 prompt1920 的上下文。

## 6. 实现取舍与边界

- **只按 batch 选默认，不改全局默认。** B=4/B=2 的 attention 在 split4 下明显退化
  （约 251/231 μs 变 319/295 μs），全局改 split4 不可接受。
- **不改 kernel/协议。** 复用现有 split-KV partial/combine/fused-combine 与 env 覆盖，
  没有新增 graph 节点、workspace 或数值路径。
- **不按 visible 动态选 split。** visible 在 device 内存且 CUDA Graph 固定 grid；
  多 graph bucket/动态 kernel 分支会显著扩大生命周期契约。当前 B=8 split4 在
  prompt448/960/1920 未反转，暂不需要。
- **显式 env 优先。** 用户仍可用 `TLLM_ATTN_SPLITKV=8` 或 `=1` 覆盖；非法值仍显式失败。
- **split>1 非 bitwise。** B=8 默认从 split8 变 split4 会改变 fp32 归约顺序；本 workload
  fixed-input checksum 恰好一致，但不能把“checksum 一致”外推成所有输入 bitwise。
- **收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12/门控与当前编译器生成
  代码；不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。**

## 7. 重访触发

- 若 visible 远超 prompt1920、batch 规模改变、或 attention kernel/同步协议重写，必须
  重新 sweep split 值；可能需要按 visible/regime 的多 graph bucket。
- 若 GPU 换代或 warp scheduler/SM 数变化，B=8 默认 split4 的最优性需要重测。
- 若未来引入按 visible 动态选择 split 或自适应 split，必须同时处理 CUDA Graph
  capture/replay 与 env invalidation 契约。
- 若继续优化 attention，下一步应转向 kernel 内结构（如 GQA 共享/归约/加载）而不是
  重复默认 split 扫描；GQA-packed 已有负证据，不能无新设计直接复活。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-batch8-splitkv4-default/analysis-output.txt`、
  `split-sweep-summary.txt`
- split sweep 原始数据：`attrib-b{2,4,8}-s*.csv.gz` 与对应 `.out`
- 长上下文探索：`bench_wall_prompt{960,1920}.cu`、`measure_wall_split.py`、
  `wall-b8-s4-vs-s8.jsonl`、`wall-b8-p{960,1920}-s4-vs-s8.jsonl`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner 与分析脚本：`measure_paged_batch_wall_paired.py`、`analyze_split4.py`、
  `analyze_wall.py`、`compare_sass_normalized.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz` 与对应 `.out`
- production wall：`paged-batch-wall-b8.jsonl`、`paged-batch-wall-b8-extra.jsonl`、
  `paged-batch-wall-b4.jsonl`、`wall-b{4,8}-analysis.txt`、
  `wall-b8-combined-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-wall-measured-vs-final.txt`、
  `sass-attrib-measured-vs-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
