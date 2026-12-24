# 2026-12-24 RTX 5070 Ti：B=8 paged direct batch 默认 split-KV=5

> 本报告记录把 B=8 paged direct batch 默认 split 从4改为5：RTX 5070 Ti 为70 SM，
> B=8 有14个 q_head，split5 的 grid=14×5=70 blocks 正好一波；split4 只有56 blocks
> （14 SM 空闲），split6 为84 blocks 形成第二波。**结论只绑定 RTX 5070 Ti/sm_120、
> Qwen2.5-0.5B Q4_K_M、prompt448/960/1920 paged batch workload 与当前 nvcc 13.3。
> prompt448 eager attention -7.1%、total -1.02%；wall median -2.151%；长上下文
> prompt960/1920 wall median -2.283%/-1.780%。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，14 Q heads，2 KV heads） |
| baseline | `dc497b5`（paged batch QKV fusion 已落地；默认 split4） |
| fused | 本补丁工作树；仅改 B=8 batched direct 默认 split 4→5 与测试 |
| 原始数据 | `data/2026-12-24-batch8-splitkv5-default/` |
| 机器限制 | 不能锁频；wall 交替 base/fused 进程顺序，个别轮有正向离群 |

baseline binary 从 `dc497b5` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 123/123 device function normalized
instruction streams 与 baseline 完全一致（仅 host 默认选择改动）；测量 binary 与最终
build 123/123 一致。

## 2. 问题与方案

原默认 split4 来自 [split4 默认](./2026-12-24-rtx5070ti-batch8-splitkv4-default.md)
的 {2,4,8,16,32} sweep；未测非2次幂 split。当前 prompt448 eager CUPTI 复测：

- split3 attention 460.39 μs / total 1909.87 μs
- split4 attention 378.13 μs / total 1826.18 μs
- split5 attention **351.26 μs / total 1807.57 μs**
- split6 attention 472.24 μs / total 1921.84 μs
- split7 attention 452.18 μs / total 1897.84 μs

B=4 对照：split6 277.31 μs、split8 251.14 μs、split10 252.59 μs、split12 356.75 μs，
split8 仍最优，不改。

最终契约：`forwardPagedBatch` 在 env 未设置且命中 batched direct attention 布局
（use_direct、contiguous block tables/decode_len、same visible_blocks、
batch<=attn_partial_rows、batch==8）时默认 `split=5`；显式 `TLLM_ATTN_SPLITKV` 始终
覆盖（含非法值显式失败）；B=2/B=4、非 contiguous/非 batch fallback、legacy、
scalar/continuous 与 prefill 默认不变；不改任何 kernel/API/layout/workspace/节点数。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `FfiPagedDispatchTest.Batch8DefaultSplitKvMatchesExplicitSplit5` | 完整 C ABI 输出严格比较：B=8 默认与显式 split5 一致；B=4 默认仍与显式 split8 一致；覆盖 eager + graph replay |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 324**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + contiguous + fused append | **24/24 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 60 tests 覆盖 FfiPagedDispatch batch8、QkvFusedAppend、QkvEpilogue、ContiguousSplitKvDispatch、RMSNorm、W8A16MatMul；memcheck `0 errors`，racecheck `0 hazards` |
| 默认路由 eager CUPTI | B=8 attention 351.33 μs / total 1797.30 μs / kernels175，与显式 split5 方向一致；B=4 attention 251.69 μs / kernels174 |
| production wall checksum | 每个 variant 在所有轮次 checksum 稳定；split4 与 split5 非 bitwise 契约下 checksum 可不同（prompt1920 greedy canary 相同） |
| sm_120 SASS 对照 | baseline/final 123/123 device function normalized streams 全部一致（仅 host 默认改动）；测量 binary 与最终 build 123/123 一致 |

## 4. eager CUPTI device-time

`bench_ffi_paged_batch_attrib.cu`，真实 GGUF、strategy 1 paged KV、prompt448、4 warmup
后测8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`。默认路由（fused）：
B=8 attention 351.33 μs/step、total 1797.30 μs、kernels 175；B=4 attention
251.69 μs/step、total 1532.63 μs、kernels 174。与显式 split5 sweep 的 attention
351.26 μs 一致；split4 baseline attention 378.13 μs、total 1826.18 μs。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径；固定输入
token、4 warmup 后每进程测30 decode step。同一当前 binary 通过 wrapper 显式
`TLLM_ATTN_SPLITKV=4/5` 交替配对，负值表示 split5 更快。

### prompt448

6 轮 delta：`-6.359%, -2.625%, -0.021%, -1.676%, -2.655%, +4.993%`，median
**-2.151%**、mean -1.391%、5/6轮为负、range `-6.359%..+4.993%`。

### prompt960

4 轮 delta：`+3.251%, -4.190%, -1.734%, -2.831%`，median **-2.283%**、mean
-1.376%、3/4轮为负、range `-4.190%..+3.251%`。

### prompt1920

4 轮 delta：`-1.167%, -2.393%, -0.506%, -2.958%`，median **-1.780%**、mean
-1.756%、4/4轮为负、range `-2.958%..-0.506%`。

三组 prompt 方向一致；prompt448/960 各有正向离群，按噪声边界记录，不把 median 当
精确物理收益。

## 6. 实现取舍与边界

- **70 SM 波次对齐**：split5×14 qheads=70 blocks 正好每 SM 一块；split4 留14 SM 空闲，
  split6 形成第二波。该解释绑定当前 GPU SM 数与 Qwen q_head 数，不作为普遍因果证明。
- **仅改 B=8 默认**：B=2/B=4、paged scalar、非 contiguous/非 batch fallback、legacy、
  scalar/continuous 与 prefill 默认不变；显式 env 始终覆盖。
- **非 bitwise 契约**：split4 与 split5 都是 split>1，不承诺逐位相同；显式 `=1` 仍是
  逐位锚点；正确性由 oracle/容差/图测试与 C ABI 默认路由测试保证。
- **只绑定当前 GPU/模型/workload/nvcc 13.3**；不同 SM 数、q_head 数或模型几何下最优
  split 可能不同，不能外推。

## 7. 重访触发

- 若目标 GPU SM 数、q_head 数或 batch 改变，应重新 sweep 非2次幂 split；不能沿用5。
- 若实现按 visible 多 bucket graph 或 split-combine 结构变化，应重测最优 split。
- 若 B=4/B=2 成为主 workload，需单独 sweep；本次未改其默认。
- 若 production wall 需要更强闭合，应增加轮数/降低噪声；当前三组 prompt 方向一致。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-batch8-splitkv5-default/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`、
  `bench_wall_prompt960.cu`、`bench_wall_prompt1920.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- split sweep：`sweep-b{8,4}-s*.csv.gz` 与 `.out`
- default CUPTI：`paged-b{8,4}-s5default.csv.gz` 与 `.out`
- production wall：`paged-wall-b8-s5-vs-s4.jsonl`、`paged-wall-b8-p960-s5.jsonl`、
  `paged-wall-b8-p1920-s5.jsonl` 与对应 `*-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
