# 2026-12-24 RTX 5070 Ti：paged row-wise split-KV 并行 Step4 与 batch 逐位契约修复

> 本报告记录把 `15170d5` 已落地的 paged batch split-KV Step4 双组并行扩展到
> row-wise/scalar paged split-KV kernel，并把 batch-vs-rowwise 同 split 逐位回归
> 加强到大 visible。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、
> FFI strategy 1 paged scalar-row decode、prompt448/960 workload 与当前 nvcc 13.3。
> prompt960 attention -30.2%、total -6.36%，production CUDA Graph wall median -5.589%。
> continuous 与 paged batch kernel SASS 不变。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，14 Q heads，2 KV heads） |
| baseline | `15170d5`（paged batch parallel Step4 已落地） |
| final | 本补丁工作树；仅 row-wise paged split-KV kernel 改为同一 parallel Step4 实例化 |
| 原始数据 | `data/2026-12-24-paged-rowwise-parallel-step4/` |
| 机器限制 | 不能锁频；wall 交替 base/final 进程顺序，个别轮有正向离群 |

baseline binary 从 `15170d5` 的 `git archive` 快照独立编译；final 测量 binary 来自当前
工作树。`sass-baseline-vs-final.txt` 显示 123 个 device function 全部存在，且仅
`attention_decode_paged_splitkv_kernel<false/true>` 两个 row-wise instantiation 变化；
continuous、paged batch、projection、sampling 等其他 121/123 保持 normalized SASS 一致。
测量 binary 与最终重建 binary 123/123 normalized streams 一致。

## 2. 问题与方案

`15170d5` 只在 paged batch split-KV kernel 中启用 Step4 双组并行。该 kernel 与逐行
paged split-KV kernel 有“同 split 逐位一致”的回归契约，但 batch 并行后 row-wise 仍走旧
Step4；当 tile 达到 `tile_size>=64` 门控时，两者的 fp32 累加顺序不再相同。原回归
`BatchedPagedSplitKvMatchesRowwiseKernels` 的最大 visible 只有 23，低于门控，无法覆盖
这个分歧。

最终契约：

1. `attention_decode_paged_splitkv_kernel<false/true>` 与 batch kernel 一样实例化
   `decode_online_softmax_range<PagedRows, false, true>`，并传入自己的 shared tail
   `partial_hi` 与 `num_splits`。
2. row-wise kernel 的 dynamic shared memory 增加 `head_dim * sizeof(float)`；head_dim=64
   时为 256 B。batch kernel 原有 shared tail 与 continuous kernel 布局不变。
3. 当 `head_dim==64 && nthreads==128 && num_splits>1 && tile_size>=64` 时，两组64线程
   各处理 tile 一半 token，再按 batch 既有算法合并；split1、小 tile、其他 kernel 保持
   原路径。
4. `SplitKvBatchTest.BatchedPagedSplitKvMatchesRowwiseKernels` 的 row-visible 改为
   `{0, 7, 263}`，block table 长度改为40块；split4 下 visible263 的 chunk 为66，激活
   parallel Step4，同时保留空行、小行与非法中间块 zero-row 覆盖。

split>1 本来就不是跨实现的 bitwise 契约；本补丁改变的是 row-wise split>1 的 fp32 累加
顺序，使 row-wise 与 batch 在同一 split 下恢复逐位一致。`num_splits==1` 仍走原代码路径，
保持单遍逐位锚点。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `SplitKvTest.*:SplitKvBatchTest.*:PagedDispatchTest.*:ContiguousSplitKvDispatchTest.*` | **35/35 passed**（`focused-splitkv.txt`） |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 324**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + split/contiguous + fused append + gateup | **54/54 passed**（`targeted-ffi-graph-tests.txt`） |
| `compute-sanitizer` memcheck | 89 tests passed，`ERROR SUMMARY: 0 errors` |
| `compute-sanitizer` racecheck | 89 tests passed，`0 hazards displayed` |
| batch-vs-rowwise bitwise | 强化后 visible263 激活 parallel Step4，`ref/batch/dual-write` 输出仍逐位一致 |
| sm_120 SASS 对照 | 仅2个 row-wise paged split-KV instantiation 变化；其余121/123保持 |
| measured-vs-final provenance | 123/123 normalized streams 一致 |
| clang-format 18.1.8 | touched files 无相对 HEAD 的格式回归（`attention.cu` 11→11，test 23→23） |

## 4. eager CUPTI device-time

`bench_ffi_paged_scalar_attrib.cu`，真实 GGUF、FFI strategy 1 paged KV、B=1 scalar-row
decode、4 warmup 后测8 step；显式 `TLLM_FFI_CUDA_GRAPHS=0`。每个 variant/prompt 跑4个
独立进程，表中值是“逐进程 step median 的 median”。

| prompt | 段 | baseline `15170d5` | final | delta |
|-------:|----|-------------------:|------:|------:|
| 448 | attention row-wise splitkv | 211.50 μs/step | 200.43 μs/step | **-11.07 μs（-5.23%）** |
| 448 | total kernel duration 算术和 | 1417.34 μs | 1403.44 μs | **-13.90 μs（-0.98%）** |
| 960 | attention row-wise splitkv | 315.43 μs/step | 220.15 μs/step | **-95.28 μs（-30.21%）** |
| 960 | total | 1521.62 μs | 1424.82 μs | **-96.80 μs（-6.36%）** |

kernel 数保持 `197 → 197`。固定输入 canary 的 final checksum 在两个 variant 中相同
（`16350965996342904643`）；这只说明该 workload 的采样 canary 未翻转，不是 split>1
数值逐位不变的声明。

prompt448 的 default split8 chunk 约57，低于 `tile_size>=64` 门控，parallel 分支不执行；
其稳定 `-5.23%` attention 变化是 row-wise kernel SASS codegen/layout 变化的副作用，不作为
parallel Step4 机制收益解释。prompt960 chunk 约120，parallel 分支实际执行，是主要性能证据。

## 5. production CUDA Graph wall

`bench_ffi_paged_scalar_wall.cu` 保留 FFI strategy 1 scalar-row 默认 CUDA Graph decode
路径；固定输入 token、4 warmup、30 steps/process；`measure_paged_scalar_wall_paired.py`
交替 base/final 进程顺序；负值表示 final 更快。prompt960、B=1、6轮：

delta：`+0.455%, -7.389%, -7.232%, -6.062%, -5.115%, -5.033%`，median
**-5.589%**、mean -5.063%、5/6轮为负、range `-7.389%..+0.455%`。所有进程固定输入
canary final checksum 相同（`14165295067729331612`）。第一轮正向小幅离群，后续五轮
均明显为负；wall 方向与 eager device-time 一致。

## 6. 实现取舍与边界

- **修契约优先**：本补丁首先消除 batch-vs-rowwise 在大 visible 下的实现分叉；row-wise
  性能提升是同一机制的直接结果。
- **不改 continuous**：continuous split-KV 仍实例化 `kParallelStep4=false`，SASS 与
  baseline 完全一致；避免已观察到的 continuous codegen 退化。
- **不改 batch kernel**：batch parallel Step4 已在 `15170d5` 落地；本补丁只让 row-wise
  使用同一实例化，batch SASS 保持不变。
- **shared 代价**：row-wise dynamic shared 增加 head_dim floats（head_dim64 为256 B）；
  当前 occupancy 未因此成为瓶颈，但这属于固定成本。
- **数值边界**：split>1 的 fp32 累加顺序相对 baseline 改变；split1 不改变。split>1
  正确性仍由独立 oracle 容差、split1 bitwise anchor、batch-vs-rowwise 同 split bitwise
  与端到端测试共同覆盖。
- **prompt448 副作用**：未进入 parallel 分支时仍有稳定 eager 改善；报告不把该部分归因于
  并行机制，也不把它作为主要立项依据。

## 7. 重访触发

- 若 row-wise 与 batch kernel 的 Step4 任一结构改变，必须同步另一侧，或显式放弃并记录
  同 split bitwise 契约。
- 若 `head_dim`、block size 或 `ATTEND_TILE` 改变，现有 `head_dim==64 && nthreads==128 &&
  tile_size>=64` 映射需重新设计并重测。
- 若 paged scalar decode 默认 split 改变，prompt448 是否进入 parallel 路径会变化；需要用
  新 workload 重新测量。
- 若 shared memory 成为 occupancy 瓶颈，可重访 `partial_hi` 放置或只为 fused/non-fused
  入口条件分配。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-paged-rowwise-parallel-step4/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_scalar_attrib.cu`、`bench_ffi_paged_scalar_wall.cu`
- paired runner/analyzer：`measure_paged_scalar_wall_paired.py`、`analyze_wall.py`
- eager CUPTI：`scalar-b1-p{448,960}-{base15170,finalrow}[-r{1,2,3}].csv.gz` 与 `.out`；
  重复汇总 `cupti-repeat-summary.txt`
- production wall：`scalar-wall-b1-p960.jsonl`、`scalar-wall-b1-p960-analysis.txt`、
  `scalar-wall-p960-runner.log`
- correctness/测试日志：`focused-splitkv.txt`、`ctest-output.txt`、
  `targeted-ffi-graph-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`、`resource-baseline.txt`、`resource-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
