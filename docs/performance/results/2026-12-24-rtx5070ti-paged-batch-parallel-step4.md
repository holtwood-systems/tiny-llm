# 2026-12-24 RTX 5070 Ti：paged batch split-KV Step4 双组并行

> 本报告记录只在 paged batch split-KV kernel 中启用 Step4 双组并行：当
> `head_dim=64/block128/num_splits>1/tile_size>=64` 时，两组64线程各处理 tile 一半
> token，经 batch kernel 自有 shared `partial_hi[64]` 合并。**结论只绑定 RTX 5070 Ti/
> sm_120、Qwen2.5-0.5B Q4_K_M、prompt448/960 paged batch workload 与当前 nvcc 13.3。
> B=8 attention -11.6%、total -2.20%；B=4 total -0.98%；prompt960 B=8 wall
> median -5.582%；continuous B1 保持原 SASS/性能。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，14 Q heads，2 KV heads） |
| baseline | `4818ca9`（split5 默认、paged QKV fusion、gateup M4 block2 已落地） |
| fused | 本补丁工作树；仅 paged batch split-KV kernel 实例化 parallel Step4 |
| 原始数据 | `data/2026-12-24-paged-batch-parallel-step4/` |
| 机器限制 | 不能锁频；wall 交替 base/fused 进程顺序，个别轮有正向离群 |

baseline binary 从 `4818ca9` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 123 个 device function 中仅3个
`attention_decode_paged_splitkv_batch_kernel` instantiation 变化，其余120/120全部保持；
测量 binary 与最终 build 123/123 normalized streams 一致。

## 2. 问题与方案

paged B=8 split5 的 chunk/tile_size=90；原 Step4 在 head_dim=64、block128 时只有前64
线程工作，后64线程空闲，每个 d 线程顺序扫描90个 token 并重算 exp。split>1 已是
非 bitwise 契约；`num_splits==1` 必须保持与单遍逐位一致。

最终契约：

1. `decode_online_softmax_range` 增加模板参数 `kParallelStep4=false` 与可选
   `partial_hi/num_splits` 参数；只有 paged batch split-KV kernel 实例化
   `kParallelStep4=true`，其他 paged/continuous kernel 保持原模板实例与原 shared layout。
2. 当 `head_dim==64 && nthreads==128 && num_splits>1 && tile_size>=64`：
   - `tid<64` 处理 token [0, mid)，`tid>=64` 处理 [mid, tile_size)，mid=(tile_size+1)/2；
   - 两组按 token 升序、同 `__expf(scores[i]-m_new)` 与 V 累加；
   - 第二组写 batch kernel 自有 shared tail `partial_hi[64]`，`__syncthreads()` 后第一组
     合并并更新 `out_acc`。
3. 小 tile、split1、其他 kernel 走原 Step4；`partial_hi` 只增加 batch kernel 的 shared
   size（head_dim floats），不改变全局 AttentionSmemLayout。

探索过的门控/实现：
- 最初在共享 helper 中用 runtime 分支全局开启，continuous kernel 即使不进入分支也因
  codegen/shared layout 变化退化约2%；改为模板只在 batch kernel 实例化后恢复。
- 对 tile28 continuous 全局开启退化，tile56 neutral，tile90 B8 大幅受益；因此
  `tile_size>=64` 门控。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `SplitKvTest.*:SplitKvBatchTest.*:PagedDispatchTest.*:ContiguousSplitKvDispatchTest.*` | **35/35 passed**：split1 逐位锚点、oracle 容差、fused-vs-nonfused 同 split bitwise、legacy-vs-direct 同 split bitwise、graph replay、prefill 不受影响 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 324**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + split/contiguous + fused append + gateup | **54/54 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 89 tests 覆盖 SplitKv、PagedDispatch、ContiguousSplitKvDispatch、QkvFusedAppend、QkvEpilogue、RMSNorm、W8A16MatMul、batch8 default；memcheck `0 errors`，racecheck `0 hazards` |
| paged batch eager CUPTI checksum | B=8 `8792930445340837763`、B=4 `13142179804937469307`，base/fused 各自一致 |
| paged batch graph wall checksum | 每个 variant 轮次间稳定；split>1 非 bitwise 下 base/fused checksum 可不同（B8 prompt448 不同，B4 相同） |
| sm_120 SASS 对照 | 仅3个 paged batch kernel instantiation 变化，其余120/120保持；测量 binary 与最终 build 123/123一致 |

## 4. eager CUPTI device-time

`bench_ffi_paged_batch_attrib.cu`，真实 GGUF、strategy 1 paged KV、prompt448、4 warmup
后测8 decode step；显式 `TLLM_FFI_CUDA_GRAPHS=0`。

| batch | 段 | baseline `4818ca9` | fused | delta |
|------:|----|-------------------:|------:|------:|
| B=8 | attention batch splitkv | 351.33 μs/step | 310.59 μs/step | **-40.74 μs（-11.6%）** |
| B=8 | total kernel duration 算术和 | 1797.30 μs | 1757.78 μs | **-39.52 μs（-2.20%）** |
| B=4 | attention batch splitkv | 251.92 μs/step | 241.80 μs/step | **-10.12 μs（-4.0%）** |
| B=4 | total | 1522.85 μs | 1507.92 μs | **-14.93 μs（-0.98%）** |

kernel 数保持 B=8 175→175、B=4 174→174；checksum 各自一致。continuous B1 对照
（同型 attention 但不启用 parallel）：attention 180.09→181.15 μs、total
1346.49→1350.31 μs，均为噪声，continuous SASS 与 baseline 完全一致。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径；固定输入
token、4 warmup、30 steps/process；`measure_paged_batch_wall_paired.py` 交替 base/fused
顺序；负值表示 fused 更快。

### B=8 prompt448

6 轮 delta：`-1.397%, -1.137%, +5.160%, -2.123%, -2.192%, -2.339%`，median
**-1.760%**、mean -0.671%、5/6轮为负、range `-2.339%..+5.160%`。

### B=4 prompt448

4 轮 delta：`+0.794%, -3.645%, +1.260%, -1.431%`，median **-0.319%**、mean
-0.756%、2/4轮为负、range `-3.645%..+1.260%`。B4 wall 噪声大于约1% device 收益，
不把 median 当精确物理收益。

### B=8 prompt960

4 轮 delta：`-5.946%, -3.468%, -7.822%, -5.218%`，median **-5.582%**、mean
-5.614%、4/4轮为负、range `-7.822%..-3.468%`。长上下文 chunk 更大，parallel Step4
收益更明显。

## 6. 实现取舍与边界

- **只在 batch kernel 实例化**：其他 kernel SASS/性能保持 baseline；避免 continuous
  codegen 退化。
- **tile_size>=64 门控**：tile28 continuous 退化、tile56 neutral、tile90 B8 受益；
  长上下文 tiles128 全部启用。
- **partial_hi 放 batch kernel shared tail**：不改全局 AttentionSmemLayout，不改变其他
  kernel shared 偏移。
- **split>1 非 bitwise**：两组 partial 合并改变 fp32 顺序；split1 仍走原路径并保持与
  单遍逐位相同。只绑定 paged batch kernel head_dim64/block128；continuous/paged scalar/
  其他 head_dim/prefill 不变。
- **只绑定当前 GPU/模型/workload 与 nvcc 13.3**；不同 head_dim/block/tile/GPU 可能
  需要不同门控或实现。

## 7. 重访触发

- 若 head_dim 变为32/128 或 block size 改变，parallel 映射/门控需重新设计；当前只覆盖
  head_dim64/block128。
- 若 continuous 出现大 tile 且需要并行，可为其单独实例化模板并测量，但不能复用本次
  paged 证据直接开启。
- 若 tile threshold64 在其它 workload 下不是最优点，应重新 sweep；split>1 数值需
  继续由 oracle/容差门禁覆盖。
- 若 attention kernel 结构或 GPU SM 数变化，需重测。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-paged-batch-parallel-step4/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`、
  `bench_wall_prompt960.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- CUPTI：`paged-b{8,4}-{s5default,gateupb2scoped,parstep4c}.csv.gz` 与 `.out`；
  continuous 对照 `contig-b1-{fusedqkv,parstep4c}.csv.gz` 与 `.out`
- production wall：`paged-wall-b8-parstep4.jsonl`、`paged-wall-b4-parstep4.jsonl`、
  `paged-wall-b8-p960-parstep4.jsonl` 与对应 `*-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `splitkv-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
