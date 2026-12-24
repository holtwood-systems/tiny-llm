# 2026-12-24 RTX 5070 Ti：non-dual RMSNorm warp-group output 映射

> 本报告记录把 `rmsnorm_kernel`、`rmsnorm_inplace_kernel` 与
> `add_rmsnorm_inplace_kernel` 的 output 阶段在 `hidden_dim%128==0` 时改为
> warp-group 128-element 映射 + `#pragma unroll` 4 元素处理，保持 sum-of-squares、
> residual update、warp 归约与 normalize/round 表达式不变。**结论只绑定 RTX 5070 Ti/
> sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 workload 与当前 nvcc 13.3 生成代码。
> continuous B=1 RMSNorm 段 -15.1%、total -1.77%；continuous B=8 RMSNorm -14.9%、
> total -1.98%；paged B=8/B=4 基本不变（其 fast path 使用 dual-write kernels）。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `ba88ddc`（QKV paged + continuous append 2D grid 已落地） |
| fused | 本补丁工作树；只改三个 non-dual RMSNorm kernel 的 output 阶段 |
| 原始数据 | `data/2026-12-24-rmsnorm-nondual-warp-group-output/` |
| 机器限制 | 不能锁频；continuous FFI wall 交替 base/fused 进程顺序，B=1 host 开销大、噪声高 |

baseline binary 从 `ba88ddc` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 120 个 device function 中只有
`rmsnorm_kernel`（440→688 static lines）、`rmsnorm_inplace_kernel`（424→672）、
`add_rmsnorm_inplace_kernel`（504→752）发生预期变化，其余 117/117 全部保持；
`sass-measured-vs-final.txt` 显示测量 binary 与最终 build 120/120 normalized
instruction streams 一致。

## 2. 问题与方案

continuous B=1（FFI strategy 2）eager CUPTI 分解中，24 层 `rmsnorm` +
`add_rmsnorm_inplace` 合计约154.7 μs/step（48 个 kernel，每 kernel约3 μs），是连续
decode 的重要固定成本。此前 dual-write 版本已优化为 128-element lane-group warp
映射 + `uint2` permuted store，但 continuous/scalar 与非 dual fallback 使用
non-dual kernels，其 output 阶段仍是 runtime strided loop。

临时 M=1 gate/up laneinput 实验意外显示：即使 dual-write 多写一份 permuted 输出，
其 FFN RMSNorm 段也比 non-dual 快约16 μs/24层；根因不是 M1 gate/up，而是 non-dual
output loop 的 codegen/展开形态。

最终契约：

1. sum-of-squares、residual update、warp 树归约与 `rms_inv` 计算完全不变。
2. `hidden_dim%128==0` 时，output 阶段每个 warp 负责若干 128-element group，每个
   lane 以 `#pragma unroll` 处理 `i=g*128+lane+32*j`（j=0..3）：
   - `rmsnorm_kernel` 写 y；
   - `rmsnorm_inplace_kernel` 写 data；
   - `add_rmsnorm_inplace_kernel` 写 y。
3. `hidden_dim%128!=0` 保持原 strided loop，不改变小/非对齐形状行为。
4. 不改 API、layout、block size、kernel 数或数值算术；输出逐 bit 不变。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `RMSNormTest.*` | **9/9 passed**：BasicCorrectness、Small/LargeHiddenDim、InPlace、FusedAddMatchesSeparate、dual-write standard/permuted bitwise（hidden 896/256/128）、拒绝路径 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 321**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **16/16 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 19 tests 覆盖 RMSNorm 全套、QkvEpilogue、FFI/lane/pair；memcheck `0 errors`，racecheck `0 hazards` |
| continuous FFI strategy 2 eager CUPTI checksum | B=1/B=8 base/fused final checksum 各自完全一致 |
| continuous paired wall checksum | B=1/B=8 所有 final checksum 各自完全一致 |
| paged batch eager checksum | B=4/B=8 checksum 与 baseline 一致（本改动对 paged fast path 仅 final norm 有交集） |
| sm_120 SASS 对照 | baseline 120 个 function 中仅 3 个 non-dual RMSNorm 变化，其余 117/117 一致；测量 binary 与最终 build 120/120 一致 |

## 4. 真实模型 eager CUPTI device-time

`bench_ffi_contig_attrib.cu` 使用真实 GGUF、FFI strategy 2 continuous KV、
prompt448、4 warmup 后测 8 decode step；`bench_ffi_paged_batch_attrib.cu` 为 strategy 1
paged batch（显式 `TLLM_FFI_CUDA_GRAPHS=0`）。表中为 step median；完整序列在
`analysis-output.txt`。

### continuous

| batch | 段 | baseline | nondual | delta |
|------:|----|---------:|--------:|------:|
| B=1 | RMSNorm 合计 | 154.738 μs/step | 131.375 μs/step | **-23.363 μs（-15.1%）** |
| B=1 | total kernel duration 算术和 | 1417.771 μs | 1392.664 μs | **-25.107 μs（-1.77%）** |
| B=8 continuous | RMSNorm 合计 | 1216.033 μs/step | 1035.526 μs/step | **-180.507 μs（-14.8%）** |
| B=8 continuous | total | 9063.041 μs | 8883.999 μs | **-179.042 μs（-1.98%）** |

kernel 数保持 B=1 197→197、B=8 continuous 1549→1549；checksum 全部一致。

### paged batch（预期 near-neutral）

| batch | RMSNorm baseline | nondual | total baseline | total nondual |
|------:|-----------------:|--------:|---------------:|--------------:|
| B=8 | 121.702 μs | 122.249 μs | 1860.908 μs | 1866.347 μs |
| B=4 | 123.239 μs | 122.735 μs | 1555.475 μs | 1554.023 μs |

paged fast path 的 attention/FFN RMSNorm 走 dual-write kernels，本改动只与 final
`rmsnorm_inplace` 有交集；表中差异在噪声内，**不声明 paged 收益**。

## 5. continuous FFI wall

`bench_ffi_contig_wall.cu` 不使用 CUPTI，保留 FFI strategy 2 continuous 路径；
固定 prompt448、4 warmup 后每进程测30 decode step。`measure_paged_batch_wall_paired.py`
交替 base/fused 进程顺序；负值表示 nondual 更快。

### B=8 continuous

4 轮 delta：`-3.646%, +2.223%, -4.937%, -1.832%`，median **-2.739%**、mean -2.048%、
3/4 轮为负、range `-4.937%..+2.223%`，方向与 device -1.98% 一致。

### B=1 continuous

首次 6 轮运行期间并发执行了 host CPU 命令，出现明显 host 噪声（median +3.67%），
不作为主证据；随后安静重跑 6 轮：`-0.787%, -2.658%, -5.530%, +3.620%, +0.694%,
+0.987%`，median **-0.047%**、mean -0.612%、3/6 轮为负、range `-5.530%..+3.620%`。
B=1 每 step wall 约2.1 ms 而 device 约1.4 ms，host/同步开销与进程噪声远大于约1.2%
的 device 收益，wall 无法分辨；不把 B=1 wall 当正向证明，主要依据确定性 device-time
与 B=8 continuous wall。

所有进程 final checksum 一致（B=1 `15923628295058540472`，B=8
`2089185515900879988`）。

## 6. codegen 与资源对照

| kernel | baseline regs | nondual regs | baseline static lines | nondual static lines |
|--------|--------------:|-------------:|----------------------:|---------------------:|
| `rmsnorm_kernel` | 40 | 40 | 440 | 688 |
| `rmsnorm_inplace_kernel` | 22 | 30 | 424 | 672 |
| `add_rmsnorm_inplace_kernel` | 26 | 31 | 504 | 752 |

均无 spill/local；静态行数增加来自 aligned/fallback 两个 output 分支同时编译，动态
执行路径更短。`rmsnorm_kernel` regs 不变；inplace/add regs 增加，但 continuous B=1
grid=1、paged grid=8，occupancy 不受限。其余 117 个 baseline device function
normalized SASS 全部保持。

## 7. 实现取舍与边界

- **只改 output 阶段**：sum 归约/block size 不变，bitwise 输出不变；不能为向量 load
  改 sum 线程映射。
- **hidden_dim%128 门控**：对齐形状走 warp-group unroll，其他形状保留原 loop；
  小/非对齐 hidden 行为不变。
- **非 dual kernel 共享多路径**：continuous、prefill、paged fallback 与 final norm
  共用；本轮有 continuous device/wall 证据，paged 无收益声明，prefill 没有独立性能
  基准，不外推。
- **收益主要来自 continuous/scalar 路径**：B=1 RMSNorm 段 -15.1%，total -1.77%；
  B=8 continuous total -1.98%；B=1 wall 噪声未闭合，按诚实边界记录。
- **收益只绑定本文 GPU、模型、量化、workload、hidden_dim 与当前编译器生成代码；
  不能外推到自然文本 serving、其他 hidden/GPU/模型。**

## 8. 重访触发

- 若 prefill 成为主要 workload，需单独测量 prefill batch 下 reg 22→30 / 26→31 的
  occupancy 与 wall 影响。
- 若 hidden_dim%128!=0 的模型成为目标，需评估 tail 映射/向量化，但不能沿用本轮
  对齐形状结论。
- 若未来把 non-dual RMSNorm 与 QKV/gate-up 融合，需重新审计 output 阶段与数值契约。
- 若 continuous B=1 wall 需要闭合，应使用更低噪声/更长 step 计数或专用计时路径，
  不能仅凭 device-time 外推 wall。

## 9. 数据索引

- 分析汇总：`data/2026-12-24-rmsnorm-nondual-warp-group-output/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_contig_attrib.cu`、`bench_ffi_contig_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- continuous CUPTI：`contig-b{1,8}-{fused,nondual}.csv.gz` 与 `.out`
- paged CUPTI：`attrib-paged-b{4,8}-{tile,nondual}.csv.gz` 与 `.out`
- wall：`contig-wall-b1.jsonl`（含并发干扰的首次运行）、`contig-wall-b1-rerun.jsonl`
  （安静重跑主证据）、`contig-wall-b8.jsonl` 与对应 `*-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `rmsnorm-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
