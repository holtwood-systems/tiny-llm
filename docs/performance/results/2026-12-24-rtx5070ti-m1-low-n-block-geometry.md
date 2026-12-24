# 2026-12-24 RTX 5070 Ti：M=1 low-N kernel block 几何（2 warps/block）

> 本报告记录把 M=1 的四个 low/medium-N launch 路径从 4 warps/block 改为 2 warps/block，
> 其他 M 保持4 warps/block。只改 host block/grid 分组，不改 kernel 算术、layout、API
> 或节点数；device SASS 与 baseline 完全一致。**结论只绑定 RTX 5070 Ti/sm_120、
> Qwen2.5-0.5B Q4_K_M、prompt448 continuous workload 与当前 nvcc 13.3。continuous
> B=1 total -0.43%，B=8 continuous total -1.07%；production TPOT 噪声 ±1.4%，
> 无法分辨该幅值。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `5112737`（continuous split-KV visible threshold 已落地） |
| fused | 本补丁工作树；M==1 四路径 warps/block 4→2，其他 M 不变 |
| 原始数据 | `data/2026-12-24-m1-low-n-block-geometry/` |
| 机器限制 | 不能锁频；production TPOT 4 轮噪声约 ±1.4%，大于0.4% device 收益 |

baseline binary 从 `5112737` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 120/120 device function normalized
instruction streams 与 baseline 完全一致（只改 host launch 几何）；测量 binary 与最终
build 120/120 一致。

## 2. 问题与方案

`5112737` 后 continuous B=1 eager CUPTI 分解中，M=1 四个 low/medium-N kernel：
gate/up+SiLU≈303 μs、down residual≈238 μs、fused QKV≈88 μs、o-proj≈79 μs。
它们统一 4 warps/block（block128）：down/oproj N=896 → grid=224 blocks，在96 SM 上
分布不均；QKV total_n=1152 → grid=288；gate/up N=4864 → grid=1216。

最终契约：仅 `M==1` 时把以下 launch 的 `warps_per_block` 从4改为2（block64），
其他 M 仍4，paged/prefill/fallback 路径行为不变：

1. `launchSmallMFused`（M1 fused QKV/多投影标准-input）；
2. `launchGateUpSiluPermuted`（M1 gate/up+SiLU 标准-input）；
3. `w8a16_matmul_permuted` 的 layout-permuted 分支（M1 单投影，主要 o-proj）；
4. `w8a16_matmul_permuted_residual`（M1 down residual 标准-input）。

每个 warp 仍独立负责一个输出列，warp 内算术/归约完全不变；只改 block/grid 分组。

探索：M1 down 单独 block1（32 threads/block）实测 `241.62 μs`，比 block4/2 更慢；
block2 四段一致改善，因此采用 block2，不采用 block1/block8。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.*` | **39/39 passed**，覆盖 M1/2/4/8 fused QKV/gate-up、residual epilogue、lane/pair、拒绝路径 bitwise |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 322**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + contiguous dispatch | **22/22 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 54 tests（W8A16MatMulTest.* + ContiguousSplitKvDispatchTest.* + RMSNormTest.*）；memcheck `0 errors`，racecheck `0 hazards` |
| continuous FFI strategy 2 eager CUPTI checksum | B=1 `16350965996342904643`、B=8 `8792930445340837763`，base/fused 完全一致 |
| sm_120 SASS 对照 | baseline/final 120/120 device function normalized streams 全部一致；测量 binary 与最终 build 120/120 一致 |

## 4. eager CUPTI device-time

`bench_ffi_contig_attrib.cu`，真实 GGUF、FFI strategy 2 continuous、prompt448、4 warmup
后测8 decode step；表中为 step median。

### B=1

| 段 | baseline `5112737` | m1 block2 | delta |
|----|-------------------:|----------:|------:|
| gate/up+SiLU | 303.47 μs | 301.72 μs | -1.75 μs（-0.58%） |
| down residual | 237.54 μs | 235.31 μs | -2.23 μs（-0.94%） |
| fused QKV | 88.33 μs | 87.42 μs | -0.91 μs（-1.03%） |
| o-proj M1 | 78.57 μs | 77.44 μs | -1.13 μs（-1.44%） |
| total kernel duration 算术和 | 1385.89 μs | 1379.95 μs | **-5.94 μs（-0.43%）** |

kernel 数保持 197→197。

### B=8 continuous（FFI 逐行）

| 段 | baseline | m1 block2 | delta |
|----|---------:|----------:|------:|
| gate/up+SiLU | 2455.17 μs | 2418.90 μs | -36.27 μs |
| down residual | 1899.79 μs | 1879.62 μs | -20.17 μs |
| fused QKV | 706.35 μs | 694.86 μs | -11.49 μs |
| o-proj M1 | 631.85 μs | 620.16 μs | -11.69 μs |
| total | 8834.28 μs | 8740.03 μs | **-94.25 μs（-1.07%）** |

kernel 数保持 1549→1549。

## 5. production TPOT（诚实边界）

`measure_tinybench_paired.py`，baseline `5112737` vs m1 block2，CUDA Graph 默认开启，
`--max-tokens 64 --warmup 2 --iters 8`，4轮交替顺序：

- 短 prompt（`你好`，prompt_tokens=1）TPOT p50 delta：`+1.841%, -0.377%, -0.825%,
  +2.285%`，median **+0.732%**、mean +0.731%、2/4负，range -0.825%..+2.285%。
- 长 prompt（`'hello '*448`，prompt_tokens=449）delta：`+0.453%, -0.548%, +0.316%,
  -1.416%`，median **-0.116%**、mean -0.299%、2/4负，range -1.416%..+0.453%。

结论：production TPOT 噪声约 ±1.4%，大于0.43% device 收益，符号混合，不能形成正向
TPOT 证明，也不把中位数当回归；本改动主要由确定性 device-time 四段一致改善与完整
bitwise/SASS 证据支持。

## 6. 实现取舍与边界

- **只 scope M==1**：M2/4/8、paged batch、prefill 几何保持不变；paged scalar M1 也使用
  这些 launcher，会获得同几何但未单独做 paged scalar 性能声明。
- **block2 而非 block1/block8**：M1 down block1 实测更慢；block8 grid 更少，未采用。
- **不改 device code**：120/120 SASS 相同，收益来自 SM block 分布/调度；不改变
  bitwise/数值契约。
- **收益只绑定当前 GPU/模型/N/K/workload 与 nvcc 13.3**；不能外推到 M2/4/8、prefill、
  其他 N/K 或硬件。

## 7. 重访触发

- 若 M1 的 N/K 或模型几何变化，block2 的 SM 分布优势可能改变，需重测 block2/4/8。
- 若 production TPOT 需要闭合，应增加轮数/降低 host 噪声，不能仅凭 device-time 外推。
- 若 paged scalar M1 成为主要 workload，应单独测量其 wall/TPOT。
- 若编译器改变 block 调度/寄存器分配，需重新核对 SASS 与 device-time。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-m1-low-n-block-geometry/analysis-output.txt`
- CUPTI harness：`bench_ffi_contig_attrib.cu`
- CUPTI：`contig-b1-{adapt,m1geom_scoped}.csv.gz`、`contig-b8-{adapt,m1geom}.csv.gz`
  与对应 `.out`；探索 `contig-b1-{m1resb2,m1resb1,m1geom}.csv.gz`
- production TPOT：`tinybench-m1geom-{short,long}.jsonl`、`tinybench-m1geom-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `w8-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
