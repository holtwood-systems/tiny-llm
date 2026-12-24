# 2026-12-24 RTX 5070 Ti：gate/up laneinput M=4 使用 2 warps/block

> 本报告记录把 paged B=4 gate/up laneinput kernel 的 warps/block 从4改为2（block64），
> M=8 仍保持4 warps/block。只改 host launch 几何，不改 kernel 算术/layout/API/节点数；
> device SASS 与 baseline 完全一致。**结论只绑定 RTX 5070 Ti/sm_120、
> Qwen2.5-0.5B Q4_K_M、prompt448 paged batch workload 与当前 nvcc 13.3。
> B=4 gate/up -1.7%、total -0.64%；B=8 几何不变，测量差异为噪声。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，inter 4864） |
| baseline | `833bca9`（B=8 split5 默认已落地） |
| fused | 本补丁工作树；仅 `M==4` gate/up laneinput warps/block 4→2 |
| 原始数据 | `data/2026-12-24-gateup-m4-block2-geometry/` |
| 机器限制 | 不能锁频；wall 交替 base/fused 进程顺序，B4 wall 噪声大于约1% device 收益 |

baseline binary 从 `833bca9` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 123/123 device function normalized
instruction streams 与 baseline 完全一致（仅 host block/grid）；测量 binary 与最终
build 123/123 一致。

## 2. 问题与方案

paged B=4 gate/up laneinput kernel 占约348 μs/step，是 B4 最大段之一。当前
`launchGateUpSiluLaneInputPermuted` 对 M=4/8 都用4 warps/block（block128）；M4 的
N=4864 有4864 warps，grid=1216 blocks。相邻 M1 low-N 几何优化证明更小 block 可改善
SM/block 分布；但 M8 主路径4 warps 表现已稳定。

最终契约：仅 `M==4` 时把 `launchGateUpSiluLaneInputPermuted` 的 warps/block 从4改为2
（block64，grid2432）；`M==8` 保持4 warps/block；kernel 内算术、lane-k 子集、j 顺序、
warp 归约、dual/pair 输出契约与节点数不变；其他 M、paged B8、continuous、prefill
不变。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.*` | **39/39 passed**，覆盖 M1/2/4/8 gate/up/fused/QKV/residual/lane/pair bitwise 与拒绝路径 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 324**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + contiguous + fused append + gateup laneinput | **26/26 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 60 tests 覆盖 FfiPagedDispatch batch8、QkvFusedAppend、QkvEpilogue、ContiguousSplitKvDispatch、RMSNorm、W8A16MatMul；memcheck `0 errors`，racecheck `0 hazards` |
| paged batch eager CUPTI checksum | B=8/B=4 base/fused checksum 各自完全一致 |
| paged batch graph wall checksum | B=4 `531360645431241568` 所有进程一致 |
| sm_120 SASS 对照 | baseline/final 123/123 device function normalized streams 全部一致；测量 binary 与最终 build 123/123 一致 |

## 4. eager CUPTI device-time

`bench_ffi_paged_batch_attrib.cu`，真实 GGUF、strategy 1 paged KV、prompt448、4 warmup
后测8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`。

| batch | 段 | baseline `833bca9` | M4 block2 | delta |
|------:|----|-------------------:|----------:|------:|
| B=4 | gate/up laneinput | 347.82 μs | 341.91 μs | **-5.91 μs（-1.7%）** |
| B=4 | total kernel duration 算术和 | 1532.63 μs | 1522.85 μs | **-9.78 μs（-0.64%）** |
| B=8 | gate/up laneinput | 448.67 μs | 450.06 μs | +1.39 μs（M8 几何不变，噪声） |
| B=8 | total | 1797.30 μs | 1803.66 μs | +6.36 μs（噪声） |

B=4 复测 gate/up 两次为 341.31/340.60 μs，方向稳定。kernel 数保持 174→174
（B4）/175→175（B8）。B8 代码路径与 baseline 相同（仍4 warps/block），差异按噪声处理。

## 5. production paged B4 wall

`bench_ffi_paged_batch_wall.cu` + `measure_paged_batch_wall_paired.py`，prompt448、
4 warmup、30 decode steps/process，6轮交替 base/fused 顺序；负值表示 block2 更快：

delta：`-1.092%, +0.307%, -0.117%, +1.904%, -0.757%, -0.511%`，median
**-0.314%**、mean -0.044%、4/6轮为负、range `-1.092%..+1.904%`。

B4 wall 方向弱正向，幅值小于约1% device 收益且被噪声覆盖；不把 wall median 当精确
物理收益，但也不存在回归证据。

## 6. 实现取舍与边界

- **只 scope M==4**：M8 主路径保持原4 warps/block；B8 实测差异为噪声且代码路径不变。
- **block2 而非 block1/block8**：同类低 N 几何实验 block1/8 更差，未采用。
- **不改 device code**：123/123 SASS 相同，收益来自 block 分布/调度；bitwise 不变。
- **只绑定 M4、当前 GPU/模型/N/K/workload 与 nvcc 13.3**：不能外推到 M8、其他
  shape/硬件；continuous/prefill 路径不变。

## 7. 重访触发

- 若 M4 的 N/K 或模型几何变化，block2 的收益可能改变，需重测 block2/4/8。
- 若 production B4 wall 需要更强闭合，应增加轮数/降低噪声；当前6轮4负、median -0.31%。
- 若 compiler 改变 block 调度/寄存器分配，需重新核对 SASS 与 device-time。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-gateup-m4-block2-geometry/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- CUPTI：`paged-b{8,4}-{s5default,gateupb2scoped}.csv.gz` 与 `.out`；探索
  `paged-b4-{gateupb2,gateupb2-r2}.csv.gz`
- production wall：`paged-wall-b4-gateupb2.jsonl`、`paged-wall-b4-gateupb2-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `w8-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
