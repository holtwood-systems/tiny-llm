# 2026-12-24 RTX 5070 Ti：small-M split-M2 warp occupancy（down / oproj）

> 本报告记录把低 N（896 列）small-M W8A16 GEMV 从“一 warp 一输出列”改为
> “每输出列 2 个同 block warp、各算一半 M 行”的 split-M2 实现、bitwise 契约与
> 真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定合成
> prompt448 paged batch workload、cc12 fast path 与当前 nvcc 13.3 生成代码。
> B=8 production CUDA Graph wall 6/6 轮为负，median -5.817%；B=4 6/6 轮为负，
> median -3.731%。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `bf6dc0f`（FP16 LM head input lane permutation 已落地） |
| fused | 本补丁工作树；除 down pairinput residual / oproj laneinput 的 split-M2 几何与测试外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-smallm-splitm-occupancy/` |
| 机器限制 | 不能锁频；production wall 交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `bf6dc0f` 的 `git archive` 快照独立编译；fused 测量 binary 来自当前
工作树。测量后只增加了 `N<=1024` 的宽输出 fallback gate 并保留原一 warp 一列 kernel，
没有改变生产 N=896 所走 split-M2 kernel 的 device 代码：`sass-object-baseline-vs-final.txt`
显示 baseline 的 67 个 device function 全部与最终 build 一致，并新增 3 个 split-M2
instantiation；`sass-wall-measured-vs-final.txt` / `sass-attrib-measured-vs-final.txt`
显示测量 binary 的 114/114 device instruction streams 与最终 build 全部一致（最终 build
额外保留 3 个 `N>1024` fallback kernel）。因此表中 GPU 性能数据对应最终生产 N=896
路径。

## 2. 问题与方案边界

`bf6dc0f` 后 B=8 eager CUPTI 中 down pairinput residual 约 402 μs/step、oproj
laneinput 约 142 μs/step。两者输出列 N=896，现行 small-M kernel 为“一 warp 一输出列、
寄存器持有全部 M 行累加器”，整个 kernel 只有 896 warps；在 RTX 5070 Ti 级 GPU 上
平均约 9 warps/SM，长 K 循环（down K=4864=19×256）难以隐藏指令/访存延迟。

split-K 可增加并行度，但会改变 fp32 归约顺序；此前 M=1 split-K 探针也因 K=896
形状收益不一致和 bitwise 契约问题未生产化。split-M2 改为按输出行拆分：同一输出列
由同一 block 内 2 个 warp 负责，每个 warp 处理 M 的一半行，仍执行与现行 kernel
完全相同的 lane-k 子集、j 升序累加、warp 树归约和 epilogue。每一行数学独立，因此
逐行 bitwise 等价；代价是两 warp 重复 decode 同一列权重，期望同 block 读取由 L1 共享。

最终契约：

1. `w8a16_matmul_smallm_pairinput_permuted_residual_splitm2_kernel<MVAL>` 服务 down
   pairinput residual：block 4 warps 负责 2 个输出列，每列 2 warp；M=8 用
   `MVAL=4`（每 warp 4 行），M=4 用 `MVAL=2`（每 warp 2 行），grid=`ceil(N/2)`。
   每行仍按原 pair 顺序累加 8 个 activation，residual fp32 add+round 不变。
2. `w8a16_matmul_smallm_laneinput_permuted_splitm2_kernel<4>` 服务 oproj laneinput
   M=8：每列 2 warp 各算 4 行；oproj M=4 保留原一 warp 一列 kernel。
3. split-M2 只在 `N<=1024` 时启用；`N>1024` 回退并保留原一 warp 一列 kernel
   （down pairinput residual M4/M8、oproj laneinput M8）。当前生产 Qwen N=896
   命中 split-M2；宽输出不会在并行度已充足时承担重复权重 decode。
4. 不改变任何公开 API 参数/返回契约，不新增 kernel 节点，不改变 input/weight layout，
   不改 QKV、gate/up、LM head、M=1/2 或 prefill/scalar/continuous 路径。

## 3. isolated 24 层冷权重 CUDA Graph 原型

原型每层使用不同权重，24 层连续发射同形状 kernel，交替测量并先做 full-output
bitwise 对照。所有测试变体 `bad_bits=0`。

| 形状 | baseline median | split-M2 median | ratio | 生产是否启用 |
|------|----------------:|----------------:|------:|--------------|
| down M=8 | 0.389696 ms | 0.352928 ms | **1.104×** | 是 |
| down M=4 | 0.296928 ms | 0.234112 ms | **1.268×** | 是 |
| oproj M=8 | 0.110304 ms | 0.079584 ms | **1.386×** | 是 |
| oproj M=4 | 0.066048 ms | 0.067104 ms | 0.984× | 否（略退化） |
| QKV M=8 | 0.101632 ms | 0.102944 ms | 0.987× | 否 |
| QKV M=4 | 0.085472 ms | 0.088064 ms | 0.971× | 否 |

负结果同时否决了更激进的配置：down split-M4（4 warp/列）在 M=8 为 0.440128 ms、
M=4 为 0.387488 ms，明显慢于 baseline；down split-M2 使用 block 8 warps 为
0.356960 ms，略慢于 block 4 warps 的 0.352928 ms。因此选择 block 4 warps（2 列/block）。

原型只作方向与配置筛选，不是生产结论。真实模型中 down/oproj 收益比原型更大（见下节）；
生产 kernel 去掉运行时 M 参数后 down split-M8 为 40 regs（原型 43 regs），且真实模型
是混合 kernel workload，而不是 24 个同形状 down 连续流，不能把差异归因到单一因素。

## 4. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.PairInputPermutedResidualMatchesStandardChainBitwise` | M=4/8、生产 down 形状 N=896,K=4864,gs=128 与附加形状上 bitwise 一致；新增奇数 N=513 覆盖 `ceil(N/2)` 尾部列保护，N=2049 覆盖宽输出 fallback |
| `W8A16MatMulTest.LaneInputPermutedNonResidualMatchesStandardChainBitwise` | M=4/8、oproj N=896,K=896 及附加形状上 bitwise 一致；新增 N=513 奇数尾列与 M=8 N=2049 fallback |
| 既有拒绝路径 | 非 conforming M/K/group_size、null、alias 拒绝测试保持通过 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 320**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **12/12 passed**，含真实模型 paged-vs-contiguous、scalar/batch graph 与 pair-input split-M2 bitwise（`targeted-ffi-graph-tests.txt`） |
| 全部 `W8A16MatMulTest` | **39/39 passed**（`w8a16-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 6 tests 覆盖 down/oproj split-M2、LM laneinput、helper 与 gate/up pair-write；memcheck `0 errors`，racecheck `0 hazards` |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS 对照 | baseline `w8a16_matmul.cu.o` 67/67 既有 function 与最终 build normalized SASS 一致，新增 3 个 split-M2 kernel；测量 binary 114/114 device streams 与最终 build 一致 |

## 5. 真实模型 eager CUPTI device-time 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline | split-M2 | delta |
|----|---------:|---------:|------:|
| down pairinput residual | 401.764 μs/step | 0 | -401.764 μs |
| down pairinput splitM2 | 0 | 294.984 μs/step | +294.984 μs |
| oproj laneinput | 141.805 μs/step | 0 | -141.805 μs |
| oproj splitM2 | 0 | 105.107 μs/step | +105.107 μs |
| gate/up laneinput epilogue | 445.668 μs/step | 445.360 μs/step | -0.309 μs |
| attention batch splitkv | 424.979 μs/step | 425.294 μs/step | +0.315 μs |
| LM head laneinput + pack | 329.703 μs/step | 329.595 μs/step | -0.108 μs |
| step kernel duration 算术和 | 2087.908 μs | 1946.353 μs | **-141.555 μs（-6.78%）** |

down kernel-only median 加速比约 **1.362×**，oproj 约 **1.349×**。eager total kernel 数
保持 **199 → 199/step**：24 个 down pairinput residual 被同数量 split-M2 替换，24 个
oproj laneinput 中 24 个 M=8 调用被同数量 split-M2 替换，没有新增节点或 pack。

### B=4

| 段 | baseline | split-M2 | delta |
|----|---------:|---------:|------:|
| down pairinput residual | 308.549 μs/step | 0 | -308.549 μs |
| down pairinput splitM2 | 0 | 246.026 μs/step | +246.026 μs |
| oproj laneinput | 98.436 μs/step | 98.394 μs/step | -0.042 μs |
| step kernel duration 算术和 | 1650.370 μs | 1588.246 μs | **-62.124 μs（-3.76%）** |

B=4 down kernel-only 加速比约 **1.254×**；oproj M=4 按设计保留原 kernel，CUPTI 确认
oproj 基本不变。kernel 数保持 **198 → 198/step**。

## 6. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 split-M2 更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 6 | -2.978%, -6.740%, -6.093%, -3.611%, -5.541%, -6.942% | **median -5.817%** / mean -5.317% |
| B=4 | 6 | -1.589%, -3.631%, -4.138%, -7.847%, -3.518%, -3.830% | **median -3.731%** / mean -4.092% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 与 B=4 均 6/6 轮为负；B=4 wall median 与 eager total
-3.76% 高度一致。单轮幅值仍包含本机时钟/系统噪声，不能把 mean 当精确物理收益。

## 7. codegen 与资源对照

| kernel | regs | stack/local | static instruction lines |
|--------|-----:|-------------|-------------------------:|
| down pairinput residual M=8（旧） | 54 | 0 / 0 | 704 |
| down pairinput splitM2 M=8（新） | 40 | 0 / 0 | 472 |
| down pairinput residual M=4（旧） | 40 | 0 / 0 | 448 |
| down pairinput splitM2 M=4（新） | 40 | 0 / 0 | 344 |
| oproj laneinput M=8（旧） | 40 | 0 / 0 | 480 |
| oproj splitM2 M=8（新） | 40 | 0 / 0 | 336 |

down M=8 的寄存器占用从 54 降到 40；M=4 down 与 oproj 保持 40，均无 spill/local。
静态 instruction line 是每 warp 编译后的代码长度，不能直接当动态总指令：split-M2
总 warp 数翻倍，但每 warp 的累加器/行循环更少。该表只作为 codegen 上下文，不作为
独立因果证明。既有 67 个 baseline device function 的 normalized SASS 均未改变。

## 8. 实现取舍与边界

- **split-M2 而不是 split-K**：split-K 会改变 fp32 累加顺序；split-M2 按行拆分，
  每行数学与归约顺序完全不变，bitwise 可闭合。
- **只在低 N 启用**：N=896 只有 896 warps；`N>1024` 回退原 kernel，避免宽输出在
  并行度充足时承担重复权重 decode。阈值绑定当前 N=896 证据，不是普适最优阈值。
- **QKV 不启用**：QKV 已融合三分支、总列数 1152；M=4/8 原型均退化。gate/up 已
  大量列 warp，且双权重流重复 decode 风险更高；LM head N=151936 并行度充足。
- **oproj M=4 不启用**：原型略退化；B=4 只由 down split-M2 贡献收益。
- **block 4 warps、2 列/block**：每列 2 warp 同 block 以便 L1 共享重复权重读取；
  block 8 warps 原型略慢，未采用。
- **不显式使用 shared memory 共享权重**：当前依靠 L1；显式 shared 会引入同步与
  拷贝指令并改变 codegen，若未来 L1 行为变化或收益消失再单独评估。
- **无 API/layout/node 变化**：调用方、scratch、standard/permuted 布局和 fallback
  契约均不变；split-M2 只替换同一输出语义的 kernel 几何。
- **收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器
  生成代码；不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。**

## 9. 重访触发

- 若模型 hidden_dim 或 projection N 改变，必须重新评估 `N<=1024` 阈值与 split-M2
  收益；不能把 N=896 的结果外推到宽输出。
- 若未来 GPU SM 数、warp scheduler 或 L1 行为变化，重复权重读取的 L1 共享假设需要
  重测。
- 若未来编译器改变 split-M2 codegen，或修改 down residual / oproj GEMV 算术，必须
  重跑 bitwise、sanitizer、eager attribution 与 paired wall。
- 若要把 split-M2 扩展到 QKV/gate/up 或 M=1/2，必须先有对应形状的 isolated 与真实
  模型正证据；不能直接沿用 down/oproj 结论。
- 若后续引入显式 shared memory 权重共享或 warp-level 协同加载，需要独立 bitwise、
  racecheck 与性能报告，不与本几何改动混为一项。

## 10. 数据索引

- 分析汇总：`data/2026-12-24-smallm-splitm-occupancy/analysis-output.txt`
- isolated prototype：`bench_down_splitm_prototype_m{4,8}.cu`、
  `bench_oproj_qkv_splitm_prototype_m{4,8}.cu`、对应 `*-output.txt` 与
  `*-resource-usage.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner 与分析脚本：`measure_paged_batch_wall_paired.py`、`analyze_splitm.py`、
  `analyze_wall.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz` 与对应 `.out`
- production wall：`paged-batch-wall-b8.jsonl`、`paged-batch-wall-b4.jsonl` 及
  `wall-b{4,8}-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `w8a16-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-object-baseline-vs-final.txt`、
  `sass-attrib-measured-vs-final.txt`、`sass-wall-measured-vs-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
