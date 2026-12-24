# 2026-12-24 RTX 5070 Ti：QKV epilogue 2D grid 映射

> 本报告记录把 paged QKV bias+RoPE+scatter 融合 epilogue 从 flat thread index
> 改为 `(item,row)` 2D grid + `half_d` threads/block 的实现、bitwise 契约与真实模型
> 测量。逐元素算术与 scatter 地址不变，只消除 head/d 维 runtime 除法/取模并把
> batch=8 的 blocks 从20提升到160。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B
> Q4_K_M、固定合成 prompt448 paged batch workload 与当前 nvcc 13.3 生成代码。
> B=8/B=4 epilogue 段约 -8.4%；总 device-time 收益约3.7 μs/step（约0.2%），wall 噪声
> 大于该幅值，B=4 5/6 轮为负、B=8 混合。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `38a2b12`（RMSNorm dual-write vecperm store 已落地） |
| fused | 本补丁工作树；只新增/切换到 QKV paged scatter tile kernel |
| 原始数据 | `data/2026-12-24-qkv-epilogue-2d-grid/` |
| 机器限制 | 不能锁频；production wall 交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `38a2b12` 的 `git archive` 快照独立编译；fused 测量 binary 来自当前
工作树。`sass-baseline-vs-final.txt` 显示 baseline 117 个 device function 全部保持，
新增 2 个 `qkv_bias_rope_scatter_tile_kernel<false/true>`；测量 binary 与最终
post-format build 119/119 normalized instruction streams 全部一致。

## 2. 问题与方案边界

`38a2b12` 后 B=8 eager CUPTI 中 QKV bias+RoPE+scatter epilogue 24 层合计约
44 μs/step（每层约1.8 μs）。现行 flat kernel 用 `blockIdx.x * blockDim.x +
threadIdx.x` 计算 idx，再通过 runtime `% half_d`、`/ half_d`、`% num_q_heads` 等
映射 row/head/d；SASS 中可见多组 `IMAD.HI.U32`、`MUFU.RCP` 除法序列。B=8 总线程
5120，按 block=256 只有20 blocks，SM 分布也不均。

最终契约：

1. 新增 `qkv_bias_rope_scatter_tile_kernel<PerTokenPositions>`：
   - `blockIdx.x = work item`：num_q_heads 个 Q head + num_kv_heads 个 K head +
     2*num_kv_heads 个 V half-head；
   - `blockIdx.y = token row`；`threadIdx.x = d`（0..half_d-1）。
2. Q/K/V 仍调用同一 `add_bias_rounded_to_half`、`detail::rope_rotate_first/second`、
   `add_bias_to_half` 与相同 scatter 地址公式；每个元素独立，输出逐 bit 不变。
3. `half_d <= 1024` 时使用新 tile kernel；更大 head_dim 保留原 flat kernel fallback。
4. 不改 API、layout、workspace、kernel 节点数或数值路径；`qkv_bias_rope_append_decode`
   （continuous append）与 prefill 路径不变。

探索过的其它几何：
- block 256→128/64 但保持 flat index：B=8 epilogue 44.238→43.794/43.253 μs，收益
  ≤1.5 μs 且 total 在噪声内，未采用。
- 同期独立测试的 attention paged tile-prep shift/mask 与 QK vector shared Q 均无收益，
  已回退，不混入本报告结论。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `QkvEpilogueTest.ScalarMatchesBiasRopeScatterChainBitwise` | scalar paged bias/RoPE/scatter 与分步链逐 bit 一致 |
| `QkvEpilogueTest.BatchMatchesBiasRopeScatterChainBitwise` | batch per-token positions 与分步链逐 bit 一致 |
| `QkvEpilogueTest.ContiguousDecodeMatchesBiasRopeAppendChainBitwise` | continuous append 原路径不变 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 321**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **16/16 passed**（含 QkvEpilogueTest 3 项，`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 11 tests 覆盖 QkvEpilogue scalar/batch、RMSNorm、FFI/lane/pair；memcheck `0 errors`，racecheck `0 hazards` |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS 对照 | baseline 117/117 function 保持，新增 2 个 tile kernel；测量 binary 与最终 build 119/119 一致 |

## 4. eager CUPTI device-time 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`。表中为 step median；
完整逐 step 序列在 `analysis-output.txt`。

| batch | epilogue baseline | epilogue tile | epilogue delta | total baseline | total tile | total delta |
|------:|------------------:|--------------:|---------------:|---------------:|-----------:|------------:|
| B=8 | 44.238 μs/step | 40.525 μs/step | **-3.713 μs（-8.4%）** | 1868.787 μs | 1860.908 μs | -7.879 μs（观测） |
| B=4 | 44.104 μs/step | 40.296 μs/step | **-3.808 μs（-8.6%）** | 1563.724 μs | 1555.475 μs | -8.249 μs（观测） |

kernel 数保持 **199→199**（B=8）/ **198→198**（B=4）。epilogue 段逐层确定性收益约
3.7–3.8 μs/step；total 观测值还包含其它段噪声，不应把 total -7.9/-8.2 μs 全部归因给
本改动；保守因果收益约 **0.2% total**。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 tile 更快。

### B=8

6 轮 delta：`+2.123%, +1.264%, -0.735%, -2.084%, -4.014%, +0.956%`，median
**+0.111%**、mean -0.415%、3/6 轮为负、range `-4.014%..+2.123%`。wall 无法分辨约
0.2% 的 device 收益，B=8 wall 只能记为混合/未闭合。

### B=4

6 轮 delta：`+0.065%, -0.876%, -0.877%, -1.027%, -2.565%, -0.187%`，median
**-0.877%**、mean -0.911%、5/6 轮为负、range `-2.565%..+0.065%`。

合并 12 轮：median **-0.805%**、mean -0.663%、8/12 轮为负。B=4 方向与 epilogue
device 收益一致，但幅值受本机噪声影响；不把 wall median 当精确物理收益。

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。

## 6. codegen 与资源对照

| kernel | regs | static instruction lines | stack/local |
|--------|-----:|-------------------------:|-------------|
| flat batch scatter | 28 | 693 | 0 / 0 |
| tile batch scatter (`PerTokenPositions=true`) | 26 | 208 | 0 / 0 |
| flat scalar scatter | 28 | 693 | 0 / 0 |
| tile scalar scatter (`false`) | 32 | 208 | 0 / 0 |

tile batch 路径 register count 28→26，静态 instruction line 693→208（主要来自消除
runtime 除法/取模与共享分支结构；静态行数不等于动态执行数）。scalar tile 为32 regs，
本轮没有 scalar 性能声明；其 bitwise 门禁通过，`half_d>1024` 仍回退原 flat kernel。
其余 117 个 baseline device function normalized SASS 全部未变。

## 7. 实现取舍与边界

- **2D grid 直接消除 head/d 除法**：比按特定 head_dim/num_heads 模板化更通用，也不
  依赖模型几何常量。
- **保留 flat fallback**：`half_d>1024` 时保持旧 kernel，避免 blockDim 超限。
- **只改 paged scatter/batch epilogue**：continuous append、prefill、QKV matmul 均不变；
  scalar paged 路径复用 tile kernel但未做独立性能声明。
- **收益绝对值小**：epilogue 约 -8.4%，但 total 只约0.2%；B=8 wall 混合，B=4 wall
  弱正向。按 device 确定收益与诚实 wall 边界记录，不夸大端到端改善。
- **收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12/门控与当前编译器生成
  代码；不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。**

## 8. 重访触发

- 若 scalar paged 或 continuous append 成为主要 workload，应单独测量 tile/append 的
  性能与寄存器差异，不能沿用 batch 结果。
- 若 head_dim/num_q_heads/num_kv_heads 变化，需重新确认 tile grid 的 blocks 数与
  scalar tile 32 regs 的 occupancy 影响。
- 若未来把 epilogue 融合进 QKV matmul，必须重新审计跨 warp 数据依赖与 bitwise 契约。
- 若继续优化 QKV epilogue，下一步应关注 kernel 内其它工作（例如减少 block table
  读取/合并 epilogue），而不是重复 block size 或 flat-index 微调。

## 9. 数据索引

- 分析汇总：`data/2026-12-24-qkv-epilogue-2d-grid/analysis-output.txt`、
  `exploratory-variants.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner 与分析脚本：`measure_paged_batch_wall_paired.py`、`analyze_wall.py`、
  `compare_sass_normalized.py`
- eager attribution：`attrib-paged-b{4,8}-{base,tile}.csv.gz` 与对应 `.out`；
  探索变体 `attrib-paged-b{4,8}-{fused128,fused64,prep}.csv.gz`
- production wall：`wall-b8-tile.jsonl`、`wall-b4-tile.jsonl`、
  `wall-b{4,8}-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `qkv-epilogue-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-attrib-measured-vs-final.txt`、
  `sass-wall-measured-vs-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
