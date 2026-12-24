# 2026-12-24 RTX 5070 Ti：paged batch M4/8 QKV projection + RoPE scatter 融合

> 本报告记录把 paged batch M=4/8 laneinput QKV projection 与
> `qkv_bias_rope_scatter_batch` epilogue 融合成单 kernel：block=64 的两 warp 计算一个
> RoPE pair 的 d 与 d+half_d 两列，经 shared raw[2][MVAL] 交换后由 warp0 的
> lane0..MVAL-1 按行完成 bias/RoPE/分页 scatter，直接写 q_buf 与分页 KV pool。
> **结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch
> workload 与当前 nvcc 13.3。B=8 total device-time -1.44%、kernel 199→175；B=4
> total -2.05%、kernel 198→174；production wall B=8 median -1.455%（5/6负）、
> B=4 median -2.306%（4/4负）。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `6b0a08c`（continuous M=1 fused QKV+RoPE append 已落地；paged 路径与 `3ff3e80` 相同） |
| fused | 本补丁工作树；新增 paged batch M4/8 fused QKV+RoPE+scatter kernel 并接入 forwardPagedBatch |
| 原始数据 | `data/2026-12-24-paged-batch-fused-qkv-rope-scatter/` |
| 机器限制 | 不能锁频；production wall 交替 base/fused 进程顺序以降低慢速时钟偏差 |

paged CUPTI/wall baseline binary 从 `3ff3e80` 的 `git archive` 快照独立编译（`6b0a08c`
仅改 continuous `attention()`，`forwardPagedBatch` 与 paged QKV kernels 未变）；
SASS provenance baseline binary 从 `6b0a08c` 快照独立编译。`sass-baseline-vs-final.txt`
显示 baseline 121/121 device function 保持，新增 2 个
`fused_qkv_projection_rope_scatter_batch_kernel<4/8>`；测量 binary 与最终 build
123/123 normalized instruction streams 一致。

## 2. 问题与方案

`6b0a08c` 后 paged B=8 eager CUPTI 中 laneinput QKV projection 约132 μs/step，
`qkv_bias_rope_scatter_batch` epilogue 约40 μs/step；两者相邻，RoPE 需要同一 head 的
d 与 d+half_d 两列。融合可消除每层一个 epilogue kernel 与 q/k/v scratch 往返，并直接
写 q_buf 与分页 KV pool。

最终契约：

1. 新增 `fused_qkv_projection_rope_scatter_batch`（M=4/8）：
   - block=64（2 warps）负责一个 pair（Q/K/V 的 d 与 d+half_d 两列）；
   - grid = `(num_q_heads + 2*num_kv_heads)*half_d`；
   - 每 warp 沿用现有 laneinput permuted QKV kernel 的 lane-k 子集、j 升序累加、
     warp 树归约与 GEMV half round；lane0 将 MVAL 行 raw half 写入
     `shared raw[2][MVAL]`；
   - `__syncthreads()` 后 warp0 lane0..MVAL-1 每 lane 负责一行，使用与
     `qkv_bias_rope_scatter_batch` 相同的 `__fadd_rn` bias half round、
     `detail::rope_rotate_first/second`、block table scatter 地址与 invalid block 语义：
     - Q：bias+RoPE 写 `q_buf[row*q_dim+col]`，不依赖 block_id；
     - K：bias+RoPE 写分页 pool；
     - V：bias 写分页 pool；
     - K/V 行 block_id<0 或 >=max_num_blocks 时跳过，Q 仍写。
2. `forwardPagedBatch` 在 qkv laneinput ready、`use_fused_epilogue`（全量 bias、
   contiguous block tables、head_dim 偶数）、三投影 group_size 相同且新入口校验通过
   时启用；否则回退原 projection + epilogue 链。paged scalar、prefill、continuous、
   非 contiguous block table fallback 路径不变。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `QkvFusedAppendTest.PagedBatchMatchesLaneInputProjectionAndScatterChainBitwise` | M=4/K=128 与 M=8/K=896：新 kernel vs laneinput QKV projection + `qkv_bias_rope_scatter_batch`，q_buf、pool K、pool V 逐 bit 一致；包含 block_id=-1 与 >=max_num_blocks 行（Q 写、K/V 跳过） |
| `QkvFusedAppendTest.MatchesProjectionAndAppendChainBitwise` | continuous M=1 既有融合测试保持通过（含拒绝路径） |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 324**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + contiguous + fused append | **24/24 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 59 tests 覆盖 QkvFusedAppend、QkvEpilogue、ContiguousSplitKvDispatch、RMSNorm、W8A16MatMul；memcheck `0 errors`，racecheck `0 hazards` |
| paged batch eager CUPTI checksum | B=8 `8792930445340837763`、B=4 `13142179804937469307`，base/fused 完全一致 |
| paged batch graph wall checksum | B=8 `2089185515900879988`、B=4 `531360645431241568`，所有进程一致 |
| sm_120 SASS 对照 | baseline 121/121 device function 保持，新增 2 个 paged fused kernel；测量 binary 与最终 build 123/123 一致 |

## 4. eager CUPTI device-time

`bench_ffi_paged_batch_attrib.cu`，真实 GGUF、strategy 1 paged KV、prompt448、4 warmup
后测8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`。

| batch | 段 | baseline `3ff3e80` | fused | delta |
|------:|----|-------------------:|------:|------:|
| B=8 | QKV projection | 131.99 μs | 138.00 μs | +6.01 μs |
| B=8 | QKV epilogue | 40.11 μs | 0.00 μs | **-40.11 μs** |
| B=8 | QKV 合计 | 172.10 μs | 138.00 μs | **-34.10 μs** |
| B=8 | total kernel duration 算术和 | 1854.24 μs | 1827.61 μs | **-26.63 μs（-1.44%）** |
| B=4 | QKV 合计 | 156.79 μs | 124.46 μs | **-32.33 μs** |
| B=4 | total | 1552.57 μs | 1520.69 μs | **-31.88 μs（-2.05%）** |

kernel 数：B=8 **199→175**（-24），B=4 **198→174**（-24）；checksum 完全一致。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序；负值表示 fused 更快。

### B=8

6 轮 delta：`-5.999%, -1.045%, +0.297%, -3.501%, -1.865%, -0.448%`，median
**-1.455%**、mean -2.094%、5/6轮为负、range `-5.999%..+0.297%`。

### B=4

4 轮 delta：`-6.970%, -2.208%, -0.037%, -2.404%`，median **-2.306%**、mean
-2.905%、4/4轮为负、range `-6.970%..-0.037%`。

所有进程 final checksum 一致。

## 6. 实现取舍与边界

- **2 warps/pair + shared raw[2][MVAL]**：保持每 warp 一列的权重流与延迟形态；一 warp
  两列会减半 warp 数并增加寄存器/工作，未采用。
- **Q/K/V 同 kernel 融合**：Q/K 需要 pair 列做 RoPE，V 同 kernel 直接 bias+scatter，
  避免保留 V 专用 epilogue kernel；invalid block 行 Q 仍写、K/V 跳过，与旧链一致。
- **严格 fallback**：仅 paged batch M4/8、cc12、K/group 对齐、permuted 权重/scale、
  全量 bias、contiguous block tables、head_dim 偶数、group_size 相同时启用；其余路径
  保持原链。
- **收益只绑定当前 GPU/模型/workload 与 nvcc 13.3**：不能外推到 paged scalar、prefill、
  continuous、其他 M/head_dim/K/硬件；非 contiguous block table fallback 未启用融合。

## 7. 重访触发

- 若 paged scalar 或 non-contiguous block table 成为主要 workload，需独立设计 scatter/
  fallback 融合，不能直接复用 batch 实现。
- 若 M 超出 {4,8}、group_size 不一致或非 permuted 布局，继续走原 fallback；若这些路径
  成为主负载需单独优化。
- 若 QKV kernel/attention 结构或 head_dim 变化，pair/shared 交换、寄存器和 block 几何
  需重测。
- 若 production wall 需要更强闭合，应增加轮数/降低噪声；当前 B8 6轮5负、B4 4轮4负
  已与 device-time 方向一致。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-paged-batch-fused-qkv-rope-scatter/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- CUPTI：`paged-b{8,4}-{base,fused}-qkvfuse.csv.gz` 与 `.out`
- production wall：`paged-wall-b{8,4}-qkvfuse.jsonl`、
  `paged-wall-b{8,4}-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `qkv-fused-append-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
