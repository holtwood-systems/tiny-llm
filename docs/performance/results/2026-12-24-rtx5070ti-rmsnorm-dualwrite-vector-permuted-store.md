# 2026-12-24 RTX 5070 Ti：RMSNorm dual-write 合并 permuted store

> 本报告记录把 plain RMSNorm 与 fused add+RMSNorm 的 dual-write output 阶段按
> 128-element lane group 重映射到 warp，使 standard 写保持 coalesced、permuted 写由
> 4 次 scattered 半字 store 合并为一次 8-byte `uint2` store。sum-of-squares、warp
> 归约、residual update 与 normalize/round 表达式均不变。**结论只绑定 RTX 5070 Ti/
> sm_120、Qwen2.5-0.5B Q4_K_M、固定合成 prompt448 paged batch workload 与当前
> nvcc 13.3 生成代码。B=8 eager CUPTI 两类 RMSNorm 合计约 1.284×、total -1.68%；
> B=4 total -1.91%；production wall 方向同向但噪声较大（B=8 10 轮 median -1.063%）。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `4b2e00d`（batch-8 默认 split-KV=4 已落地） |
| fused | 本补丁工作树；只改两个 dual-write RMSNorm kernel 的 output 阶段与测试覆盖 |
| 原始数据 | `data/2026-12-24-rmsnorm-dualwrite-vector-permuted-store/` |
| 机器限制 | 不能锁频；production wall 交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `4b2e00d` 的 `git archive` 快照独立编译；fused 测量 binary 来自当前
工作树。`sass-baseline-vs-final.txt` 显示 117 个 device function 中只有
`rmsnorm_dualwrite_kernel`（512→528 static lines）与
`add_rmsnorm_inplace_dualwrite_kernel`（576→584）发生预期变化，其余 115/115 全部保持；
`sass-wall-measured-vs-final.txt` / `sass-attrib-measured-vs-final.txt` 显示测量
binary 与最终 build 117/117 normalized instruction stream 全部一致。

## 2. 问题与方案边界

`4b2e00d` 后 B=8 eager CUPTI 中两类 RMSNorm dual-write 合计约 153 μs/step：
attention plain RMSNorm 约 69 μs、FFN add+RMSNorm 约 84 μs；48 个 kernel/step，每个
约 2.8–3.5 μs。每步只有 batch=8 个 block，延迟/指令形态比带宽更关键。

现行 output 阶段每个线程按 `i=tid; i<hidden; i+=block_size` 计算并写：
- standard `y[i]`：warp 内连续，coalesced；
- permuted `yp[pos(i)]`：同一 warp 内 stride 4 half，scattered 半字 store。

最终契约：

1. sum-of-squares / residual update / warp 树归约 / `rms_inv` 计算完全不变。
2. output 阶段每个 warp 负责若干 128-element lane group（`g=warp_id; g<ngroups;
   g+=num_warps`）；每个 lane 处理 `r=g*128+lane+32*j`（j=0..3）四个元素，仍用原表达式
   `__float2half(val * rms_inv * w)` 计算并写 standard `y[r]`（固定 j 时 warp 内连续）。
3. 同一 lane 的四个 half 在 permuted 布局中恰好对应连续位置
   `yp[g*128+4*lane+j]`，打包为 `uint2` 一次 8-byte coalesced store；无 shared memory、
   无额外 barrier、无算术/round 改动。
4. 同时应用于 `rmsnorm_dualwrite_kernel` 与
   `add_rmsnorm_inplace_dualwrite_kernel`；不改 API、layout、block size、fallback 或
   kernel 数。

### isolated 原型

24 层（每层 plain+add 各一次，B=8,H=896）CUDA Graph 组合原型：

| 方案 | median | 相对 baseline | bitwise bad |
|------|-------:|--------------:|------------:|
| 现行 dual-write | 0.094592 ms | 1.000× | — |
| shared memory 暂存后 coalesced 写 | 0.102528 ms | **0.923×** | 0 |
| warp-group 重映射 + `uint2` permuted store | **0.082912 ms** | **1.139×** | 0 |

shared-transpose 虽然能物理顺序写，但多一次 `__syncthreads()` 与 shared 中转，原型
退化，直接否决。warp-group 方案不引入同步，plain_y/plain_perm/add_y/add_perm 全部
`bad_bits=0`。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `RMSNormTest.PlainRMSNormDualWriteMatchesStandardAndPermutedBitwise` | hidden=896/256 上 standard 与 permuted 输出均与标准路径逐 bit 一致 |
| `RMSNormTest.FusedAddRMSNormDualWriteMatchesStandardAndPermutedBitwise` | hidden=896/256/128 上 residual update、standard output 与 permuted output 均逐 bit 一致 |
| 既有拒绝路径 | 空指针、输出 alias、hidden_dim%128!=0 等拒绝测试保持通过 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 321**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **13/13 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 9 tests 覆盖两个 dual-write RMSNorm 与既有 FFI/lane/pair/helper 路径；memcheck `0 errors`，racecheck `0 hazards` |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS 对照 | baseline/final 只有 2 个预期 dual-write kernel 变化，其余 115/115 一致；测量 binary 与最终 build 117/117 一致 |

## 4. 真实模型 eager CUPTI device-time 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`。表中为 step median；
完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline | vecperm | delta |
|----|---------:|--------:|------:|
| FFN RMSNorm dualwrite | 84.026 μs/step | 65.841 μs/step | **-18.184 μs（1.276×）** |
| attention RMSNorm dualwrite | 68.624 μs/step | 53.090 μs/step | **-15.533 μs（1.293×）** |
| 两类 RMSNorm 合计 | 152.650 μs/step | 118.931 μs/step | **-33.718 μs（1.284×）** |
| gate/up laneinput epilogue | 447.599 μs/step | 452.119 μs/step | +4.520 μs |
| attention batch splitkv | 380.336 μs/step | 379.492 μs/step | -0.844 μs |
| down pairinput splitM2 | 295.430 μs/step | 295.587 μs/step | +0.156 μs |
| step kernel duration 算术和 | 1902.471 μs | 1870.420 μs | **-32.051 μs（-1.68%）** |

kernel 数保持 **199 → 199/step**。gate/up +4.5 μs 与 oproj +1.6 μs 等非目标段波动
按噪声处理，不作因果声明。

### B=4

| 段 | baseline | vecperm | delta |
|----|---------:|--------:|------:|
| FFN RMSNorm dualwrite | 82.817 μs/step | 66.448 μs/step | **-16.369 μs（1.246×）** |
| attention RMSNorm dualwrite | 69.841 μs/step | 53.871 μs/step | **-15.970 μs（1.296×）** |
| 两类 RMSNorm 合计 | 152.658 μs/step | 120.319 μs/step | **-32.339 μs（1.269×）** |
| step kernel duration 算术和 | 1589.555 μs | 1559.234 μs | **-30.321 μs（-1.91%）** |

kernel 数保持 **198 → 198/step**。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 vecperm 更快。

### B=8

main 6 轮 delta：`-4.024%, -1.535%, +0.366%, +4.208%, -0.204%, -3.922%`，median
-0.869%、mean -0.852%、4/6 轮为负。

追加 extra 4 轮 delta：`-0.787%, +0.203%, -2.575%, -1.339%`。合并 10 轮：
**median -1.063%、mean -0.961%、7/10 轮为负**、range `-4.024%..+4.208%`。
wall 噪声大于收益幅值，单轮 +4.2% 属系统噪声；方向与 eager CUPTI -1.68% 一致，
但不把 median 当精确物理收益。

### B=4

6 轮 delta：`-4.863%, +1.533%, +1.466%, -0.541%, -4.443%, -2.234%`，median
**-1.388%**、mean -1.514%、4/6 轮为负、range `-4.863%..+1.533%`。方向与 eager
-1.91% 一致，同样受本机噪声影响。

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。

## 6. codegen 与资源对照

| kernel | baseline regs | vecperm regs | stack/local |
|--------|--------------:|-------------:|-------------|
| plain `rmsnorm_dualwrite` | 40 | 40 | 0 / 0 |
| `add_rmsnorm_inplace_dualwrite` | 31 | 40 | 0 / 0 |

新 output 阶段让每 warp 持有 4 个 half 并打包 `uint2`；add dual-write register count
31→40，但 grid 只有 batch 个 block（B=8 时8 blocks），occupancy 不受限。静态 instruction
line 512→528 / 576→584 只作为 codegen 上下文；实测 kernel duration 反而下降，说明
关键收益来自 permuted store 合并与访问形态，而非静态指令数。其余 115 个 device
function normalized SASS 全部未变。

## 7. 实现取舍与边界

- **不做 shared memory 中转**：原型已证明额外 barrier/shared 成本超过 coalesced
  写收益（0.923×），否决。
- **只改 output 阶段**：sum-of-squares 与 residual update 的线程映射、累加顺序、
  warp 归约完全不变，保证逐 bit 一致；不能为向量 load 改 sum 阶段。
- **只覆盖 dual-write fast path**：plain `rmsnorm`/`rmsnorm_inplace`/`add_rmsnorm_inplace`
  非 dual-write kernel、prefill 与非 conforming shape 均不变；standard 输出仍是权威。
- **uint2 对齐由既有 contract 保证**：`hidden_dim%128==0`，row/group 偏移均为 256B
  倍数，`4*lane` 为 8B 对齐；非 conforming 仍拒绝并 fallback。
- **wall 证据弱于 device-time**：设备时间确定性强（两个 kernel 1.27–1.30×），但每步
  仅节省约32 μs，wall 噪声更大；报告同时给出10轮 B=8 与6轮 B=4 的全部范围。
- **收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12/门控与当前编译器生成
  代码；不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。**

## 8. 重访触发

- 若 batch 增大或 grid 不再只有少量 blocks，add dual-write 31→40 regs 的 occupancy
  影响需要重测。
- 若未来把 RMSNorm 与 QKV/gate-up GEMV 融合、或改变 dual-write 布局契约，必须重新
  评估本 output 映射与 bitwise 门禁。
- 若 hidden_dim 非128倍但未来要支持 dual-write，需要独立 tail 对齐/bitwise 方案。
- 若继续优化 RMSNorm，下一步应转向减少 kernel 边界/融合，而不是重复 store 形态或
  shared-transpose 方向。

## 9. 数据索引

- 分析汇总：`data/2026-12-24-rmsnorm-dualwrite-vector-permuted-store/analysis-output.txt`
- isolated prototype：`bench_rmsnorm_vecperm_prototype.cu`、`bench_rmsnorm_shared_transpose_prototype.cu`、
  `vecperm-output.txt`、`shared-transpose-output.txt`、对应 `*-resource-usage.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner 与分析脚本：`measure_paged_batch_wall_paired.py`、`analyze_rmsnorm.py`、
  `analyze_wall.py`、`compare_sass_normalized.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz` 与对应 `.out`
- production wall：`paged-batch-wall-b8.jsonl`、`paged-batch-wall-b8-extra.jsonl`、
  `paged-batch-wall-b4.jsonl`、`wall-b{4,8}-analysis.txt`、
  `wall-b8-combined-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `rmsnorm-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-wall-measured-vs-final.txt`、
  `sass-attrib-measured-vs-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
