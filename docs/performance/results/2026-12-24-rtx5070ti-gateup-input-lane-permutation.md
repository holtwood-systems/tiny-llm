# 2026-12-24 RTX 5070 Ti：gate/up 输入 lane-permutation

> 本报告记录把 fused residual add+RMSNorm 的输出双写为 standard `norm_output` 与
> lane-permuted `norm_output_perm`，并让 fused gate/up+SiLU small-M kernel 直接消费后者的
> 实现、数值契约与真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、
> 固定合成 prompt448 paged batch workload、cc12 fast path 与当前 nvcc 13.3 生成代码。
> B=8 production CUDA Graph wall 6 轮全部为负，median -3.089%；B=4 四轮全部为负，
> median -3.017%。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `a8a6c19`（batch o projection input lane-permutation 已落地） |
| fused | 本补丁工作树；除 RMSNorm dual-write、laneinput gate/up+SiLU 与 batch 接线外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-gateup-input-lane-permutation/` |
| 机器限制 | 不能锁频；production 测量交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

性能测量 binary 编译于 whitespace formatting 与最后的 host-side exact-start alias
validation 之前；这些改动不改变 conforming production path 或 device 语义。
`sass-gateup-input-comparison.txt` 记录测量前与最终 post-format build 中新增 laneinput
gate/up kernel、dual-write RMSNorm kernel 的 SASS 均逐字节一致，因此表中 GPU 性能数据
对应最终 GPU 代码。该文件同时记录 baseline 既有 gate/up、QKV、down/oproj laneinput
kernel 的最终 SASS 与 baseline 一致，新增代码没有改变这些 fallback/fast-path kernel。

## 2. 设计约束与数值契约

o projection input lane-permutation 已证明 producer 双写契约可以在生产 wall 中闭合。
gate/up 是下一条相似但不能直接外推的线索：它的 input `norm_output` 在 batch decode 中由
`add_rmsnorm_inplace` 唯一生成，随后只被 FFN gate/up projection 消费；边界同样窄，
但 gate/up kernel 已经在同一 warp 中读取两条权重流，input load 的相对收益可能更小。
旧笔记否决的是 input preload/manual pipeline，不是 layout 向量 load。

最终实现保留 standard 输出并新增纯布局副本：

1. `add_rmsnorm_inplace` 的 standard `norm_output[row,i]` 语义不变，仍是所有 fallback
   的权威输入。
2. 新 dual-write 入口把同一个已 round 的 normalized half bit 再写入
   `norm_output_perm[row,pos(i)]`，其中
   `pos(i)=(i&~127)|((i&31)<<2)|((i>>5)&3)`。permuted 写不参与 residual add、
   sum-of-squares、RMS reduction 或 normalize 算术。
3. dual-write RMSNorm 入口要求 `hidden_dim%128==0`、输入/输出指针齐全且两个输出不 alias；
   否则返回 false，transformer 回退原单写 kernel。
4. 新增 laneinput fused gate/up+SiLU kernel：lane-k 子集、j 升序累加、warp 树归约、
   GEMV half round、SiLU-mul epilogue 与既有 standard-input kernel 完全相同；差异只是
   每 lane 用一次 8-byte load 取得 128-k 组内 4 个 activation。kernel 仍可选双写
   standard `ffn_gate` 与 lane-permuted `ffn_gate_perm`，供已落地的 down laneinput
   residual 消费。
5. transformer 只在 `forwardPagedBatch`、cc12、M∈{4,8}、hidden_dim%128==0、w1/w3
   group_size 相同且为 128 倍数、原始/转置 weight/scale 指针齐全时请求并消费
   `norm_output_perm`。prefill、scalar decode、M=1/2、非 cc12、非 conforming shape 都
   保持 standard input。
6. 不做“独立 pack `norm_output` + laneinput”的 production fallback。gate/up 的 K 只有
   896，新增每层 pack 节点更可能吃掉净收益；producer 本来就必须写 `norm_output`，
   双写是纯布局副本。任一 fast path 失败都直接回退 standard input。

为避免重扰已验证的 standard-input gate/up codegen，laneinput kernel 是独立 instantiation；
这不是源码审美上的复制偏好，而是沿用上两个里程碑对 nvcc 13.3/sm_120 codegen 脆弱性的
保守工程约束。最终 SASS 对照确认既有 standard kernel 未变。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `RMSNormTest.FusedAddRMSNormDualWriteMatchesStandardAndPermutedBitwise` | hidden update 与 standard norm output 均和 separate add+RMSNorm bitwise 一致；permuted output 与 host permutation bitwise 一致 |
| `RMSNormTest.FusedAddRMSNormDualWriteRejectsNonConforming` | null、输出 alias、hidden_dim 非 128 对齐均拒绝 |
| `W8A16MatMulTest.GateUpSiluLaneInputEpilogueMatchesStandardChainBitwise` | M=4/8、生产 gate/up 形状 K=896,N=4864,gs=128 及附加形状的 standard/permuted output 均与 standard-input projection+SiLU chain bitwise 一致；单写 laneinput 奇数 N 尾块也通过 |
| `W8A16MatMulTest.GateUpSiluLaneInputRejectsNonConforming` | M=1/2/3、非 conforming K/group_size、null、第二输出缺失或 alias 均拒绝 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **309/309 passed**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **10/10 passed**，包括真实模型 CUDA Graph equivalence、paged-vs-contiguous、scalar/batch graph、RMSNorm dual-write 与 laneinput gate/up bitwise（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | memcheck `0 errors`，racecheck `0 hazards`（`sanitizer-memcheck.txt` / `sanitizer-racecheck.txt`） |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS/resource 对照 | standard/laneinput M=8 dual-write gate/up 均 48 regs；standard 静态形态为 34 个 `LDG.E.U16` + 2 个权重 `LDG.E`，laneinput 为 8 个 `LDG.E.64` + 2 个 `LDG.E.U16` + 2 个权重 `LDG.E`；既有 kernel SASS 不变（`sass-gateup-input-comparison.txt`） |

## 4. isolated prototype 与 eager CUPTI device-time 归因

`bench_gateup_laneinput_prototype.cu` 先用 24 组不同 gate/up 权重构造冷权重 CUDA Graph；
它排除 producer 双写成本，只用于判断 kernel-only upper bound。三次运行中 standard 为
0.512–0.518 ms、laneinput 为 0.425–0.433 ms，约 **1.19–1.20×**。这不是生产结论，
但与真实模型 B=8 kernel-only median **1.201×** 一致。

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| attention | 423.882 μs/step | 425.350 μs/step | +1.467 μs |
| oproj laneinput | 141.540 μs/step | 142.633 μs/step | +1.093 μs |
| standard add+RMSNorm | 83.473 μs/step | 0 | -83.473 μs |
| dual-write add+RMSNorm | 0 | 85.679 μs/step | +85.679 μs |
| standard-input gate/up+SiLU | 536.939 μs/step | 0 | -536.939 μs |
| laneinput gate/up+SiLU | 0 | 446.930 μs/step | +446.930 μs |
| down laneinput residual | 596.014 μs/step | 597.341 μs/step | +1.327 μs |
| step kernel duration 算术和 | 2657.188 μs | 2578.675 μs | **-78.512 μs（-2.95%）** |

kernel 数保持 **198 → 198/step**：24 个 standard-input gate/up kernel 被 24 个 laneinput
kernel 替换，24 个 single-write add+RMSNorm kernel 被 24 个 dual-write kernel 替换，没有
新增 pack 节点。kernel-only median gate/up 加速比约 **1.201×**；producer dual-write 的
实测增量只有约 **+2.2 μs/step**，远小于 gate/up 节省的约 90 μs/step。attention、oproj、
down、QKV 的 ±1 μs 级变化不作因果声明。

### B=4

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| standard add+RMSNorm | 83.600 μs/step | 0 | -83.600 μs |
| dual-write add+RMSNorm | 0 | 82.849 μs/step | +82.849 μs |
| standard-input gate/up+SiLU | 367.981 μs/step | 0 | -367.981 μs |
| laneinput gate/up+SiLU | 0 | 341.588 μs/step | +341.588 μs |
| step kernel duration 算术和 | 1745.218 μs | 1717.983 μs | **-27.236 μs（-1.56%）** |

B=4 kernel-only gate/up 加速比约 **1.077×**，明显小于 B=8；这符合 input load 在更小
batch 下占比更低的直觉，但本文不把它解释为普遍 scaling law。dual-write producer 在
B=4 的 median 反而 -0.750 μs/step，只能说明其成本低于本测量噪声，不能声称负成本。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 laneinput
更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 6 | -1.343%, -3.423%, -3.808%, -2.755%, -4.254%, -2.269% | **median -3.089%** / mean -2.975% |
| B=4 | 4 | -1.293%, -4.388%, -1.646%, -4.899% | **median -3.017%** / mean -3.056% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 是主证据：6/6 轮为负，范围 -4.254%..-1.343%，方向稳定但
幅值仍有明显机器噪声。B=4 四轮也全部为负，但 eager device-time 收益较小且 wall 的
进程顺序效应可见，因此只作为同向支持证据，不把 median 当成精确收益。

## 6. 实现取舍与边界

- **保留 standard `norm_output` 是核心正确性设计。** 只写 permuted 可以少一份 store，
  但会让 prefill/fallback/调试路径依赖下游 gate/up fast path 是否成功。
- **只覆盖 paged batch decode 的 FFN 输入。** prefill、scalar decode、continuous KV 与
  M=1/2 不启用；第一层 attention RMSNorm → QKV input 也不在本文范围内。
- **kernel 数没有减少。** 本优化的收益来自 memory/instruction shape，而不是减少 graph
  node；评价时必须看 wall/device time，不能只看 kernel count。
- **M=4/8 的收益差异真实存在。** B=8 kernel-only 约 1.201×，B=4 约 1.077×；更小 M
  不启用。即使 producer 双写几乎免掉 pack 成本，也不能自动外推 M=1/2。
- **独立 kernel 复制是刻意的编译器隔离。** standard-input kernel 的 SASS 与 baseline
  完全一致；laneinput kernel 单独承担新 input layout，避免把既有 fallback 性能绑到
  nvcc 13.3 的上下文敏感调度。
- **scratch 成本很小。** `norm_output_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 为
  8×896 half ≈ 14 KiB，不按 24 层复制，也不按 prefill 全序列分配。
- 收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器生成代码；
  不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。

## 7. 重访触发

- 若要启用 M=1/2，必须单独测量对应形状的 laneinput gate/up 与 production wall；不能
  只因 producer 双写免掉 pack 就自动启用。
- 若继续优化 QKV input load，需要为第一层 attention RMSNorm producer 建立独立的
  standard+permuted 双写契约，并处理 QKV 三矩阵 fused consumer；不能复用本文 FFN
  input 的证据。
- 若未来编译器改变 laneinput/standard kernel codegen，或修改 RMSNorm、SiLU-mul 算术，
  必须重跑 bitwise、sanitizer、eager attribution 与 paired wall。
- 若出现非 batch decode 也值得 laneinput 的 workload，需要另建 producer 双写或 pack
  成本模型；本文不覆盖该路径。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-gateup-input-lane-permutation/analysis-output.txt`
- isolated prototype：`bench_gateup_laneinput_prototype.cu`、`prototype-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz`
- production wall：`paged-batch-wall-b8.jsonl`（6 rounds）、`paged-batch-wall-b4.jsonl`
  （4 rounds）
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-gateup-input-comparison.txt`；格式回归对照：`format-check.txt`
- SHA256 登记：`data/SHA256SUMS`
