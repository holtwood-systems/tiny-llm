# 2026-12-24 RTX 5070 Ti：down projection 输入 lane-permutation

> 本报告记录把 FFN down projection 的 small-M decode 输入按权重同一 lane 置换布局
> 重新打包，从而把每个 lane 的 4 次标量 activation load 改为一次 8-byte 向量 load 的
> 数值契约、正确性门禁、原型与真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、
> Qwen2.5-0.5B Q4_K_M、固定合成 prompt448 batch workload 与 cc12 fast path。最终只启用
> M=4/8：B=8 production CUDA Graph wall median -14.57%，B=4 median -8.80%；M=1/2 的真实模型
> 配对证据为负或不稳定，已明确排除。**

> **后续更新（同日）：** production fast path 的独立 pack 节点已由 gate/up+SiLU
> producer 双写消除；独立 pack 仍保留为 fallback。本文仍准确记录首次两段式落地的
> 对照证据与 M=1/2 排除依据，但“每层一个 pack”不再是当前 Qwen production fast path
> 的最终形态。后续证据见
> [gate/up 双写 lane-permuted down input](2026-12-24-rtx5070ti-gateup-dualwrite-lane-layout.md)。
> 同一置换思想此后也由独立的 attention producer 双写契约接入 o projection，见
> [o projection input lane-permutation](2026-12-24-rtx5070ti-oproj-input-lane-permutation.md)。

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `5452375`（gate/up+SiLU epilogue 已落地）；对照二进制由该提交的 clean worktree 构建 |
| fused | 本补丁工作树；除 down input lane-permutation 外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-down-input-lane-permutation/` |
| 机器限制 | 不能锁频；production 测量交替 base/fused 进程顺序以降低慢速时钟漂移偏差 |

## 2. 数值契约与生产门控

既有 fast permuted small-M down kernel 中，一个 warp 负责一个输出列。为保持 bitwise，
lane L 在 128-k 组 g 内仍必须按逻辑 `k=L+32*(4g+j)`、`j=0..3` 升序累加。权重已经按
`transpose_int8_permuted` 的列内置换布局存放，因此每 lane 可一次 uint32 取得 4 个
权重字节；但 standard input 中这 4 个 k 相隔 32 half，只能做 4 次标量 load。

本批改动不改变任何数学值，只增加一个 activation 布局副本：

1. `w8a16_pack_input_lane_permuted` 把 standard `[M,K]` `ffn_gate` 纯复制到
   `ffn_gate_perm`：`output[m*K+pos(k)] = input[m*K+k]`，其中 `pos(k)` 与权重的
   列内 lane 置换相同。pack 不改 half bit，也不覆写原 input。
2. `w8a16_matmul_laneinput_permuted_residual` 从 permuted input 用一次 8-byte load
   取得同一 lane 的 4 个 activation。lane-k 子集、j 升序累加、scale 选择、warp 树归约、
   GEMV half round、residual fp32 add 与最终 half round 全部与既有
   `w8a16_matmul_permuted_residual` 相同。

因此 fused 链路与 “standard input residual GEMV” 逐位一致；pack 自身也必须与 host
布局参考逐位一致。生产只在以下条件全部成立时启用：

- cc major 12；
- **M∈{4,8}**；
- K%128==0 且 group_size%128==0；
- standard/permuted 权重与 scale 指针齐全。

M=1/2、prefill 大 M、非 conforming layout、缺指针或非 cc12 回退既有 standard-input
permuted residual；再不行回退 matmul+add。因为原 `ffn_gate` 保持 standard layout，
即使 pack 已成功而 laneinput kernel 拒绝，fallback 也不会读到错误布局。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.LaneInputPermutedResidualMatchesStandardChainBitwise` | M=4/8、生产形状 K=4864/N=896/gs=128 及附加形状：pack-vs-host bitwise、residual fused-vs-standard-chain bitwise 全一致 |
| `W8A16MatMulTest.LaneInputPermutedResidualRejectsNonConforming` | M=1/2/3、gs=64、K=96、空指针均拒绝；pack 的 K 非 128 对齐与空指针也拒绝 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **304/304 passed**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | 7/7 passed，包括 paged-vs-contiguous、scalar/batch graph 等价与 `InferenceEngineTest.CudaGraphsGenerateMatchesNonGraph`（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck | 3/3 passed，`ERROR SUMMARY: 0 errors`（`sanitizer-memcheck.txt`） |
| targeted `compute-sanitizer` racecheck | 3/3 passed，`0 hazards`（`sanitizer-racecheck.txt`） |
| FFI strategy 1 batch eager CUPTI checksum | B=2/4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |

## 4. 原型 cold-weight CUDA Graph 结果

原型 harness 沿用每层独立权重切片的 cold-weight CUDA Graph 口径。`v6_permvec4` 是
现行 standard-input bitwise kernel；`v9_permvec4_inputp` 不计布局生成成本；
`v10_pack_plus_inputp` 把每层一个独立 pack kernel 计入 chain。median per-kernel：

| shape | v6 standard input | v9 input-permuted | v10 含 pack | v6/v10 |
|-------|------------------:|------------------:|------------:|-------:|
| down M=1 | 8.631 μs | 7.451 μs | 7.995 μs | 1.080× |
| down M=2 | 13.314 μs | 8.691 μs | 9.463 μs | 1.407× |
| down M=4 | 17.678 μs | 14.108 μs | 14.861 μs | 1.189× |
| down M=8 | 33.777 μs | 19.831 μs | 20.644 μs | **1.636×** |
| oproj M=8 | 6.487 μs | 3.710 μs | 4.453 μs | 1.456× |
| oproj+down combo M=8 | 20.625 μs | 12.420 μs | 13.161 μs | 1.567× |

v9 在所有验证形状 `bad_bits=0`。这说明布局方案本身可以保持 bitwise，并且 down M=8
的上限收益很大。但原型同时高估了小 M 的生产价值：真实模型中 input 更热、pack graph
节点与其他 kernel 上下文不同。第 5 节的生产归因因此比本表更重要；不能拿 v10 的
M=1/2 结果直接作为启用依据。

## 5. 真实模型 batch eager CUPTI 归因与 M 门控选择

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 10 decode step；归因进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。B=2 行是未按 M 裁剪前的诊断实现（M=1/2/4/8 都启用）；B=4/8 行是裁剪后最终二进制复测。由于最终路径在 M=4/8 完全相同，两者可直接比较：

| batch | standard down residual | laneinput GEMV | pack | laneinput+pack / standard | step total delta |
|------:|-----------------------:|---------------:|-----:|--------------------------:|-----------------:|
| B=2 | 328.390 μs/step | 347.107 μs/step | 31.640 μs/step | **0.867×（退化）** | **+3.46%** |
| B=4 | 573.563 μs/step | 359.301 μs/step | 33.103 μs/step | **1.461×** | **-9.00%** |
| B=8 | 1115.495 μs/step | 598.099 μs/step | 36.546 μs/step | **1.757×** | **-14.48%** |

B=2 的关键事实不是 pack：laneinput GEMV 本身（347.107 μs）也已经慢于
standard-input residual（328.390 μs）。因此不能把“减少 input load 指令”当成普遍
必然收益；在小 M、真实 cache/调度上下文中它至少不成立。本文不进一步推测微架构因果，
只按实测关闭 M=1/2。

B=8 中其他主要段基本不变：attention 436.935→435.929 μs，gate/up+SiLU
584.911→585.041 μs，o projection 230.631→230.235 μs，QKV 292.623→292.496 μs，
lmhead 467.288→467.099 μs。kernel 数从 198 增至 222/step（每层多一个 pack），
但 total device time 仍下降约 484 μs。这说明“kernel 数更少”不是绝对目标；在内存
主导的 batch GEMV 中，多一个小的布局 kernel 可以换来大得多的主 kernel 收益。

## 6. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序跑 4 轮。下列数值是
裁剪后最终二进制的复测（若与诊断数据略有差异，以本表为准）：

| batch | round deltas（负值表示 fused 更快） | median |
|------:|-----------------------------------|-------:|
| B=8 | -13.71%, -15.85%, -14.62%, -14.52% | **-14.57%**（范围 -15.85%..-13.71%） |
| B=4 | -6.78%, -9.81%, -8.44%, -9.17% | **-8.80%**（范围 -9.81%..-6.78%） |

两个 batch 四轮方向均为负，且所有进程 final checksum 一致（B=8 为
`2089185515900879988`，B=4 为 `531360645431241568`）。B=4 wall median 与 eager
device-time total delta（-9.00%）非常接近；B=8 也落在同一量级。

## 7. M=1/2 负证据

B=2 production graph wall 与 eager CUPTI 同向退化：wall 四轮 delta
+6.34%/+0.10%/+2.71%/+2.86%，median **+2.78%**。因此 final dispatch 不启用 M=2。

B=1 使用 `tiny_llm_bench` continuous KV CUDA Graph paired bench（每轮 8 次、每次
64 token）。诊断实现 median 为 short +1.04%、long +1.71%；虽然这接近本机噪声 floor，
但没有任何一轮显示稳定收益，且 pack 每层增加一个 graph 节点。结合 M=1 原型上限仅
约 1.08×，最终不启用 M=1。最终二进制在 M=1/2 应回到 standard-input residual 路径；
这不是性能声明，只是保守回退。最终二进制 B=2 eager attribution 已确认 kernel 数回到
198/step，且没有任何 pack/laneinput kernel（`attrib-paged-b2-fused-final.csv.gz`）。

## 8. 实现取舍与边界

- 首次落地选择独立 pack，而不是让 gate/up+SiLU epilogue 直接写 permuted layout。
  直接写能省 24 个 pack 节点，但会让 `ffn_gate` 的布局依赖下游 fast path 是否成功，
  fallback 不再无损，调试可见性也下降。pack 成本已计入本文所有生产收益。后续双写
  方案保留 standard output，因此消除了 production fast path 的 pack，见文首后续更新。
- `ffn_gate_perm` 只在共享 `LayerWorkspace` 中按 small-M 上限 8 行分配一份；Qwen2.5-0.5B
  约 76 KiB，不按 24 层复制。prefill 不复制大 scratch。
- o projection 的 prototype M=8 也有潜在收益，但 `attn_buf` producer/consumer 边界
  不同，当前未接线；本文所有生产数字只来自 down projection。
- raw `ffn_gate` standard layout 保持可见，调试语义没有因 fast path 成功而改变。
- 没有运行时开关；base/fused 对比依赖两个二进制，回滚粒度是整批改动。
- B=4 wall 的轮间幅度比 B=8 更分散；B=8 是最强证据。两者都不能外推到其他 batch、
  模型、GPU、自然文本 serving 或混合 prefill/decode 负载。

## 9. 重访触发

- 删除 pack 节点已由后续双写方案完成；若要进一步只写 permuted、省略 standard store，
  必须先重新定义 gate/up+SiLU 输出布局契约与 fallback 语义。
- 若要启用 oproj input permutation、新架构、非 2 幂 batch 或更大 batch，必须重新做
  bitwise、CUPTI 与 production paired wall。
- 若未来编译器/generated code 改变 standard-input kernel 的 load 向量化行为，M=4/8
  门控也应重测。
- 不应仅凭本原型重开 M=1/2；必须有真实模型 eager attribution 与 production wall 双重
  正证据。

## 10. 数据索引

- 分析汇总：`data/2026-12-24-down-input-lane-permutation/analysis-output.txt`
- 原型 harness：`bench_smallm_inputperm_pack.cu`、`bench_smallm_inputperm_pack_m1.cu`
- 原型结果：`inputperm-pack-result.csv`、`inputperm-pack-m1-result.csv`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`、`measure_tinybench_paired.py`
- eager attribution：`attrib-paged-b{2,4,8}-{base,fused}.csv.gz`
- production wall：`paged-batch-wall.jsonl`、`paged-batch-wall-b4.jsonl`、`paged-batch-wall-b2.jsonl`
- B=1 负证据：`tinybench-short.jsonl`、`tinybench-long.jsonl`
- SHA256 登记：`data/SHA256SUMS`
