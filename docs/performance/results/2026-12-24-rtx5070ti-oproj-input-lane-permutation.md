# 2026-12-24 RTX 5070 Ti：o projection 输入 lane-permutation

> 本报告记录把 batch fused split-KV attention 的输出双写为 standard `attn_buf` 与
> lane-permuted `attn_buf_perm`，并让 o projection small-M GEMV 直接消费后者的实现、
> 数值契约与真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、
> 固定合成 prompt448 paged batch workload、cc12 fast path 与当前 nvcc 13.3 生成代码。
> B=8 production CUDA Graph wall 8 轮全部为负，median -3.531%；B=4 四轮全部为负，
> median -3.890%。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden/q_dim 896，intermediate 4864） |
| baseline | `4154dc1`（gate/up+SiLU 双写 lane-permuted down input 已落地） |
| fused | 本补丁工作树；除 attention dual-write、non-residual laneinput GEMV 与 batch 接线外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-oproj-input-lane-permutation/` |
| 机器限制 | 不能锁频；production 测量交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

性能测量 binary 编译于最后补入 host-side alias validation 与 whitespace formatting 之前；
这些改动不改变 device 语义。`final-device-cubin-comparison.txt` 记录原测量 binary 与最终
post-format binary 提取的全部 device cubin 均 byte-identical，因此表中 GPU 性能数据对应
最终 GPU 代码。

## 2. 设计约束与数值契约

down input lane-permutation 的 prototype 已显示 o projection M=8 也有 upper bound：
现行 small-M GEMV 约 6.487 μs、input-permuted 约 3.710 μs。当时未接生产的原因不是
GEMV bitwise 不能闭合，而是 `attn_buf` 的 producer/consumer 边界不同。本次只利用
paged batch decode 中一个窄边界：batch fused split-KV attention 的 combine epilogue
唯一写 `attn_buf`，随后 o projection 读取它；prefill、逐行 fallback 与 continuous KV
不在本契约内。

最终实现保留 standard 输出并新增纯布局副本：

1. attention combine 仍把输出写入 standard `attn_buf[row,e]`；该 buffer 是所有
   fallback 的权威输入。
2. 仅当调用方使用新的 batch fused dual-write 入口时，同一个 half bit 再写入
   `attn_buf_perm[row,pos(e)]`，其中
   `pos(e)=(e&~127)|((e&31)<<2)|((e>>5)&3)`。permuted 写不参与 combine 算术。
3. dual-write attention 入口要求 `num_q_heads*head_dim%128==0`、第二输出非空且不与
   standard output 相同；否则防御性拒绝发射。旧单写入口继续存在。
4. 新增 non-residual `w8a16_matmul_laneinput_permuted`：主循环沿用已验证的
   lane-k 子集、j 升序累加与 warp 树归约；差异只是用一次 8-byte input load 取得
   128-k 组内 4 个 activation，并在 epilogue 写独立 projection output。
5. transformer 只在 `use_batch_attention` 实际成立且 o projection candidate 全部满足时
   消费 `attn_buf_perm`。candidate 包括 cc12、M∈{4,8}、q_dim%128==0、
   group_size%128==0、weight/scale 转置指针齐全。逐行 fallback、prefill、非 cc12、
   M=1/2 与非 conforming shape 都仍走 standard `w8a16_matmul_permuted`。
6. 不复用 down 的 residual laneinput kernel：attention sublayer 的
   `add_rmsnorm_inplace` 必须读取独立 projection output、更新 hidden 并生成 FFN
   RMSNorm 输入；直接把 o projection 加进 hidden 会跳过该契约。

与 down 不同，本方案没有保留“独立 pack + laneinput”的 production fallback。原因很直接：
o projection 的 K 只有 896，收益规模小，每层新增 pack 节点更可能吃掉净收益；而 fast
batch attention 本身就是唯一 producer，双写成本很低。任何 fast path 失败都直接回退
standard output，不需要先生成 permuted scratch。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.LaneInputPermutedNonResidualMatchesStandardChainBitwise` | M=4/8、生产 oproj 形状 K=896,N=896,gs=128 及附加形状均与 standard-input chain bitwise 一致 |
| `W8A16MatMulTest.LaneInputPermutedResidualRejectsNonConforming` | non-residual API 对 M=1/2/3、非 conforming K/group_size、null 与 output/input alias 均拒绝 |
| `SplitKvBatchTest.BatchedPagedSplitKvMatchesRowwiseKernels` | batch fused dual-write standard output 与逐行 kernel bitwise 一致；permuted output 与 host permutation bitwise 一致；测试 q_stride=256，覆盖两个 128 lane-permutation 组 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **305/305 passed**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **9/9 passed**，包括 paged-vs-contiguous、scalar/batch graph 等价、batch fused dual-write 与 laneinput bitwise（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | memcheck `0 errors`，racecheck `0 hazards`（`sanitizer-memcheck.txt` / `sanitizer-racecheck.txt`） |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 attention resource 对照 | 旧单写 fused batch kernel 66 regs；新 `<true,false>` 单写仍 66 regs；production `<true,true>` dual-write 为 64 regs（`sass-attention-resources.txt`） |

## 4. eager CUPTI device-time 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在
`analysis-output.txt`。

### B=8

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| attention | 434.658 μs/step | 425.465 μs/step | -9.193 μs |
| standard oproj | 230.522 μs/step | 0 | -230.522 μs |
| laneinput oproj | 0 | 139.581 μs/step | +139.581 μs |
| gate/up+SiLU | 535.887 μs/step | 535.271 μs/step | -0.616 μs |
| down laneinput residual | 596.004 μs/step | 595.191 μs/step | -0.813 μs |
| step kernel duration 算术和 | 2758.044 μs | 2658.444 μs | **-99.600 μs（-3.61%）** |

kernel 数保持 **198 → 198/step**：24 个 standard oproj kernel 被 24 个 laneinput
oproj kernel 替换，attention kernel 数不变，没有新增 pack 节点。kernel-only median
oproj 加速比约 **1.652×**。

attention 段在承担额外 permuted store 的同时实测略快。本文不把它解释为“额外写免费”：
static resource 对照显示 production dual-write instantiation 为 64 regs，而旧单写和新
`<true,false>` 单写为 66 regs；这提示 nvcc codegen shape 改变，但静态资源计数不是因果
证据。更稳健的结论是：在当前编译器/GPU/workload 上，attention 双写没有抵消 oproj
GEMV 收益。

### B=4

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| attention | 262.024 μs/step | 251.137 μs/step | -10.887 μs |
| standard oproj | 132.997 μs/step | 0 | -132.997 μs |
| laneinput oproj | 0 | 97.818 μs/step | +97.818 μs |
| step kernel duration 算术和 | 1786.483 μs | 1744.278 μs | **-42.205 μs（-2.36%）** |

B=4 kernel-only oproj 加速比约 **1.360×**。与 B=8 一样，kernel 数不变且 checksum
完全一致。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 laneinput
更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 8 | -1.652%, -0.790%, -5.932%, -1.227%, -3.548%, -3.514%, -3.685%, -5.607% | **median -3.531%** / mean -3.244% |
| B=4 | 4 | -5.470%, -3.169%, -4.611%, -2.710% | **median -3.890%** / mean -3.990% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 是主证据：8/8 轮为负，但 delta 从 -0.790% 到
-5.932%，说明本机噪声/时钟漂移仍不可忽视；不能把 mean 当成稳定点估计。B=4 四轮也
全部为负，且幅值大于 eager device-time delta。本文只把它作为同向支持证据，不解释成
“小 batch 收益必然更大”。

## 6. 实现取舍与边界

- **保留 standard `attn_buf` 是核心正确性设计。** 只写 permuted 可以少一份 store，但会
  让所有 fallback、非 conforming shape 与调试路径依赖下游 fast path 是否成功。
- **只有 batch fused split-KV paged decode 命中。** continuous KV、legacy gather、逐行
  paged fallback、two-phase batch combine 与 prefill 都不写 `attn_buf_perm`，也不会消费它。
- **M=1/2 仍不启用。** 本次 producer 双写消除了 pack 成本，但 down 里程碑已证明小 M
  的 isolated prototype 不能外推；若要重开 M=1/2，必须独立证明对应 laneinput GEMV 在
  真实模型 eager attribution 与 production wall 中都不退化。
- **attention codegen 差异需要保守表述。** production dual-write kernel register count
  低于旧单写，但这只是静态编译结果；本文收益结论只依赖 paired wall 与 CUPTI 实测，
  不从寄存器数推断因果。
- **scratch 成本很小。** `attn_buf_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 为
  8×896 half ≈ 14 KiB，不按 24 层复制，也不按 prefill 全序列分配。
- 收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器生成代码；
  不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。

## 7. 重访触发

- 若要启用 M=1/2，必须单独测量对应形状的 laneinput GEMV 与 production wall；不能只因
  producer 双写免掉 pack 就自动启用。
- gate/up input load 已由
  [后续 lane-permutation 报告](2026-12-24-rtx5070ti-gateup-input-lane-permutation.md)
  独立闭合。若继续优化 QKV input load，仍需要为第一层 attention RMSNorm producer 与
  三矩阵 consumer 建立独立的 standard+permuted 双写契约；不能复用 `attn_buf` 或 FFN
  input 的证据。
- 若未来编译器改变 attention dual-write codegen，或修改 split-KV combine 算术，必须
  重跑 bitwise、sanitizer、eager attribution 与 paired wall。
- 若出现 non-batch attention 也值得 laneinput 的 workload，需要另建 producer 双写或
  pack 成本模型；本文不覆盖该路径。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-oproj-input-lane-permutation/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz`
- production wall：`paged-batch-wall-b8.jsonl`（8 rounds）、`paged-batch-wall-b4.jsonl`
  （4 rounds）
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-attention-resources.txt`；测量二进制 provenance：`final-device-cubin-comparison.txt`；格式回归对照：`format-check.txt`
- SHA256 登记：`data/SHA256SUMS`
