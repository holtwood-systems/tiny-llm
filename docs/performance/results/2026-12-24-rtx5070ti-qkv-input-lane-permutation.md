# 2026-12-24 RTX 5070 Ti：QKV 输入 lane-permutation

> 本报告记录把第一层 attention RMSNorm 的输出双写为 standard `norm_output` 与
> lane-permuted `norm_output_perm`，并让 fused Q/K/V small-M kernel 直接消费后者的
> 实现、数值契约与真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、
> 固定合成 prompt448 paged batch workload、cc12 fast path 与当前 nvcc 13.3 生成代码。
> B=8 production CUDA Graph wall 6 轮全部为负，median -5.675%；B=4 两组共 8 轮
> median -0.834%，但 2/8 轮为正，只作为弱同向证据。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `02d3f00`（gate/up input lane-permutation 已落地） |
| fused | 本补丁工作树；除 plain RMSNorm dual-write、laneinput fused QKV 与 batch 接线外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-qkv-input-lane-permutation/` |
| 机器限制 | 不能锁频；production 测量交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `02d3f00` 的 `git archive` 快照独立编译；fused binary 来自当前工作树。
性能测量后只做过 whitespace formatting；`sass-qkv-input-comparison.txt` 记录测量 fused
binary 与最终 post-format build 中新增 laneinput QKV M=4/8、dual-write RMSNorm 的
normalized SASS 均一致，因此表中 GPU 性能数据对应最终 GPU 代码。该文件同时记录 baseline
既有 standard fused QKV M=4/8 kernel 的 normalized instruction stream 与当前 build 完全
一致；新增 laneinput instantiation 没有重扰 standard fallback 的 device code。

## 2. 设计约束与数值契约

gate/up input lane-permutation 已证明 producer 双写契约可以闭合。QKV 是相似但不能直接
外推的边界：`forwardPagedBatch` 中 plain `rmsnorm` 唯一生成 `norm_output`，随后 fused
Q/K/V projection 消费它；但 fused QKV kernel 把 q/k/v 列放入扁平 column space，每个
warp 只计算一个输出列，不像 gate/up 那样在同一 warp 读取两条权重流。旧笔记否决的是
input preload/manual pipeline，不是 layout 向量 load。

最终实现保留 standard 输出并新增纯布局副本：

1. plain `rmsnorm` 的 standard `norm_output[row,i]` 语义不变，仍是所有 fallback 的
   权威输入。
2. 新 `rmsnorm_dualwrite` 把同一个已 round 的 normalized half bit 再写入
   `norm_output_perm[row,pos(i)]`，其中
   `pos(i)=(i&~127)|((i&31)<<2)|((i>>5)&3)`。permuted 写不参与 sum-of-squares、
   RMS reduction 或 normalize 算术。
3. dual-write RMSNorm 入口要求 `hidden_dim%128==0`、输入/输出指针齐全且两个输出不
   alias；否则返回 false，transformer 回退原单写 kernel。
4. 新增 laneinput fused QKV small-M kernel：flat_col→operand 映射、lane-k 子集、
   j 升序累加、warp 树归约与最终 half round 均与既有 standard-input fused kernel
   相同；差异只是每 lane 用一次 8-byte load 取得 128-k 组内 4 个 activation。
   q/k/v 输出仍写 standard layout，后续 bias/RoPE/scatter epilogue 不变。
5. transformer 只在 `forwardPagedBatch`、cc12、M∈{4,8}、hidden_dim%128==0、wq/wk/wv
   group_size 相同且为 128 倍数、原始/转置 weight/scale 指针齐全时请求并消费
   `norm_output_perm`。prefill、scalar decode、M=1/2、continuous KV、非 cc12、非
   conforming shape 都保持 standard input。
6. 不做“独立 pack `norm_output` + laneinput QKV”的 production fallback。QKV 的 K 只有
   896，新增每层 pack 节点更可能吃掉净收益；producer 本来就必须写 `norm_output`，
   双写是纯布局副本。任一 fast path 失败都直接回退 standard input。

`norm_output_perm` 在 attention RMSNorm→QKV 与后续 FFN add+RMSNorm→gate/up 两个阶段
复用。该复用只依赖同一 CUDA stream 的 kernel 顺序：QKV consumer 必然在 FFN producer
覆写之前执行；它不表示 scratch 跨阶段持久有效。未来任何跨 stream/overlap 改动都必须
重审该所有权契约。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `RMSNormTest.PlainRMSNormDualWriteMatchesStandardAndPermutedBitwise` | hidden_dim 896/256 的 standard output 与现有单写 RMSNorm bitwise 一致；permuted output 与 host permutation bitwise 一致 |
| `RMSNormTest.PlainRMSNormDualWriteRejectsNonConforming` | null、输出 alias、hidden_dim 非 128 对齐均拒绝 |
| `W8A16MatMulTest.FusedQKVLaneInputIsBitwiseIdentical` | M=4/8、生产形状 K=896,q_dim=896,kv_dim=128,gs=128 及附加形状 K=512（含 n2=130 尾块）上 q/k/v 均与 standard-input fused QKV bitwise 一致 |
| `W8A16MatMulTest.FusedQKVLaneInputRejectsNonConforming` | M=1/2/3、非 conforming K/group_size、null、输出 alias input 均拒绝 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **0 failed out of 309**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **10/10 passed**，包括真实模型 CUDA Graph equivalence、paged-vs-contiguous、scalar/batch graph、plain RMSNorm dual-write 与 laneinput QKV bitwise（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | memcheck `0 errors`，racecheck `0 hazards`（`sanitizer-memcheck.txt` / `sanitizer-racecheck.txt`） |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS/resource 对照 | baseline standard fused QKV M=4/8 normalized SASS 与当前 build 完全一致；laneinput 静态 load 形态改变但寄存器压力上升（详见下文与 `sass-qkv-input-comparison.txt`） |

## 4. isolated prototype 与 eager CUPTI device-time 归因

`bench_qkv_laneinput_prototype.cu` 用 24 组不同 q/k/v 权重构造冷权重 CUDA Graph；
它排除 producer 双写成本，只用于判断 kernel-only upper bound。两轮 M=8 运行中
standard 约 0.2534–0.2538 ms、laneinput 约 0.1008–0.1015 ms，约 **2.50–2.52×**；
M=4 standard 约 0.1078–0.1083 ms、laneinput 约 0.0862–0.0864 ms，约 **1.25×**。
这不是生产结论，但与真实模型 B=8/B=4 kernel-only 差异方向一致。

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| standard attention RMSNorm | 67.359 μs/step | 0 | -67.359 μs |
| dual-write attention RMSNorm | 0 | 68.943 μs/step | +68.943 μs |
| standard-input fused QKV | 292.491 μs/step | 0 | -292.491 μs |
| laneinput fused QKV | 0 | 132.971 μs/step | +132.971 μs |
| attention | 424.201 μs/step | 424.800 μs/step | +0.599 μs |
| oproj laneinput | 142.075 μs/step | 142.173 μs/step | +0.098 μs |
| step kernel duration 算术和 | 2569.234 μs | 2420.338 μs | **-148.896 μs（-5.80%）** |

kernel 数保持 **198 → 198/step**：24 个 standard fused QKV kernel 被 24 个 laneinput
kernel 替换，24 个 plain RMSNorm kernel 被 24 个 dual-write RMSNorm kernel 替换，没有
新增 pack 节点。kernel-only median QKV 加速比约 **2.200×**；producer dual-write 的实测
增量只有约 **+1.584 μs/step**，远小于 QKV 节省的约 159.5 μs/step。attention、oproj、
gate/up、down、LM head 的 ±1–6 μs 变化不作因果声明。

### B=4

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| standard attention RMSNorm | 67.279 μs/step | 0 | -67.279 μs |
| dual-write attention RMSNorm | 0 | 69.185 μs/step | +69.185 μs |
| standard-input fused QKV | 135.656 μs/step | 0 | -135.656 μs |
| laneinput fused QKV | 0 | 117.824 μs/step | +117.824 μs |
| step kernel duration 算术和 | 1714.900 μs | 1701.166 μs | **-13.734 μs（-0.80%）** |

B=4 kernel-only QKV 加速比约 **1.151×**，明显小于 B=8；这与 isolated prototype 的
M=4/M=8 差距一致。producer dual-write 成本约 **+1.906 μs/step**，仍小于 QKV 节省的
约 17.8 μs/step，但净收益已接近本机 wall 噪声。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 laneinput
更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 6 | -5.314%, -6.331%, -5.448%, -3.764%, -6.402%, -5.901% | **median -5.675%** / mean -5.527% |
| B=4 第一批 | 4 | +2.051%, +2.927%, -0.635%, -1.033% | median +0.708% / mean +0.828% |
| B=4 第二批 | 4 | -2.552%, -0.230%, -3.057%, -3.257% | median -2.804% / mean -2.274% |
| B=4 合并 | 8 | 上述 8 轮 | **median -0.834%** / mean -0.723% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 是主证据：6/6 轮为负，范围 -6.402%..-3.764%，方向稳定。
B=4 合并 median/mean 为负且 6/8 轮为负，但第一批出现两个正向离群；因此本文只把 B=4
作为弱同向证据，不声明稳定 production wall 收益，也不把 -0.834% 当精确收益。

## 6. codegen 上下文

静态 SASS 对照（只作上下文，不作独立因果证明）：

| kernel | regs | 静态 load 形态 |
|--------|-----:|----------------|
| standard fused QKV M=8 | 46 | 66 个 `LDG.E.U16` + 2 个权重 `LDG.E` |
| laneinput fused QKV M=8 | 56 | 16 个 `LDG.E.64` + 2 个 `LDG.E.U16` + 2 个权重 `LDG.E` |
| standard fused QKV M=4 | 40 | 34 个 `LDG.E.U16` + 2 个权重 `LDG.E` |
| laneinput fused QKV M=4 | 40 | 8 个 `LDG.E.64` + 2 个 `LDG.E.U16` + 2 个权重 `LDG.E` |

laneinput M=8 的 register count 从 46 升至 56；这没有阻止真实模型收益，但说明不能把
静态 load 计数当成独立因果证明。baseline standard fused QKV M=4/8 normalized SASS 与
当前 build 完全一致，既有 fallback 未被重扰。

## 7. 实现取舍与边界

- **保留 standard `norm_output` 是核心正确性设计。** 只写 permuted 可以少一份 store，
  但会让 prefill/fallback/调试路径依赖下游 QKV fast path 是否成功。
- **只覆盖 paged batch decode 的 attention RMSNorm→QKV 输入。** prefill、scalar decode、
  continuous KV 与 M=1/2 不启用。
- **q/k/v 输出 layout 不变。** 本优化只改 GEMV input 读取布局，不改变 bias、RoPE、
  scatter 或 attention 的数值契约。
- **kernel 数没有减少。** 本优化的收益来自 memory/instruction shape，而不是减少 graph
  node；评价时必须看 wall/device time，不能只看 kernel count。
- **M=4/8 的收益差异真实存在。** B=8 kernel-only 约 2.200×，B=4 约 1.151×；更小 M
  不启用。QKV fused kernel 的 N 较大，未来若要评估 M=1/2，不能用 down/oproj 的小 M
  负证据直接代替测量。
- **独立 kernel 复制是刻意的编译器隔离。** standard-input fused QKV kernel 的 normalized
  SASS 与 baseline 完全一致；laneinput kernel 单独承担新 input layout，避免把既有
  fallback 性能绑到 nvcc 13.3 的上下文敏感调度。
- **scratch 成本很小。** `norm_output_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 为
  8×896 half ≈ 14 KiB，不按 24 层复制，也不按 prefill 全序列分配。
- 收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器生成代码；
  不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。

## 8. 重访触发

- 若要启用 M=1/2，必须单独测量 laneinput QKV、producer 双写成本与 production wall；
  不能因 QKV fused kernel 的 N 较大而自动启用，也不能直接套用 down/oproj 的小 M 结论。
- 若未来引入跨 stream attention/FFN overlap 或改变 layer 内 kernel 顺序，必须重审
  `norm_output_perm` 在 attention RMSNorm→QKV 与 FFN add+RMSNorm→gate/up 两阶段复用的
  freshness/ownership 契约。
- 若未来编译器改变 laneinput/standard kernel codegen，或修改 RMSNorm/QKV GEMV 算术，
  必须重跑 bitwise、sanitizer、eager attribution 与 paired wall。
- 若要提高 B=4 结论精度，需要更可控的时钟/噪声环境或更长配对测量；本文只报告当前
  机器上的弱同向证据。
- LM head、down main loop 与 attention 仍是独立后续候选；本文结果不表示这些段有相同
  input-layout headroom。

## 9. 数据索引

- 分析汇总：`data/2026-12-24-qkv-input-lane-permutation/analysis-output.txt`
- isolated prototype：`bench_qkv_laneinput_prototype.cu`、`prototype-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz`
- production wall：`paged-batch-wall-b8.jsonl`（6 rounds）、`paged-batch-wall-b4.jsonl`
  与 `paged-batch-wall-b4-extra.jsonl`（各 4 rounds）
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-qkv-input-comparison.txt`；格式回归对照：`format-check.txt`
- SHA256 登记：`data/SHA256SUMS`
