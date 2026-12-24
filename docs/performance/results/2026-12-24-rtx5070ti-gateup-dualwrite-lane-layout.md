# 2026-12-24 RTX 5070 Ti：gate/up+SiLU 双写 lane-permuted down input

> 本报告记录在保留 standard fallback 的前提下，让 gate/up+SiLU small-M epilogue
> 同时写 standard `ffn_gate` 与 lane-permuted `ffn_gate_perm`，从而消除 down
> projection 每层一个独立 pack kernel 的实现、数值契约与真实模型测量。**结论只绑定
> RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定合成 prompt448 paged batch workload
> 与 cc12 fast path。B=8 production CUDA Graph wall median -2.61%（四轮均为负且范围
> -3.087%..-2.324%）；B=4 eager device-time 与 wall median 同向，但 wall 有正向
> 离群，仍只能作为弱于 B=8 的支持证据。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `fc2ad3e`（down input lane-permutation 已落地，production fast path 为独立 pack + laneinput residual） |
| fused | 本补丁工作树；除 gate/up 双写与接线外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-gateup-dualwrite-lane-layout/` |
| 机器限制 | 不能锁频；production 测量交替 base/fused 进程顺序以降低慢速时钟漂移偏差 |

## 2. 设计约束与数值契约

上一里程碑已经证明 M=4/8 的 laneinput down residual 有显著收益，但首次落地每层先运行
`w8a16_pack_input_lane_permuted`：从 standard `ffn_gate` 复制一份到 `ffn_gate_perm`，
再执行 down GEMV。该 pack 在 B=8 eager CUPTI 中约 37.5 μs/step，并增加 24 个
kernel/graph 节点；B=4 约 32.6 μs/step。

本次不是把 standard 输出替换成 permuted 输出，而是**双写**：

1. gate/up+SiLU epilogue 仍把最终 activated half 写入 standard `output[m*N+col]`；
   该 buffer 仍是所有 fallback 的权威输入。
2. 当调用方额外提供 `output_lane_permuted` 时，lane0 计算出的**同一个 half bit**
   再写入 `output_lane_permuted[m*N+pos(col)]`，其中
   `pos(r)=(r&~127)|((r&31)<<2)|((r>>5)&3)`。第二输出是纯布局副本，不参与任何算术。
3. 双写 API 要求第二输出非空、不与 standard output 相同、N%128==0，并继承原
   cc12、small-M、K%128==0、group_size%128==0 门控。原单写 API 继续存在且行为不变。
4. transformer 只在 down laneinput candidate 已成立时请求第二输出。`feedForwardPreDown`
   的返回值只表示“本步 scratch 新鲜有效”，不是 FFN 成功标志；如果 producer 回退到
   projection+silu 链，`feedForwardResidual` 仍可用独立 pack 生成 permuted input。
   若 laneinput 也拒绝，则继续回退 standard-input permuted residual，最后回退
   matmul+add。独立 pack kernel/API 因此不能删除。
5. 非 residual `feedForward` 显式不请求第二布局，避免为无人消费的 scratch 付双写成本。

双写初版如果把两份输出都由 lane0 串行写，会让每个 warp 发射 `2*M` 条半字 store。
最终实现仍只在 lane0 计算一次 epilogue，但把激活值的 half bit 广播到对应 lane：
lanes `0..M-1` 写 standard 的 M 行，lanes `M..2M-1` 写 permuted 的 M 行，用一次
predicated store 完成两类布局。每个 half bit 仍来自 lane0 的同一次计算，因此数值契约不变。
该 store 并行化是本设计能保留净收益的关键部分，而不是额外改变数学语义。

最终实现还使用编译期 `DUALWRITE` specialization 分离两个调用形态：`DUALWRITE=false`
的单写 kernel 在 sm_120 上的 normalized SASS instruction stream 与 baseline 完全一致
（`sass-singlewrite-comparison.txt`），因此 M=1/2 与所有 fallback 不承担 dual-write
分支成本。`DUALWRITE=true` 保留一个运行时 null fallback 分支；生产不会走该分支，但
nvcc 13.3/sm_120 交替实测若用 `if constexpr` 把它彻底删除，B=8 gate/up 段会从约
536–540 μs/step 退到约 603–605 μs/step（`codegen-variant-ab.txt`）。换言之，最终形态是
有意保留的 codegen 结果，而不是遗漏的无效分支；该事实只绑定当前编译器、GPU 与固定 workload。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.GateUpSiluEpilogueMatchesProjectionSiluBitwise` | 原单写 API 仍与 fused projection + `silu_mul_inplace` 链 bitwise 一致 |
| `W8A16MatMulTest.GateUpSiluEpilogueDualWriteMatchesStandardAndPermutedBitwise` | M=1/2/4/8 生产形状及附加形状：standard 输出与参考 bitwise；permuted 输出与 host 置换 bitwise |
| `W8A16MatMulTest.GateUpSiluEpilogueRejectsNonConforming` | 空指针、非 conforming 形状、M=3、输出 alias 均拒绝 |
| `W8A16MatMulTest.LaneInputPermutedResidual*` | 既有 down laneinput bitwise 与拒绝门禁保持通过 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **305/305 passed**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **8/8 passed**，包括 paged-vs-contiguous、scalar/batch graph 等价与 dualwrite bitwise（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 4/4 tests passed；memcheck `0 errors`，racecheck `0 hazards`（`sanitizer-memcheck.txt` / `sanitizer-racecheck.txt`） |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 singlewrite codegen 对照 | `DUALWRITE=false` 的 normalized instruction stream 在 M=1/2/4/8 均与 baseline 完全一致（`sass-singlewrite-comparison.txt`） |

## 4. eager CUPTI device-time 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 10 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在
`analysis-output.txt`。

### B=8

| 段 | baseline | dualwrite | delta |
|----|---------:|----------:|------:|
| gate/up+SiLU | 583.184 μs/step | 534.395 μs/step | **-48.789 μs** |
| down input pack | 37.493 μs/step | 0 | **-37.493 μs** |
| down laneinput residual | 597.305 μs/step | 593.979 μs/step | -3.326 μs |
| step kernel duration 算术和 | 2856.913 μs | 2752.756 μs | **-104.157 μs（-3.65%）** |

kernel 数从 **222 → 198/step**：24 个 pack 节点消失，24 个 laneinput residual 仍保留。
B=8 的 gate/up+SiLU 段不仅没有因额外布局副本变慢，反而快于 baseline。本文不把它解释为
“写更多数据免费”：SASS 对照显示 dualwrite instantiation 的静态 LDG 形态与 baseline
不同（M=8 72→36，见 `sass-singlewrite-comparison.txt`），因此该段变化包含 nvcc 13.3/sm_120
的 codegen 差异，不能单独归因于 lane-parallel store。更稳健的解释是：pack 节点确定消失，
且当前编译器生成的 dualwrite kernel 在 B=8 中没有为第二布局付出净 device-time 成本。

### B=4

| 段 | baseline | dualwrite | delta |
|----|---------:|----------:|------:|
| gate/up+SiLU | 361.692 μs/step | 366.160 μs/step | **+4.468 μs** |
| down input pack | 32.590 μs/step | 0 | **-32.590 μs** |
| down laneinput residual | 358.224 μs/step | 357.233 μs/step | -0.991 μs |
| step kernel duration 算术和 | 1819.512 μs | 1785.976 μs | **-33.536 μs（-1.84%）** |

B=4 的额外布局写入成本更接近 pack 收益：gate/up 段小幅变慢，但 pack 消失后 total
仍稳定下降。kernel 数同样从 222 → 198/step。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 dualwrite
更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 4 | -2.408%, -2.815%, -2.324%, -3.087% | **median -2.611%** / mean -2.658% |
| B=4 | 8 | -3.091%, +6.457%, -1.028%, -5.061%, -3.657%, -3.981%, -0.697%, +3.976% | **median -2.060%** / mean -0.885% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 四轮均为负，且 fused p50 在 2.8069–2.8546 ms 内，
是本文最强的 production 证据。B=4 有 6/8 轮为负，median 为负，但 round1/7 明显正向
离群使 mean 只有 -0.885%；由于不能锁频且收益幅值接近进程间噪声，B=4 wall 只能视为与
eager device-time 同向的较弱证据，不能写成“稳定 -1.84%”。

## 6. 实现取舍与边界

- **保留 standard 输出是核心正确性设计。** 只写 permuted 可以少一份 store，但会让
  `ffn_gate` 布局依赖下游 fast path 是否成功；fallback 和调试语义都被破坏。本方案
  用一份额外写流量换来无损 fallback。
- **独立 pack 仍是生产 fallback。** producer 未走 fused epilogue、非 conforming hidden/weight
  形状、诊断 reference 模式或其他未预见拒绝发生时，仍可从 standard `ffn_gate` 生成
  permuted input。pack 不再是 Qwen production fast path 的节点，但 API 与测试保留。
- **M=1/2 仍未重新启用。** low-level dualwrite 模板支持并接受 M=1/2 的 bitwise 测试，
  但 transformer laneinput candidate 继续只允许 M=4/8；上一里程碑的 B=1/2 负证据
  不因 pack 消除而自动失效。
- **B=4 收益弱于 B=8。** eager device-time 方向明确，但 production wall 噪声接近
  收益幅值。后续若只服务 B=4 或混合小 batch，应重新测量，不能把 B=8 结果线性外推。
- **尝试过更激进的 shuffle 打包但未保留。** 将两行 half bit 打包进一个 32-bit shuffle
  可把广播指令减半，prototype bitwise 通过；但 B=4/8 eager median 与最终形态差异
  只有约 1 μs 且方向不稳定，复杂度不值得，已回退到逐行广播。
- **也尝试过彻底删除 dual-write instantiation 的 null fallback。** 这看似只是清理不可达
  分支，但 nvcc 13.3/sm_120 交替实测 B=8 gate/up 段从约 536–540 μs/step 退到约
  603–605 μs/step（`codegen-variant-ab.txt`）；最终保留 unified codegen，并用
  `DUALWRITE=false` specialization 保证单写 fallback 的 normalized SASS 与 baseline 一致。
- 收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器生成代码；
  不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。

## 7. 重访触发

- 若重新定义 `ffn_gate` 调试/fallback 契约，可评估只写 permuted、省略 standard store；
  这需要新的跨层契约，而不是本次双写的自然推论。
- 若找到按 block 聚合 permuted 输出并改善写局部性的办法，B=4 可能获得更稳定收益；
  必须用真实模型 CUPTI 与 paired wall 双重验证。
- 若要启用 M=1/2，必须重新证明 laneinput GEMV 本身在小 M 下不退化；仅消除 pack 不够。
- oproj input permutation 已由
  [后续报告](2026-12-24-rtx5070ti-oproj-input-lane-permutation.md) 独立闭合；不能复用
  本文 down-specific producer/consumer 证据解释其结果。
- dualwrite instantiation 的静态 LDG 形态差异曾提示 gate/up main loop 可能还有 input-load
  reuse/codegen 空间；该线索已由
  [后续 gate/up input lane-permutation 报告](2026-12-24-rtx5070ti-gateup-input-lane-permutation.md)
  独立验证，但不能把静态 SASS 计数直接当本文因果证据。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-gateup-dualwrite-lane-layout/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz`
- production wall：`paged-batch-wall-b8.jsonl`（4 rounds）、`paged-batch-wall-b4.jsonl`
  （8 rounds）
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-singlewrite-comparison.txt`、`codegen-variant-ab.txt` 及
  `attrib-b8-codegen-{unified,split}-r{1,2}.csv.gz`
- SHA256 登记：`data/SHA256SUMS`
