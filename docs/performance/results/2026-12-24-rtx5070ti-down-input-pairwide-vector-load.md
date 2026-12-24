# 2026-12-24 RTX 5070 Ti：down input 256-k pair-wide 向量读取

> 本报告记录把 gate/up+SiLU 的第二输出从 128-group lane layout 扩展为 256-k
> pair-wide layout，并让 down projection residual kernel 用每行每 256-k pair 一次
> 16-byte input load 的实现、数值契约与真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、
> Qwen2.5-0.5B Q4_K_M、固定合成 prompt448 paged batch workload、cc12 fast path 与当前
> nvcc 13.3 生成代码。B=8 production CUDA Graph wall 6 轮全部为负，median -6.867%；
> B=4 8 轮 median -2.679%，但 2/8 轮为正，只作为弱同向证据。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `f668a5f`（QKV input lane-permutation 已落地） |
| fused | 本补丁工作树；除 pair-wide pack/producer 双写、pairinput down residual 与 batch 接线外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-down-input-pairwide-vector-load/` |
| 机器限制 | 不能锁频；production 测量交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `f668a5f` 的 `git archive` 快照独立编译；fused 测量 binary 来自当前
工作树。测量后只做过格式化、私有 helper 参数命名与注释整理；
`sass-measured-vs-final.txt` / `sass-wall-measured-vs-final.txt` 记录测量 binary 与最终
post-format build 的全部 113 个 device function normalized instruction stream 均一致，
因此表中 GPU 性能数据对应最终 GPU 代码。
`sass-existing-gateup-comparison.txt` 与 `sass-existing-down-comparison.txt` 同时记录既有
standard/lane dual-write gate/up、standard/lane down residual 与 lane non-residual kernel
的 normalized SASS 均与 baseline 完全一致；新增 pair instantiation 没有重扰既有 fallback。

## 2. 设计约束与数值契约

down projection 是上一个里程碑后的最大单段。其输入 `ffn_gate` 已由 gate/up+SiLU
epilogue 双写 standard+permuted，唯一 fast-path consumer 是同层 down residual GEMV；
因此可以在不增加 graph node 的前提下改变第二输出布局。256-k pair-wide 的目标不是减少
DRAM 权重字节，而是把 activation load 从每 128-k group 一次 8-byte load 降为每 256-k
pair 一次 16-byte load，同时严格保留归约顺序。

最终契约如下：

1. standard `ffn_gate[row,i]` 语义不变，仍是 prefill、标准 residual、独立 matmul+add
   fallback 与诊断路径的权威输入。
2. 当 down projection 满足 pair fast path 时，gate/up+SiLU epilogue 把同一个已 round、
   已完成 SiLU-mul 的 half bit 额外写入 pair-wide `ffn_gate_perm`。对行内逻辑位置 `r`：
   `pos(r)=(r&~255)|((r&31)<<3)|(((r>>7)&1)<<2)|((r>>5)&3)`。
   低位含义是 `lane*8 + group_parity*4 + j`：同一 lane 在第一个 128-k group 的
   j=0..3 与第二个 group 的 j=0..3 连续排列。该写只是纯布局副本，不参与 GEMV、
   SiLU 或任何算术。
3. `w8a16_matmul_smallm_pairinput_permuted_residual_kernel` 仍读取现行
   `transpose_int8_permuted` 128-group 权重布局；每个 256-k pair 读取两个相邻 group 的
   weight word 和 scale。每个 lane 先按原顺序累加第一个 group 的 j=0..3，再按原顺序
   累加第二个 group 的 j=0..3；lane-k 子集、scale 选择、warp 树归约、GEMV half
   round、residual fp32 add+round 全部不变。差异只是每行每 pair 用一次 `uint4`
   16-byte load 取得这 8 个 activation。
4. transformer 把 producer 布局选择与 consumer 选择绑定在同一个
   `isPairInputDownCandidate`：cc12、M∈{4,8}、intermediate_dim%256==0、
   w2.group_size%128==0 且原始/转置 weight/scale 指针齐全。Qwen2.5-0.5B 的 down
   K=intermediate_dim=4864=19×256 恰好满足。
5. K%128==0 但 K%256!=0 的 shape 不读 pair scratch，仍走既有 128-group laneinput
   fallback；M=1/2、非 cc12、prefill、continuous/scalar decode 与非 conforming shape
   继续 standard input/residual fallback。
6. 独立 `w8a16_pack_input_pairwide` 只在 producer 未走双写 fast path 时作为 fallback；
   它同样只做布局复制。生产 primary 不新增 pack kernel，kernel 数不变。
7. 本方案不改变 loader、不替换权重布局、不增加权重副本；qkv/gate/up/oproj 的 K=896
   不满足整 256-k pair，不纳入本次范围。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.PairInputPermutedResidualMatchesStandardChainBitwise` | M=4/8、生产 down 形状 N=896,K=4864,gs=128 以及附加 N=512,K=512 / N=896,K=1024,gs=256 上，pair pack 与 host permutation bitwise 一致，pairinput residual 与 standard matmul+add chain bitwise 一致 |
| `W8A16MatMulTest.PairInputPermutedResidualRejectsNonConforming` | M=1/2/3、group_size 非 128 倍数、K=384（K%128==0 但不能整 pair）、null input、hidden/input alias 均拒绝 |
| `W8A16MatMulTest.GateUpSiluEpiloguePairWriteMatchesStandardAndPermutedBitwise` | standard-input 与 laneinput gate/up 两种 producer 变体在 M=4/8、生产 intermediate=4864 及附加 N=512 上，standard output 与 pair-wide permuted output 均 bitwise 正确 |
| gate/up pair-write rejection 覆盖 | null 第二输出、第二输出 alias standard output/input、N%256!=0 均拒绝 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **0 failed out of 312**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **9/9 passed**，包括真实模型 CUDA Graph equivalence、paged-vs-contiguous、scalar/batch graph、pairinput residual 与 pair-write epilogue bitwise（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | memcheck `0 errors`，racecheck `0 hazards`（`sanitizer-memcheck.txt` / `sanitizer-racecheck.txt`） |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS 对照 | 既有 standard/lane down 与 gate/up fallback kernel normalized SASS 同 baseline 完全一致；测量 binary 与最终 build 的 113/113 device instruction streams 一致 |

## 4. isolated prototype 与 eager CUPTI device-time 归因

`bench_down_pairwide_prototype.cu` 用 24 组不同 down 权重构造冷权重 CUDA Graph；它排除
producer pair-write 成本，只用于判断 kernel-only upper bound。bitwise 检查在
M=4/8、N=896,K=4864,gs=128 与 N=192,K=512 上均为 `bad_bits=0`。

| M | laneinput median | pairinput median | kernel-only ratio |
|--:|-----------------:|-----------------:|------------------:|
| 4 | 344.608 μs | 297.312 μs | **1.159×** |
| 8 | 583.328 μs | 389.536 μs | **1.498×** |

这不是生产结论，因为 prototype 不含 producer 双写成本；但它与真实模型 kernel-only
差异高度一致。

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline | pairinput | delta |
|----|---------:|----------:|------:|
| down laneinput residual | 593.481 μs/step | 0 | -593.481 μs |
| down pairinput residual | 0 | 402.344 μs/step | +402.344 μs |
| gate/up laneinput epilogue | 445.910 μs/step | 448.231 μs/step | +2.321 μs |
| attention batch splitkv | 422.806 μs/step | 424.267 μs/step | +1.461 μs |
| oproj laneinput | 141.911 μs/step | 142.396 μs/step | +0.486 μs |
| QKV laneinput | 132.393 μs/step | 133.081 μs/step | +0.687 μs |
| step kernel duration 算术和 | 2403.987 μs | 2227.185 μs | **-176.802 μs（-7.35%）** |

down kernel-only median 加速比约 **1.475×**；绝对节省约 191.137 μs/step。kernel 数保持
**198 → 198/step**：24 个 laneinput residual 被 24 个 pairinput residual 替换，24 个
gate/up laneinput dual-write kernel 改为同 warp pair-write instantiation，没有新增 pack
节点。gate/up producer 段只增加约 2.321 μs/step；LM head、FFN RMSNorm 与其他段的
±0.2–5.3 μs 变化不作因果声明。

### B=4

| 段 | baseline | pairinput | delta |
|----|---------:|----------:|------:|
| down laneinput residual | 356.989 μs/step | 0 | -356.989 μs |
| down pairinput residual | 0 | 309.154 μs/step | +309.154 μs |
| gate/up laneinput epilogue | 342.098 μs/step | 341.346 μs/step | -0.752 μs |
| step kernel duration 算术和 | 1698.579 μs | 1650.811 μs | **-47.768 μs（-2.81%）** |

B=4 down kernel-only median 加速比约 **1.155×**，与 isolated prototype 的 M=4 ratio
几乎相同。producer pair-write 在该口径没有可分辨成本，但 B=4 净收益更接近本机 wall
噪声。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 pairinput 更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 6 | -5.650%, -8.083%, -4.433%, -10.592%, -11.342%, -5.610% | **median -6.867%** / mean -7.618% |
| B=4 | 8 | -3.109%, -3.357%, -2.250%, -7.039%, -1.670%, +1.321%, -6.911%, +3.994% | **median -2.679%** / mean -2.378% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 是主证据：6/6 轮为负，范围 -11.342%..-4.433%，方向稳定。
单轮幅值仍包含时钟/系统噪声，不能把 mean 当精确收益。B=4 合并 median/mean 为负且
6/8 轮为负，但 round 5/7 为正；因此本文只把 B=4 作为弱同向证据，不声明稳定
production wall 收益。

## 6. codegen 上下文

静态 SASS/resource 对照（只作上下文，不作独立因果证明）：

| kernel | regs | 静态 input load 形态 | local memory |
|--------|-----:|----------------------|--------------|
| laneinput down residual M=8 | 40 | 16 个 `LDG.E.64.CONSTANT` | 无 |
| pairinput down residual M=8 | 54 | 16 个 `LDG.E.128.CONSTANT` | 无 |
| laneinput down residual M=4 | 40 | 8 个 `LDG.E.64.CONSTANT` | 无 |
| pairinput down residual M=4 | 40 | 8 个 `LDG.E.128.CONSTANT` | 无 |

pairinput 的静态 loop unroll 与 laneinput 不同，因此表中数量只用于确认 input 宽度变为
16-byte，不能直接把静态 instruction count 当每次逻辑归约的成本。M=8 register count
40→54 是明确代价，但没有阻止生产收益；M=4 register count 不变。

gate/up pair-write instantiation 与同 M 的 lane dual-write instantiation register count
和 instruction line count 相同；差异只在 permuted store 的 index bit math。更重要的是，
所有既有 pair=false gate/up instantiation 与 baseline normalized SASS 完全一致，现有
standard/lane down residual kernel 也未变。

## 7. 实现取舍与边界

- **保留 standard `ffn_gate` 是核心正确性设计。** pair scratch 只是布局副本，任何
  fallback 都不依赖它。
- **producer/consumer 布局选择绑定同一 K%256 条件。** 这避免一个阶段写 lane layout、
  另一个阶段按 pair layout 误读；K%128==0 但不能整 pair 的 shape 仍使用原 laneinput。
- **kernel 数没有减少。** 本优化的收益来自 input memory/instruction shape，而不是减少
  graph node；评价时必须看 wall/device time。
- **M=1/2 未启用。** down laneinput 的小 M 负证据仍适用，本次没有重开该问题。
- **不适用于 K=896 的其他 projection。** qkv/gate/up/oproj 的 reduction K 不满足
  K%256==0；本文结果不能外推到这些矩阵。
- **权重侧未变。** 16-byte input load 不减少 weight DRAM 字节；未来跨 128-group 权重
  宽向量布局是独立候选，必须另行评估显存、fallback 与 bitwise 契约。
- **scratch 成本不变。** `ffn_gate_perm` 按 small-M 上限 8 行分配，Qwen2.5-0.5B 为
  8×4864 half = 76 KiB；不按 24 层复制。
- 收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器生成代码；
  不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。

## 8. 重访触发

- 若模型 intermediate_dim 不满足 `%256==0`，pair path 自动不可用；如要支持 128-group
  尾部，需要独立 tail bitwise、拒绝路径与性能证据。
- 若未来引入跨 stream attention/FFN overlap 或改变 layer 内 kernel 顺序，必须重审
  `ffn_gate_perm` producer→consumer freshness/ownership 契约。
- 若未来编译器改变 pairinput/laneinput codegen，或修改 gate/up GEMV、SiLU、down GEMV
  算术，必须重跑 bitwise、sanitizer、eager attribution 与 paired wall。
- 若要提高 B=4 结论精度，需要更可控的时钟/噪声环境或更长配对测量；本文只报告当前
  机器上的弱同向证据。
- 若继续优化 down，下一步不应重复 input 侧同一方向；更合理的候选是独立评估跨
  128-group 权重宽向量/layout 或 block/warp 结构，但需要先处理权重副本与 fallback 成本。

## 9. 数据索引

- 分析汇总：`data/2026-12-24-down-input-pairwide-vector-load/analysis-output.txt`
- isolated prototype：`bench_down_pairwide_prototype.cu`、`prototype-output.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner：`measure_paged_batch_wall_paired.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz`
- production wall：`paged-batch-wall-b8.jsonl`（6 rounds）、`paged-batch-wall-b4.jsonl`
  （8 rounds）及 `wall-b{4,8}-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `w8a16-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-pairinput-comparison.txt`、
  `sass-existing-gateup-comparison.txt`、`sass-existing-down-comparison.txt`、
  `sass-measured-vs-final.txt`、`sass-wall-measured-vs-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
