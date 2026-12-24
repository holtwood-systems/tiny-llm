# 2026-12-24 RTX 5070 Ti：FP16 small-M LM head input lane permutation

> 本报告记录 M=8 batch postprocess 的 FP16 LM head 改为消费 lane-permuted input、
> 用每行每 128-k group 一次 8-byte load 替代 4 次 scalar activation load 的实现、
> 数值契约与真实模型测量。**结论只绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、
> 固定合成 prompt448 paged batch workload、cc12 fast path 与当前 nvcc 13.3 生成代码。
> B=8 production CUDA Graph wall 6/6 轮为负，median -6.377%；B=4 不启用 fast path，
> 作为回归对照，不声明收益。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `59a7bfa`（down pair-wide input 已落地） |
| fused | 本补丁工作树；除 FP16 small-M laneinput kernel、final postprocess 接线与测试外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-rtx5070ti-lmhead-input-lane-permutation/` |
| 机器限制 | 不能锁频；production wall 交替 base/fused 进程顺序以降低慢速时钟/系统噪声偏差 |

baseline binary 从 `59a7bfa` 的 `git archive` 快照独立编译；fused 测量 binary 来自当前
工作树。测量后只做过 clang-format 与注释/空白整理；`sass-attrib-measured-vs-final.txt`
与 `sass-wall-measured-vs-final.txt` 记录测量 binary 与最终 post-format build 的全部
114 个 device function normalized instruction stream 均一致，因此表中 GPU 数据对应最终
GPU 代码。`sass-object-baseline-vs-final.txt` 同时确认 `w8a16_matmul.cu.o` 中 66 个既有
kernel 的 normalized SASS 与 baseline 完全一致，只新增 laneinput instantiation；既有
standard small-M FP16 kernel 未因新增分支而改变 codegen。

## 2. 问题与方案边界

`59a7bfa` 后 B=8 eager CUPTI 中 LM head 约 461 μs/step，是单段最大项之一。FP16 LM head
权重为 `151936×896×2 = 272,269,312` 字节；按此前 RTX 5070 Ti 纯读口径约 838 GB/s
估算，纯读取地板约 325 μs。baseline 只对应约 590 GB/s，存在约 1.4× 结构差距。
旧“LM head 已贴带宽地板”结论绑定 RTX 4090 small-M 或 RTX 5070 Ti M=1，不能直接覆盖
当前 RTX 5070 Ti B=8 small-M 形状。

先做 isolated prototype 分解收益来源（生产 N=151936,K=896，所有变体 bitwise 一致）：

| 变体 | M=8 median | M=4 median |
|------|-----------:|-----------:|
| 现行 standard small-M transposed | 456.456 μs | 325.320 μs |
| 只向量化 weight | 424.304 μs | 325.472 μs |
| 只向量化 input | 329.008 μs | 325.488 μs |
| input+weight 都向量化 | 328.328 μs | 325.000 μs |

M=4 的 standard 路径已在纯读地板；M=8 的主要差距来自每个 weight load 伴随 8 次
scalar activation load，而不是 weight load 本身。只向量化 weight 仅部分改善，
input+weight 相对 input-only 没有额外收益。因此最终方案只置换 input，**不改变
`lm_head_fp16_t` 权重布局，不增加第二份 272MB 权重副本**。

最终契约如下：

1. `fp16_matmul_smallm_laneinput_transposed_kernel<8>` 仍是一 warp 一输出列、寄存器
   持有 8 行累加器；每个 128-k group 对每行用一次 `uint2` 8-byte load 读取该 lane 的
   j=0..3 四个 half，weight 仍按原 logical k scalar/coalesced 读取。lane-k 子集、
   每行 k 升序累加、warp tree reduction 与最终 half round 全部不变。
2. input permutation 复用既有
   `pos(r)=(r&~127)|((r&31)<<2)|((r>>5)&3)`；pack 只做 half bit 布局复制，不参与算术。
3. `finalNormAndComputeLogitsBatch` 继续就地写 standard final RMSNorm 结果，然后在
   caller 提供独立 scratch 时把同一结果 pack 为 lane-permuted 副本。standard hidden
   仍是所有 fallback 的权威输入。
4. fast path 仅在以下条件同时成立时尝试：cc12、M=8、`hidden_dim%128==0`、FP16
   `lm_head_fp16` 与 `lm_head_fp16_t` 均存在、scratch 非空且不与 hidden alias。pack 或
   laneinput API 任一不可用/失败即无损回退现行 `fp16_matmul`。
5. FFI 仅 normal greedy batch postprocess 拥有并传入持久 scratch；logprobs 路径、
   scalar decode、InferenceEngine、prefill 内部投影与其他 helper 调用保持原路径。
   M=1/2/4 不启用 laneinput，尤其 M=4 prototype 已证明没有 kernel 收益，pack 成本只会
   造成净损失。
6. 输入 scratch 每 step 由一个既有 `w8a16_pack_input_lane_permuted` kernel 生成，成本
   计入生产 wall；没有把 pack 融合进 final RMSNorm。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.Fp16LaneInputSmallMMatchesStandardTransposedBitwise` | N=1021,K=896 与 N=512,K=256 上，laneinput 输出与 standard small-M transposed kernel 全部 half bit 一致（含奇数 N 尾块） |
| `ExecutionCommonTest.BatchLaneInputHelperMatchesStandardPostprocessBitwise` | M=8、hidden=896、vocab=1021 上，standard helper 与带 scratch helper 的全部 logits half bit 一致；scratch 与 normalized hidden 的 host permutation 逐 bit 一致 |
| `W8A16MatMulTest.Fp16LaneInputSmallMRejectsNonConforming` | M=1/2/4、K=320、null input/weight/output、output alias input 均拒绝并保持标准 fallback |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 320**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | **12/12 passed**，含真实模型 paged-vs-contiguous、scalar/batch graph、execution helper 与新增 FP16 laneinput 测试（`targeted-ffi-graph-tests.txt`） |
| 全部 `W8A16MatMulTest` | **39/39 passed**（`w8a16-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 6 tests 覆盖新增 laneinput、helper 与既有 pair/lane fallback；memcheck `0 errors`，racecheck `0 hazards` |
| FFI strategy 1 batch eager CUPTI checksum | B=4/8 base/fused final checksum 各自完全一致 |
| FFI strategy 1 batch graph wall checksum | B=4/8 paired wall 所有 final checksum 各自完全一致 |
| sm_120 SASS 对照 | `w8a16_matmul.cu.o` 66/66 既有 kernel 与 baseline normalized SASS 一致；测量 binary 与最终 build 114/114 device streams 一致 |

## 4. isolated prototype 与 eager CUPTI device-time 归因

`bench_lmhead_laneinput_prototype.cu` 用冷权重 CUDA Graph（272MB 权重超过 L2，
每 step 重复读取仍接近生产流式读取），交替顺序测 base/wvec/xvec/both。所有变体在
N=151936,K=896 的 M=4/8 上 `bad_bits=0`。N=4096 小形状上 M=8 base 16.456 μs、
xvec 9.368 μs、both 9.552 μs，同样说明 input 向量化主导且 weight 向量化无额外收益。
prototype 只作为 kernel-only upper bound，不包含每 step pack 成本。

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、prompt448、
4 warmup 后测 8 decode step；进程显式 `TLLM_FFI_CUDA_GRAPHS=0`，因此是 eager
device-time 证据。表中为 step median；完整逐 step 序列在 `analysis-output.txt`。

### B=8

| 段 | baseline | laneinput | delta |
|----|---------:|----------:|------:|
| LM head standard | 461.410 μs/step | 0 | -461.410 μs |
| LM head laneinput | 0 | 328.068 μs/step | +328.068 μs |
| LM head input pack | 0 | 1.344 μs/step | +1.344 μs |
| step kernel duration 算术和 | 2213.148 μs | 2083.309 μs | **-129.838 μs（-5.87%）** |

LM head kernel-only median 加速比约 **1.406×**；扣除 1.344 μs pack 后仍净省
129.838 μs/step。laneinput LM head 的 272.27MB 权重读取对应约 **829.9 GB/s**，与
此前约 838 GB/s 的纯读地板接近。eager total kernel 数 **198 → 199/step**，新增的
唯一节点是 final postprocess 的 input pack；CUDA Graph layer capture 本身未改。
其他段 ±0.1–1.5 μs 的波动不作因果声明。

### B=4

B=4 不满足 M=8 门控，CUPTI 确认仍发射 1 个 standard FP16 kernel、没有 pack：
LM head `324.043 → 324.211 μs`，total `1651.048 → 1653.663 μs`（+0.16%，属噪声），
kernel 数保持 198。它与 prototype 的 M=4 地板结论一致，作为未启用回归对照。

## 5. production paged batch CUDA Graph wall

`bench_ffi_paged_batch_wall.cu` 保留 FFI 默认 CUDA Graph batch decode 路径，不使用
CUPTI；固定输入 token、prompt448、4 warmup 后每进程测 30 decode step。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序。负值表示 fused 更快。

| batch | rounds | round deltas | median / mean |
|------:|-------:|--------------|---------------|
| B=8 | 6 | -3.587%, -6.480%, -6.492%, -8.702%, -5.398%, -6.274% | **median -6.377%** / mean -6.155% |
| B=4 | 6 | -1.892%, -0.694%, +0.373%, -0.946%, -1.543%, -0.849% | median -0.898% / mean -0.925% |

所有进程 final checksum 一致（B=8 `2089185515900879988`，B=4
`531360645431241568`）。B=8 是主证据：6/6 轮为负，范围 -8.702%..-3.587%，方向稳定，
且与 eager device-time -5.87% 同量级。单轮幅值仍包含时钟/系统噪声，不能把 mean 当
精确收益。B=4 虽有 5/6 轮小幅为负，但 eager 确认它没有执行 laneinput kernel 或 pack，
没有对应因果路径；因此不把该 wall 偏移解释成收益。

## 6. codegen 与资源对照

| kernel | regs | stack/local | input load 形态 |
|--------|-----:|-------------|-----------------|
| FP16 small-M transposed M=8 | 40 | 0 / 0 | scalar `LDG.E.U16.CONSTANT` |
| FP16 small-M laneinput M=8 | 40 | 0 / 0 | 8-byte `LDG.E.64.CONSTANT` |

laneinput 没有增加 register count 或 spill；SASS 中 weight 仍为原 transposed layout
的 scalar/coalesced load。该静态资源信息只用于确认实现没有改变归约结构或引入 spill，
不作为独立性能因果证明。

## 7. 实现取舍与边界

- **不改 272MB 权重布局是核心简化。** prototype 证明 input-only 已达到 weight 向量化
  的几乎全部收益，因此保留原 `lm_head_fp16_t`，所有 rows/fallback/loader 契约不变。
- **standard hidden 仍是权威结果。** 每 step 的 pack 只生成纯布局副本；pack 或
  laneinput 失败时可无损走原 `fp16_matmul`，不需要第二套数值语义。
- **M=8-only 是证据门控，不是遗漏。** M=4 已贴带宽地板且没有 kernel 收益；M=1/2 也
  不在本次 contract 内。对其他 batch 保持原路径是性能与风险的正确选择。
- **未融合 final RMSNorm 双写。** 输入只有 8×896 half（约 14 KiB），现有 pack kernel
  实测仅 1.344 μs/step；融合虽可再省该 kernel/launch，但会扩大 RMSNorm 与 scratch
  ownership 契约，当前收益不足以支持复杂度，留作重访项。
- **pack 节点位于 graph 外 postprocess。** 当前 FFI 的 final norm/LM head/argmax 本来
  就在 layer CUDA Graph 之外 eager 执行，因此新增一个 pack kernel 计入 wall，但不改变
  layer graph 内容。
- **收益只绑定本文 GPU、模型、量化、固定合成 workload、cc12 门控与当前编译器生成
  代码；不能外推到自然文本 serving、混合 prefill/decode、其他 batch/GPU/模型。**

## 8. 重访触发

- 若未来把 final norm/LM head/argmax 捕获进 CUDA Graph，必须重新测量 pack 节点、
  scratch 生命周期与 graph replay freshness。
- 若未来编译器改变 FP16 small-M laneinput codegen，或修改 final RMSNorm/FP16 matmul
  算术，必须重跑 bitwise、sanitizer、eager attribution 与 paired wall。
- 若需要覆盖 M=4 或 M=1/2，必须先证明对应形状存在超过 pack 成本的 kernel 收益；不能
  直接沿用 M=8 结论。
- 若把 final postprocess 扩展到非 FFI 调用方并共享 scratch，需要重新审计 buffer
  ownership/alias，而不是把 `hidden_lane_permuted` 默认为任意可写内存。
- LM head 输入侧已到约 830 GB/s；继续优化的候选应转向其他瓶颈段（如 attention
  batch splitkv、gate/up 或 down 权重/block 结构），不应重复同一 input 向量化方向。

## 9. 数据索引

- 分析汇总：`data/2026-12-24-rtx5070ti-lmhead-input-lane-permutation/analysis-output.txt`
- isolated prototype：`bench_lmhead_laneinput_prototype.cu`、`prototype-output.txt`、
  `prototype-resource-usage.txt`
- CUPTI/wall harness：`bench_ffi_paged_batch_attrib.cu`、`bench_ffi_paged_batch_wall.cu`
- paired runner 与分析脚本：`measure_paged_batch_wall_paired.py`、`analyze_lmhead.py`、
  `analyze_wall.py`、`compare_sass.py`
- eager attribution：`attrib-paged-b{4,8}-{base,fused}.csv.gz` 与对应 `.out`
- production wall：`paged-batch-wall-b8.jsonl`、`paged-batch-wall-b4.jsonl` 及
  `wall-b{4,8}-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `w8a16-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen/resource 对照：`sass-object-baseline-vs-final.txt`、
  `sass-attrib-measured-vs-final.txt`、`sass-wall-measured-vs-final.txt`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
