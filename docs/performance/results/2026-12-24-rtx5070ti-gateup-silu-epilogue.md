# 2026-12-24 RTX 5070 Ti：gate/up projection + SiLU-mul epilogue 融合

> 本报告记录把 decode FFN 的 “gate/up fused projection 写 raw half scratch +
> `silu_mul_inplace`” 合并为单个 gate/up+SiLU epilogue kernel 的数值契约、正确性门禁、
> kernel 归因与生产 decode 配对测量。**单模型、单硬件、单量化变体快照；B=1 production
> TPOT 仍接近本机噪声 floor；B=8 分页 batch graph wall 改善约 7%，是本批最强
> 生产路径证据，但仍绑定本固定合成工作负载。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `b3ad1e5`（split-KV fused combine 已落地）；对照二进制由该提交的 clean worktree 构建 |
| fused | 本补丁工作树；除 gate/up+SiLU epilogue 外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-gateup-silu-epilogue/` |
| 机器限制 | 不能锁频；配对测量交替 base/fused 顺序以降低慢速时钟漂移偏差 |

## 2. 数值契约与生产门控

原链路的舍入序列是：

1. gate/up fused GEMV 在 fp32 中归约，分别 round 到 half 并写 `ffn_gate`/`ffn_up`；
2. `silu_mul_inplace` 读回两个 half，转 fp32；
3. 按 `float silu = g / (1.0f + expf(-g)); out = half(silu * u)` 写回 `ffn_gate`。

新 kernel 让**同一个 warp**负责相同列编号的 gate/up 两列：一次 k 循环同时读取两条
独立权重流，并维护两组累加器。每个输出元素的 lane-k 子集、累加顺序与 warp 树归约
与原 fused projection 完全相同。归约结束后 lane0 先把两个 fp32 sum 分别 round 到
half，再按 `silu_mul_inplace` 的同一浮点操作顺序写最终 `ffn_gate`。因此 fused 输出
与原两阶段链逐位一致。

生产入口只在 fast permuted small-M 路径可保持语义时启用：

- cc major 12；
- M∈{1,2,4,8}；
- K%128==0 且 group_size%128==0；
- gate/up 的转置/置换权重与 scale 指针齐全；
- gate/up group_size 相同。

prefill 大 M、非 conforming layout、缺指针、group_size 不一致或非 cc 12.x 架构回退原
fused/separate projection + `silu_mul_inplace` 链。fused 成功时不写 raw `ffn_gate` 或
`ffn_up` scratch；调试者只能依赖最终 SiLU-mul 输出。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.GateUpSiluEpilogueMatchesProjectionSiluBitwise` | M=1/2/4/8、生产形状 K=896/N=4864/gs=128 及尾形全量 bitwise 一致 |
| `W8A16MatMulTest.GateUpSiluEpilogueRejectsNonConforming` | M=3、gs=64、K=96、空指针均拒绝并走回退 |
| 完整 `ctest`（真实 Qwen 模型 fixture 启用） | **302/302 passed**；仅可选第二模型 fixture 因模型不存在而 skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph 门禁 | 7/7 passed，包括 `PagedKVStrategyMatchesContiguous`、scalar/batch graph 等价与 `InferenceEngineTest.CudaGraphsGenerateMatchesNonGraph`（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck | 3/3 passed，`ERROR SUMMARY: 0 errors`（`sanitizer-memcheck.txt`） |
| targeted `compute-sanitizer` racecheck | 3/3 passed，`0 hazards`（`sanitizer-racecheck.txt`） |
| FFI strategy 2 B=1 真实模型 checksum | base/fused 两轮 final checksum 均为 `10143092167174866767` |
| FFI strategy 1 B=8 batch eager CUPTI checksum | base/fused final checksum 均为 `2644008753922845996` |
| FFI strategy 1 B=8 batch graph wall checksum | 4 轮 base/fused final checksum 均为 `2089185515900879988` |

## 4. 实现形态选择：同 warp 双矩阵配对

原型 CUDA Graph 段每层使用独立权重切片，比较原 chain、块内跨 warp 配对（paired4）
与同 warp 双矩阵（dual）。median 如下：

| M | chain | paired4 | dual | chain/dual |
|---:|------:|--------:|-----:|-----------:|
| 1 | 0.31088 ms | 0.29734 ms | 0.28698 ms | **1.083×** |
| 2 | 0.34096 ms | 0.32376 ms | 0.30270 ms | **1.126×** |
| 4 | 0.43714 ms | 0.43514 ms | 0.35587 ms | **1.228×** |
| 8 | 0.80943 ms | 0.78377 ms | 0.53542 ms | **1.512×** |

同 warp 双矩阵把 warp 数减半，但每个 warp 的在途权重字节翻倍，并复用 input lane 值。
它在所有 small-M 原型中都优于 paired4；M 越大优势越明显。`pair1`（每列 2 warp 配对）
在初始 M=1 原型中为 0.30792 ms，也落后于 dual 的 0.28620 ms。原始数据见
`graph_variants*.csv` 与 `bench_gateup_silu_variants*.cu`。

最终生产 kernel 的 24 层 M=1 CUDA Graph 段复测为：

| 24 层段 | median |
|---------|--------:|
| 原 fused projection + `silu_mul_inplace` | 0.31125 ms |
| gate/up+SiLU 单 kernel | 0.28990 ms |
| 段加速比 | **1.074×** |
| 折算节省 | 21.35 μs/step |

该段只含 gate/up GEMV 与 SiLU-mul，不包含 attention、down projection、采样或 host 逻辑；
它是机制证据，不是端到端承诺。

## 5. B=1 真实模型 FFI strategy 2 CUPTI 归因

`bench_ffi_contig_attrib.cu` 使用真实 GGUF、B=1、prompt 448、4 warmup 后测 10 step。
FFI strategy 2 本身不走 CUDA Graph，因此 CUPTI timestamp 完整。base/fused 各测两轮：

| round | kernels/step | base gate/up+SiLU | fused gate/up+SiLU | ratio | total kernel duration delta |
|------:|-------------:|------------------:|-------------------:|------:|----------------------------:|
| 0 | 221 → 197 | 338.252 μs | 300.904 μs | **1.124×** | -2.59% |
| 1 | 221 → 197 | 337.363 μs | 301.460 μs | **1.119×** | -2.24% |

两轮 gate/up+SiLU 子链稳定节省约 **35.9–37.3 μs/step**；step 内 total kernel duration
算术和 median 约下降 **2.41%**。kernel 数稳定减少 24 = 每层少 1 个 `silu_mul_inplace`
× 24 层。attention、down residual、o projection、QKV 与 lmhead 段没有同步变化，
说明收益集中在被替换子链。

这些数字是 eager device-time 归因，不等于 CUDA Graph production TPOT；尤其 kernel
duration 算术和不能处理 graph 内依赖空隙与调度重叠。

## 6. B=8 分页 batch decode CUPTI 归因

`bench_ffi_paged_batch_attrib.cu` 使用真实 GGUF、strategy 1 paged KV、B=8 decode-only
行、prompt 448、4 warmup 后测 10 step。为取得完整 CUPTI timestamp，该归因进程显式设置
`TLLM_FFI_CUDA_GRAPHS=0`；因此它是 batch eager device-time 证据，不是 production batch
graph wall。

| 口径 | base | fused | 变化 |
|------|-----:|------:|-----:|
| kernels/step | 222 | 198 | **-24** |
| gate/up projection + SiLU | 825.302 μs/step | 580.999 μs/step | **1.420×，-244.303 μs** |
| step 内 total kernel duration 算术和 | 3561.427 μs | 3313.425 μs | **-248.002 μs（-6.96%）** |

同一 step 中其他主要段基本不变：attention 433.674→433.345 μs，down residual
1110.328→1105.248 μs，o projection 230.442→230.977 μs，QKV 290.821→290.299 μs，
lmhead 461.940→462.239 μs。base/fused final checksum 完全一致。

B=8 收益明显大于 B=1，方向与第 4 节 isolated M=8 原型一致：同 warp 双矩阵不只是
少一个 elementwise kernel，也改变了 small-M batch GEMV 的权重流并行/复用形态。
该 device-time 结果与下面的 production graph wall paired 测量相互印证；它是后续
batch serving 优化最直接的归因证据。

## 7. B=8 分页 batch production graph wall

`bench_ffi_paged_batch_wall.cu` 使用与上一节相同的 strategy 1 paged B=8 真实模型 decode，
但不启用 CUPTI，保留 FFI 默认 CUDA Graph batch decode 路径；每步输入固定 token 7，
4 warmup 后每进程测 30 step。它测量生产执行路径的算力/调度开销，不评估自然语言输出质量。
`measure_paged_batch_wall_paired.py` 交替 base/fused 进程顺序跑 4 轮：

| round | base p50 wall | fused p50 wall | delta |
|------:|--------------:|---------------:|------:|
| 0 | 3.67623 ms/step | 3.40188 ms/step | **-7.46%** |
| 1 | 3.66248 ms/step | 3.40924 ms/step | **-6.91%** |
| 2 | 3.55798 ms/step | 3.44769 ms/step | **-3.10%** |
| 3 | 3.69283 ms/step | 3.43403 ms/step | **-7.01%** |

汇总 median delta **-6.96%**（范围 -7.46%..-3.10%，四轮均为负）；所有进程 30-step
final checksum 均为 `2089185515900879988`。round2 幅度较小，主要因为 base 当轮偏快；fused 进程虽含一个 6.06 ms outlier，
但表中 p50 对单点 outlier 不敏感。即使不按该轮外推，其余三轮也稳定在约 7%。这是固定
B=8、prompt448、decode30、RTX 5070 Ti 上的生产执行形态实测，不能外推其他 batch、模型
或 GPU。

## 8. production `tiny_llm_bench` B=1 paired TPOT

`measure_tinybench_paired.py` 对 `InferenceEngine` 连续 KV CUDA Graph decode 做
base/fused 交替进程测量，每轮 8 次、每次 64 token。结果只按同轮配对解释：

| prompt | round deltas（fused-base，负值表示 fused 更快） | median |
|--------|-----------------------------------------------|-------:|
| short（1 token） | -2.00%, -2.13%, -2.32%, **+1.40%** | -2.06%，范围跨零 |
| long（449 token） | -0.89%, -1.41%, -1.11%, -0.22% | **-1.00%**，四轮同为负 |

long prompt 四轮方向一致，和 CUDA Graph 段节省 21.35 μs/step（相对约 1.65 ms TPOT
约 1.3%）量级相符；但本机既有 base/base 噪声 floor 在平静窗口也约 ±0.8%，跨批次
漂移更大。因此本文只把 long-prompt 结果表述为**方向一致的生产配对证据**，
不把它包装成稳定的普遍 TPOT 承诺。short prompt 有一轮反向，不能单独支持收益声明。

## 9. 边界与重访触发

- 仅 cc 12.x fast permuted small-M decode 使用 fused kernel；prefill 与非 conforming
  layout 不变。
- fused 成功时不写 raw gate/up scratch；未来新增消费者不能假设 decode 中这些 scratch
  含有 projection 中间值。
- B=8 production graph wall 已在固定 prompt448+decode30 workload 闭合；其他 batch、上下文
  长度、并发混合 prefill/decode 或不同模型仍需重测。
- B=1 production TPOT 接近噪声 floor；若机器可锁频或邻居负载消失，应重测 long/short
  paired bench。
- 没有运行时开关；base/fused 对比依赖两个二进制，回滚粒度是整批改动。
- 若后续继续优化 small-M batch GEMV（例如向量宽度、列阻塞或跨投影调度），必须连同本
  epilogue 一起复测；本结果说明 M=8 的 GEMV 形态收益可能远大于单 kernel 边界节省。

## 10. 数据索引

- 分析汇总：`data/2026-12-24-gateup-silu-epilogue/analysis-output.txt`
- CUPTI harness：`bench_ffi_contig_attrib.cu`、`bench_ffi_paged_batch_attrib.cu`
- batch wall harness：`bench_ffi_paged_batch_wall.cu`
- CUDA Graph harness：`bench_gateup_silu_graph.cu`、`bench_gateup_silu_variants*.cu`
- production paired runner：`measure_tinybench_paired.py`、`measure_paged_batch_wall_paired.py`
- 原始 CUPTI：`attrib_final_{base,fused}_r{0,1}.csv.gz`、`attrib_paged_b8_{base,fused}_r0.csv.gz`
- production TPOT/wall：`tinybench-short.jsonl`、`tinybench-long.jsonl`、`paged-batch-wall.jsonl`
- SHA256 登记：`data/SHA256SUMS`
