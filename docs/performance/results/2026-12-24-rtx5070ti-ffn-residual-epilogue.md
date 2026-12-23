# 2026-12-24 RTX 5070 Ti：FFN down projection residual epilogue 融合

> 本报告记录把 FFN 末尾的 `w8a16_matmul_permuted(... -> ffn_output) +
> add_inplace(hidden, ffn_output)` 合并为 down projection residual epilogue 的数值契约、
> 正确性门禁与 kernel 归因。**单模型、单硬件、单量化变体快照；本优化收益小于
> production TPOT 噪声 floor，不能把本文数字写成稳定端到端加速。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，intermediate 4864） |
| baseline | `cf31796`（连续 KV epilogue 已落地） |
| fused | 本补丁工作树；除 FFN residual epilogue 外与 baseline 相同 |
| 原始数据 | `data/2026-12-24-ffn-residual-epilogue/` |

## 2. 数值契约与生产门控

原链路的舍入序列是：

1. down projection GEMV 在 fp32 中归约，输出先 round 到 half 并写入 `ffn_output`；
2. `add_inplace` 读回 half 结果，与 `hidden` 的 half 输入转 fp32 相加；
3. 加法结果再次 round 到 half 写回 `hidden`。

fused kernel 在同一 warp 完成某个输出元素的原有归约后，先显式执行同样的
`__float2half(sum)`，再按 `add_inplace` 的操作数顺序执行 fp32 加法并 round 写回
`hidden`。每个输出元素本来就由 warp-per-output-column kernel 的 lane0 完整拥有，
没有跨线程数据交换，也不改变 lane-k 子集或归约顺序。

生产入口只在 fast permuted small-M 路径可用时启用：M∈{1,2,4,8}、K%128==0、
group_size%128==0、转置/置换权重指针齐全且未启用 reference 诊断。prefill、大 batch、
非 conforming layout 或缺指针时回退原 `w8a16_matmul_permuted + add_inplace`。
fused 成功时不写 `ffn_output` 终值；该 scratch 不再可作为 fused 路径的 down
projection 输出使用。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `W8A16MatMulTest.PermutedResidualEpilogueMatchesMatmulAddBitwise` | M=1/2/4/8、生产 down 形状 N=896/K=4864/gs=128 及非生产尾形全量 bitwise 一致 |
| `W8A16MatMulTest.PermutedResidualEpilogueRejectsNonConforming` | M=3、gs=64、K=96 均拒绝并走回退 |
| 完整 `ctest` | **293/293 passed**（`ctest-output.txt`；真实模型门控在另行列出） |
| targeted `compute-sanitizer` memcheck | 2/2 passed，`ERROR SUMMARY: 0 errors`（`sanitizer-output.txt`） |
| 真实模型 `InferenceEngineTest.CudaGraphsGenerateMatchesNonGraph` | graph on/off greedy 逐 token 一致（`realmodel-graph-output.txt`） |
| FFI strategy 2 真实模型 decode checksum | base/fused 逐 step checksum 相同；20-step final checksum 均为 `10143092167174866767`（`attrib-summary.txt`） |

## 4. 24 层 CUDA Graph 段

`bench_ffn_residual_epilogue.cu` 捕获 24 层生产 down 形状（K=4864→N=896）：
原链为 `w8a16_matmul_permuted + add_inplace`，新链为单个
`w8a16_matmul_permuted_residual`。event 计时、每次重放 20 次、9 轮取 median：

| 口径 | 原两 kernel 链 | 融合单 kernel | ratio |
|------|---------------:|--------------:|------:|
| 24 层 graph replay median | 0.15159 ms | 0.13927 ms | **1.088×** |

折算节省 **12.32 μs/step**（约 0.51 μs/层）。该段包含 down GEMV 本体，因此收益
比例低于 epilogue-only 段；它仍只是机制证据，不代表端到端 TPOT。

## 5. 真实模型 FFI strategy 2 kernel 归因

沿用 continuous FFI CUPTI harness（B=1、prompt 448、4 warmup 后测 20 step；
FFI strategy 2 本身不走 CUDA Graph）：

| round | base kernels/step | fused kernels/step | base median total kernel μs | fused median total kernel μs | total delta |
|------:|------------------:|-------------------:|----------------------------:|-----------------------------:|------------:|
| 0 | 245 | 221 | 3383.049 | 3373.325 | -9.723 μs（-0.287%） |
| 1 | 245 | 221 | 3383.724 | 3355.720 | -28.003 μs（-0.828%） |

所有进程、所有 step 的 kernel 数均为 **245→221**，正好减少 24 = 每层少 1 个
`add_inplace` × 24 层。kernel 名称检查确认：base 中 `add_inplace_kernel` 每层出现，
fused 中消失；`w8a16_matmul_smallm_permuted_residual_kernel` 出现，且普通
`w8a16_matmul_m1_permuted_kernel` 次数减半（只剩 attention output projection）。

按执行顺序把 base 中每层的两个 `m1_permuted` 分开（attention output projection 在前、
FFN down projection 在后）后，down+add 子链与 fused residual 的 device-time 算术和为：

| round | base down matmul | base add | base down+add | fused residual | ratio |
|------:|-----------------:|---------:|--------------:|---------------:|------:|
| 0 | 233.214 μs/step | 28.046 μs/step | 261.274 μs/step | 235.123 μs/step | **1.111×** |
| 1 | 232.860 μs/step | 28.425 μs/step | 261.395 μs/step | 234.430 μs/step | **1.115×** |

该子链算术和两轮稳定节省约 **26.2–27.0 μs/step**（约 1.1 μs/层）。CUDA Graph event
段的墙钟收益更小（12.32 μs/step），因为 graph 内 kernel duration 算术和不等价于
端到端墙钟。total kernel duration 两轮下降方向一致但幅度不稳定；结合既有 base/base
噪声 floor（平静窗口约 ±0.8%，跨批次漂移更大），本文**不声称 production graph TPOT
改善**。最强结论是：数值逐位等价、每层少一个 graph/kernel 节点，down+residual
子链的孤立 kernel 时间稳定下降。

## 6. 边界与重访触发

- 仅 fast permuted small-M decode 使用 fused kernel；prefill 与大 batch 仍走原链。
- M=2/4/8 有 bitwise 单测，但本报告的 graph 段与 FFI 归因都是 B=1；batch TPOT 未测。
- fused 路径不写 `ffn_output` 终值，未来新增消费者不能假设该 scratch 在 decode 中有效。
- 没有运行时开关；base/fused 对比依赖两个二进制，回滚粒度是整批改动。
- 若后续实现 gate/up+SiLU-mul 或跨层 add+RMSNorm，应把 FFN 小 kernel 链作为整体复测，
  避免把多个小于噪声 floor 的改动分别包装成端到端收益。
