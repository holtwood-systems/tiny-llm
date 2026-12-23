# 2026-12-24 RTX 5070 Ti：attention online-softmax 权重复用

> 本报告记录一个小的 bitwise-safe attention 优化：单遍 decode 与 prefill 复用
> online-softmax 的 fp32 权重，split-KV partial 路径则**故意不改成复用**。
> 数字是单模型、单硬件、固定 shape 的 kernel 级证据；本报告不声称 production TPOT/TTFT
> 端到端收益。

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| baseline | `563d286`（continuous split-KV 默认已落地） |
| reuse | 本补丁工作树；只改 `kernels/attention.cu` |
| 原始数据 | `data/2026-12-24-attention-weight-reuse/` |

## 2. 改动与边界

原 tile 循环先为 `sum_tile` 计算 `__expf(scores[i] - m_new)`，随后在 V 累加内层循环对同一
输入再次计算同一个指数。改动后：

- **单遍 decode**（`decode_online_softmax_range<..., kFinalize=true>`）：求 sum 时把
  fp32 weight 写回 `scores[i]`，V 累加复用该值；
- **prefill**：做同样复用；
- **split-KV partial**（`kFinalize=false`）：保留原样重算，不写回 `scores`。

split partial 不改成复用是测量结果，不是疏忽：无条件复用虽然 bitwise 正确，但在
visible=448/512 的 split8 CUDA Graph 微基准中出现约 +1% 到 +5% 的 paired 退化。split
并行度提高后，重复 transcendental 成本多半被访存延迟隐藏，额外 shared store 反而成为
净成本。条件化后 `attention_decode_splitkv_kernel` 的 SASS section 与 baseline 完全相同
（sha256 均为 `900ab9a0…49b2`），因此默认 split8 production decode 路径不应因本补丁
发生 kernel 内性能变化。

收益适用范围因此很窄：显式 `TLLM_ATTN_SPLITKV=1` 的数值 rollback、legacy/direct 单遍
路径，以及所有 prefill。默认 continuous/paged split8 decode 不是本项的收益对象。

## 3. 正确性证据

fixed-input 跨版本 probe 覆盖：连续 decode 单遍与 split1/4/8/16、paged decode 单遍与
split1/8、prefill seq=131，生产形状 Hq=14 / Hkv=2 / head_dim=64。baseline 与条件化
reuse 的输出均为 249088 bytes，sha256 均为：

```text
2ec25afff07826356ee46784efcb7160661a0653bacb0c722dca0a022149ea02
```

即 bitwise 完全一致。该结果支持而不是替代以下门禁：

| 门禁 | 结果 |
|------|------|
| `SplitKvTest.*` / paged direct bitwise / continuous dispatch / attention prefill/decode targeted tests | 52/52 passed |
| 完整 `ctest`（含真实模型门控） | **299/299 passed, 0 failed**（`ctest-output.txt`） |
| targeted `compute-sanitizer` memcheck | 6/6 tests passed，**0 errors**（`sanitizer-attention.txt`） |
| 真实模型 greedy canary | graph on 生成文本与改动前归档一致；graph off 与 graph on 一致（`realmodel-generate-graph-*.out`） |

## 4. CUDA Graph decode attention 微基准

`bench_contig_attention_graph.cu` 捕获 24 次单层 attention replay，5 轮交替 base/reuse
进程顺序。表中为 median of medians。

| visible | 单遍 baseline μs/层 | 单遍 reuse μs/层 | ratio |
|--------:|--------------------:|-----------------:|------:|
| 32 | 5.479 | 5.037 | **1.088×** |
| 64 | 6.659 | 5.719 | **1.164×** |
| 128 | 11.007 | 9.284 | **1.186×** |
| 256 | 20.920 | 17.338 | **1.207×** |
| 448 | 36.517 | 30.013 | **1.217×** |
| 512 | 41.440 | 33.555 | **1.235×** |
| 1024 | 80.563 | 65.835 | **1.224×** |
| 2048 | 161.097 | 133.447 | **1.207×** |

split4/8/16 的条件化 kernel 与 baseline 的 split partial SASS 相同；重复测量仍有
约 ±2–5% 的 run-to-run 噪声，因此不对 split 路径作任何方向性性能声明。完整表见
`decode_conditional_summary.txt`；无条件复用的反证见 `decode_unconditional_summary.txt`。

## 5. Prefill attention 微基准

`bench_attention_prefill.cu` 对同一 seq 连续 launch kernel，5 轮交替 base/reuse 进程顺序。

| seq | baseline median | reuse median | ratio |
|----:|----------------:|-------------:|------:|
| 64 | 0.0198 ms | 0.0187 ms | 1.061× |
| 128 | 0.0552 ms | 0.0529 ms | **1.043×** |
| 256 | 0.1849 ms | 0.1819 ms | **1.017×** |
| 448 | 0.5316 ms | 0.5263 ms | **1.010×** |
| 512 | 0.6863 ms | 0.6787 ms | **1.011×** |
| 1024 | 2.6932 ms | 2.6229 ms | **1.027×** |

seq=32 的 paired range 跨零，不列入收益声明。prefill 收益真实但很小；长 prompt TTFT 还
受 GEMM 与其他 prefill 阶段支配，本文不外推 TTFT 百分比。

## 6. 结论与重访触发

- 落地的是**条件化**复用：单遍 decode + prefill；split partial 保持原机器码。
- 可靠声明：bitwise 不变、单遍 decode attention kernel 约 1.09–1.24×、prefill attention
  kernel 在 seq≥128 时约 1.01–1.04×。
- 不可靠/不声明：默认 split8 decode TPOT、production TTFT、batch>1、其他 GPU 架构。
- 若未来 split partial 的瓶颈从访存延迟隐藏转为 compute 受限，或 shared-memory 成本结构
  改变，可用 `decode_unconditional_summary.txt` 的 harness 重测“split 也复用”。
