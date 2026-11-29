# 2026-11-29 RTX 4090 CUPTI decode kernel 归因（当前 HEAD batch decode）

## 1. 元信息

| 项 | 值 |
|----|-----|
| 日期 | 2026-11-29 |
| GPU | NVIDIA GeForce RTX 4090 24GB（sm_89），driver 570.86.10，CUDA 12.8.61 |
| tiny-llm commit | `cb92453`（测量基线）；归因驱动的 argmax 优化见末节 |
| 模型 | Qwen2.5-0.5B-Instruct Q4_K_M，sha256 `74a4da8c…`（W8A16 加载） |
| 工具 | CUPTI Activity API（kernel 时间戳追踪）；harness 与原始 CSV 见 `data/2026-11-29-cupti-attribution/` |
| 方法动因 | 本机 ncu 因 `ERR_NVGPUCTRPERM` 不可用、无 nsys；**CUPTI activity 与性能计数器是不同权限路径**，探针验证可用后建立本证据 |

## 2. 方法与测量边界

- harness `bench_ffi_kernel_attrib.cu`：真实 GGUF FFI decode，B ∈ {1,2,4,8}，
  prompt 448 token，warmup 4 步后逐 step 采集 kernel 记录（graph/eager 两模式），
  保留 token checksum canary（graph/eager checksum 逐位一致）。
- **边界 1**：CUDA graph replay 内部的 kernel 记录时间戳为零（driver 570
  行为），因此逐 kernel 时长取自 eager 模式；graph 模式仅用于墙钟对比。
  两模式 kernel 名称/数量逐 step 一致（B=8 均 317 个/step），确认同一路径。
- **边界 2**：eager kernel 时长之和略大于 graph 墙钟（B=8：3.74ms vs 3.46ms），
  说明 graph 内背靠背执行的 kernel 实际比 eager 逐测更快（时钟/L2 温度效应），
  类别占比有效，绝对值是 eager 口径上界。
- **边界 3**：B=1 走逐行回落路径（批量门要求行数恰为 {2,4,8}），kernel 构成
  与批量行不同，不与批量行直接比类别占比。
- postprocess（finalNorm+LM head+argmax）在 graph 外 eager 执行
  （memcpy D2H + streamSync 不可捕获），其时间戳在两种模式下均有效。

## 3. 墙钟矩阵（ms/step，4 步均值）

| B | eager | graph | graph 节省 | 节省占 eager |
|---|---|---|---|---|
| 1 | 3.365 | 2.082 | 1.283 | 38% |
| 2 | 3.151 | 2.028 | 1.123 | 36% |
| 4 | 3.889 | 2.756 | 1.133 | 29% |
| 8 | 4.597 | 3.462 | 1.135 | 25% |

graph launch 消除收益约 1.1–1.3ms/step 且近似与 B 无关——这是逐 kernel
launch 间隔的固定成本。**注意与 serving 证据的张力**：paged-serving
closed-loop c8 实测 graph-batch ≈ eager-batch（−0.1%）。两者不矛盾：
FFI harness 是背靠背纯 decode 的最坏序列化情形，而 serving 中 host 侧
调度/HTTP/采样工作与 launch 重叠，launch 开销被隐藏。FFI 数字不能
直接当 serving 收益。

## 4. 逐类别 kernel 时间（eager 口径，us/step）

| 类别 | B=1 | B=2 | B=4 | B=8 |
|---|---:|---:|---:|---:|
| gemm oproj+down（未融合 small-M） | —¹ | 525 | 914 | **1281（34%）** |
| gemm gate/up 融合 | —¹ | 359 | 554 | 650 |
| gemm QKV 融合 | —¹ | 152 | 254 | 337 |
| gemm 逐行（B=1 路径） | 1200 | —¹ | —¹ | —¹ |
| attention（split-KV+combine） | 379 | 399 | 468 | 579 |
| LM head（fp16 small-M） | 289 | 291 | 293 | 313 |
| elementwise（rmsnorm/rope/silu/add/bias） | 380 | 380 | 382 | 380 |
| greedy argmax（优化前） | 133 | 134 | 135 | 136 |
| KV scatter | 54 | 56 | 56 | 55 |
| 其他（gather/copy/尾部 norm） | 2 | 5 | 5 | 4 |
| **kernel 合计** | 2438 | 2302 | 3059 | 3735 |

¹ B=1 回落逐行路径；B=2/4/8 无逐行 GEMM。

## 5. 归因结论（按证据强度排序）

1. **greedy argmax 是纯浪费**（已修复，见第 6 节）：每行单 block（256 线程）
   串扫 151936 词表，grid=B（≤8）个 block 在 128 SM 上利用率 <7%；
   流量仅 304KB/行，固定 ~135us/step 与 B 无关，占 graph 墙钟 3.9%（B=8）
   到 6.5%（B=1）。
2. **oproj/down 未融合 small-M GEMM 是高 B 下最大类别**（B=8 占 34%），
   且随 B 近线性增长（525→914→1281us）。权重流量每 step 固定，若纯带宽
   受限应近似平坦——近线性增长说明这些 kernel 在 M=4/8 已转入
   dequant/计算或并行度受限，而非带宽受限。QKV/gate-up 融合 kernel 的
   单位投影成本低得多（融合 3  operand 14us vs 单 matmul 26.7us），
   oproj/down 是下一个融合/高效 small-M 候选。
3. **LM head 接近带宽地板**：313us 读取 272MB fp16 ≈ 869GB/s 有效带宽
   （RTX 4090 峰值约 1008GB/s），剩余空间不足 15%。
4. **elementwise 是固定成本**（380us 不随 B 变化）：168 个 2–3.6us 的
   小 kernel，延迟受限；在 graph 墙钟中占 11%（B=8）到 18%（B=1）。
   逐层融合（如 bias+rope+scatter 合并）是潜在方向，但单项收益上限
   低于 oproj/down。
5. **attention 摊薄良好**：B2→B8 仅 399→579us（+45%，行数 4×），
   batched split-KV 设计按预期工作。

## 6. 归因驱动的修复：argmax 两趟并行归约

- 改动：`kernels/sampling.cu` 增加 partial（每行 32 block × 256 线程扫切片）
  + reduce（每行单 warp 归约）两趟 kernel，rows≤8 且 vocab>256 启用；
  `is_better` 全序归约与 NaN/平局语义逐项保持，workspace 用编译期
  `__device__` 静态数组避免破坏 graph capture。
- 正确性：ctest 281/282（1 个模型依赖跳过）、FFI 测试 7/7，
  graph/eager checksum 一致。
- 效果（CUPTI）：argmax 每 step 135.9→8.0us（B=8，17×）；
  **交替 A/B 墙钟**（同 session 交替 v1/v2 二进制，各 3 轮 × 6 步）：
  B=8 graph 3.464→3.343ms/step（−121us，−3.5%）、
  B=1 graph 2.185→2.012ms/step（−173us，−7.9%），与 kernel 级预测
  （B=8 ~127us、B=1 ~128us）吻合；B=1 实测更大，与 v1 逐行路径中
  argmax 占比更高一致。
- 测量教训：首次非交替对比显示"wall 未变"（跨 session 时钟漂移所致），
  交替 A/B 才分离出真实收益——与本仓测量方法论的预注册/交替要求一致。

## 7. 边界

- 单模型（Qwen2.5-0.5B W8A16）、单 GPU、固定 prompt 长度与喂固定 token
  的解耦轨迹；不是 serving 吞吐证据，serving 闭环证据见 paged-serving
  `2026-11-29-RTX4090-current-dev13`（优化前基线）。
- argmax 修复后的 serving 端收益未重测；FFI −3.5% 不能直接换算 serving
  TPOT 改善。
- kernel 时长为 eager 口径上界；graph 内 kernel 实际更快（见边界 2）。
