# 2026-12-24 RTX 5070 Ti：split-KV combine 融合到最后一个 partial block

> 本报告记录 split-KV decode attention 从“partial kernel + 独立 combine kernel”改为
> “最后一个到达的 partial block 在同一 kernel 内执行 combine”的正确性与性能证据。
> 数字是单模型、单硬件、固定 workload 快照；batch paged 性能、其他 GPU 与其他上下文长度
> 不在本报告声明范围内。

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0，70 SM |
| 驱动 / CUDA | driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，14 Q heads，2 KV heads，head_dim 64） |
| baseline | `c3a84a1`（continuous split8 与 attention weight reuse 已落地） |
| fused | 本补丁工作树；production continuous/paged split-KV 均使用 fused combine |
| 原始数据与分析脚本 | `data/2026-12-24-splitkv-fused-combine/` |

## 2. 设计变化

两段式 split-KV 先写每个 `(qhead, split)` 的 `(m,l,acc)` partial，再等整个 partial kernel
退出后启动独立 combine kernel。fused 版本不改变 partial 布局、split 边界、online-softmax
或 combine arithmetic；它在每个 partial block 完成后执行 caller-owned counter ticket：

1. block 内先 `__syncthreads()`，确保本 block 所有线程的 partial 写已经完成；
2. thread 0 按 CUDA `threadFenceReduction` 的 canonical 协议执行
   `__threadfence() → atomicAdd(counter,1) → __threadfence()`；
3. 第二个 `__syncthreads()` 把 ticket 传播给整个 block；
4. 读到 `num_splits-1` 的最后一个 block 执行与原 combine kernel 相同的 M/L/acc 循环，
   写 output，并用 `atomicExch(counter,0)` 复位 counter。

counter 由 `LayerWorkspace` 按 `batch_row × qhead` 分配并初始化归零；kernel 不使用
device-global 状态。因为每个正常完成的 fused kernel 都把 counter 复原为 0，CUDA Graph
capture/replay 不需要额外 memset 节点。既有的两段式 API 保留，用作 bitwise 对照与诊断；
production transformer 与 kernel bench 改用 additive 的 `*_fused` 入口。

这项改动重访了原 split-KV 设计包中“单 kernel 信号量归约复杂度换不到收益”的判断。
新证据显示收益不只是一次 launch：独立 combine 会把所有 qhead 的 straggler 拉成同一个
kernel 边界；fused fan-in 允许每个 qhead 在自己的 split 全部到达后立即合并。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| fused vs 两段式 continuous/paged | `FusedCombineMatchesTwoPhaseBitwiseAndResetsCounters`：split1/2/4/8 bitwise 一致，counter 归 0 |
| batch fused vs row-wise 两段式 | `BatchedPagedSplitKvMatchesRowwiseKernels`：bitwise 一致，batch×qhead counter 归 0 |
| 既有 split-KV oracle/边界 | 14/14 targeted tests passed，含空段、非法块、短块表、late-max rescale、visible < splits |
| CUDA Graph | 捕获后改变 visible length 并多次 replay，graph 与 eager fused bitwise 一致；每次 replay 后 counter 全 0 |
| targeted sanitizer | memcheck **0 errors**；racecheck **0 hazards** |
| 真实模型 InferenceEngine graph | `CudaGraphsGenerateMatchesNonGraph` 与 split env invalidation 测试通过 |
| FFI fixed-input checksum | base/fused 两轮 final checksum 均为 `10143092167174866767` |
| 真实模型 greedy canary | base/fused 32-token 生成文本相同，sha256 `4265fea6a567ffbd10e3fbec2389762ffa73871558522900b0da421108319a85` |
| sm_120 SASS spot check | fused kernel 含 2×`MEMBAR.SC.GPU` 与 2×strong `ATOMG`，ticket 未降级为无返回 `RED`，见 `sass-fused-fanin.txt` |
| 完整 `ctest` | **300/300 passed**；仅既有缺模型用例跳过，见 `ctest-output.txt` |

fused 与两段式 bitwise 一致是当前 CUDA/toolchain 门禁事实；split>1 与旧单遍路径仍不承诺
bitwise 一致，显式 `TLLM_ATTN_SPLITKV=1` 仍是数值 rollback。

## 4. CUDA Graph attention 微基准

`bench_contig_attention_graph_*.cu` 捕获 24 次单层 continuous split8 attention replay，
base 与 fused 进程交替运行 5 轮。表中是 median of medians；post-replay output hash 在全部
visible 上相同。

| visible | 两段式 μs/层 | fused μs/层 | ratio | paired delta range |
|--------:|-------------:|------------:|------:|-------------------:|
| 32 | 4.725 | 4.361 | **1.083×** | -7.81%..-7.30% |
| 128 | 5.146 | 4.101 | **1.255×** | -20.50%..-19.58% |
| 448 | 7.494 | 5.309 | **1.412×** | -30.17%..-27.77% |
| 1024 | 11.678 | 7.624 | **1.532×** | -35.71%..-34.46% |
| 2048 | 19.986 | 12.136 | **1.647×** | -40.73%..-38.56% |

收益随 visible 增长，支持“消除跨 qhead kernel-boundary straggler”而不仅是“少一个
launch”的解释。

## 5. 真实模型 FFI eager CUPTI 归因

continuous FFI harness 强制 `max_num_blocks=0`，B=1、prompt 448，4 warmup 后测 20 step。
FFI strategy 2 不使用 CUDA Graph；wall time 只作诊断。两轮结果一致：

| round | kernels/step base→fused | attention μs/step base→fused | total kernel μs/step base→fused | checksum |
|------:|--------------------------|-----------------------------:|--------------------------------:|----------|
| 0 | 245→221 | 332.165→193.072（**1.720×**） | 1595.609→1457.207（**-8.67%**） | 相同 |
| 1 | 245→221 | 333.018→192.660（**1.729×**） | 1596.195→1454.345（**-8.89%**） | 相同 |

base attention 中 combine 约 59–60 μs/step；fused attention 的下降约 140 μs/step，
超过 combine kernel 自身时长。这与微基准一致：收益来自消除独立 kernel 边界造成的
跨 qhead 等待，而不是简单少执行 combine 算术。

## 6. production `tiny_llm_bench` 配对测量

`measure_tinybench_paired.py` 每轮交替 base/fused 进程顺序，`--warmup 2 --iters 8`、
`max_tokens=64`，CUDA Graph 默认开启。baseline 是 `c3a84a1` Release 构建。

### 6.1 短 prompt

prompt=`你好`，`prompt_tokens=1`。四轮 delta 为 -0.47%、-2.31%、-0.90%、-1.79%；
median **-1.35%**，范围 -2.31%..-0.47%。方向一致但绝对幅值小，本报告不把短 prompt
作为主要端到端收益声明。

### 6.2 长 prompt

prompt 为 `hello ` 重复 448 次，tokenizer 报告 `prompt_tokens=449`；decode visible window
约为 450–513。

| round | base TPOT p50 | fused TPOT p50 | delta |
|------:|--------------:|---------------:|------:|
| 0 | 1.780070 ms | 1.651090 ms | -7.25% |
| 1 | 1.778780 ms | 1.664830 ms | -6.41% |
| 2 | 1.777280 ms | 1.698790 ms | -4.42% |
| 3 | 1.803230 ms | 1.692220 ms | -6.16% |

median p50 delta **-6.28%**（范围 -7.25%..-4.42%）。这是本报告唯一的端到端 TPOT 声明，
只适用于该模型、硬件、prompt/window 与生成长度。

## 7. 边界与重访触发

- production continuous、paged 单条与 paged batch split-KV 都改用 fused combine；但性能
  测量只覆盖 continuous B=1。paged batch 只有 correctness 证据，不做性能声明。
- 既有两段式 API 保留；production 目前没有运行时开关在 fused/unfused 之间切换。
  `TLLM_ATTN_SPLITKV=1` 仍是数值 rollback，但不是 split8 性能等价 fallback。
- counter 复用依赖既有 workspace 串行语义；同一 workspace 并发多 stream 本来就不安全，
  本设计没有扩大该约束。
- 本项使用 canonical `atomicAdd`+fence 以兼容 CUDA 11.0+/cc7.0+。若项目最低 CUDA 提升到
  11.6+，可重访 `cuda::atomic_ref` 使 acquire/release 链更显式。
- 若未来实现 thread block cluster、改变 split 自适应策略或重写 attention partial，
  必须用同一 graph harness 重测；不能把本次 ratio 外推到其他 split 值或架构。
