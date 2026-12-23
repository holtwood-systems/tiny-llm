# 2026-12-23 RTX 5070 Ti：M=1 融合后归因再分布、GEMV 延迟地板证伪实验与 epilogue 融合探针

> M=1 融合投影落地（`49362e7`）后的瓶颈再测量与三个后续优化方向的实验结论：
> (1) GEMV kernel 级微优化（load 流水化）**被证伪**——编译器已在批量流水化，
> 小 N GEMV 的耗时是结构性延迟地板；(2) 纯流式探针证明 kernel 计算开销为零——
> 唯一杠杆是减少 kernel 数量；(3) epilogue（bias+rope+scatter）融合探针：
> graph 口径段加速 2.3x 但端到端上限仅 ~2%，且 bitwise 在探针层面未闭合，
> 暂作 proposed 不实施。**单模型单硬件快照，不构成跨硬件结论。**
>
> **后续更新（同日）**：bitwise 阻塞项已定位为探针参考链索引 bug 与隐式 FFMA
> contraction 两层问题；显式化 RoPE 舍入顺序后契约闭合，epilogue 融合已生产落地。
> 当时“暂缓实施”的判断只代表 bitwise 未闭合前的证据状态；落地证据见
> [2026-12-23-rtx5070ti-qkv-epilogue-fusion](2026-12-23-rtx5070ti-qkv-epilogue-fusion.md)。

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-23 |
| GPU | RTX 5070 Ti（16303 MiB），compute capability 12.0 |
| 驱动 / CUDA | 616.56 / driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，inter 4864） |
| 基线 | master `49362e7` 之后（M=1 融合已启用，cc 12.x 门控） |
| 原始数据 | `data/2026-12-23-gemv-mlp-and-epilogue-probes/`（探针源码、输出、归因 CSV） |

## 2. M=1 融合后的瓶颈再分布（CUPTI eager 归因，B=1）

每 step 317 kernels / 1668μs（eager 核时和；graph wall 与此相近）：

| 类别 | 时间 | 占比 | kernel 数 |
|------|------|------|-----------|
| 未融合 o/down GEMV + lm_head | 637μs | 38.2% | 49 |
| 融合 qkv/gateup GEMV | 394μs | 23.6% | 48 |
| attention（splitkv 主体 + combine） | 310μs | 18.6% | 48 |
| rmsnorm（含已融合 add_rmsnorm） | 155μs | 9.3% | 49 |
| elementwise（bias/silu/add） | 100μs | 6.0% | 73 |
| kv scatter + rope | 67μs | 4.0% | 48 |
| sampling | 6μs | 0.4% | 2 |

GEMV 效率与 warp 数呈单调关系：qkv（1152 warps）33%、o/down（896 warps）~45%、
gateup（9728 warps）76%、lm_head fp16（约 4.8k warps）92%——表面看像
"内存级并行度（MLP）不足"，引出第 3 节的实验。

## 3. 实验一：GEMV load 流水化 —— 证伪

**假设**：小 N GEMV 每 lane 每迭代仅 4 字节权重在飞，手工加深 load 流水
（不改变每 lane 累加顺序，bitwise 结构性安全）可提升带宽利用率。

**实现与验证**：`bench_m1_pipe.cu` 三个变体（模索引环形缓冲、命名寄存器
chunk4、pragma unroll），全部 bitwise bad_bits=0。性能（6 轮配对均值比）：

| 形状 | base | chunk4 ratio | 结论 |
|------|------|--------------|------|
| down（N896 K4864） | 11.8μs（376 GB/s） | **1.010x** | 零收益 |
| o（N896 K896） | 6.6μs（124 GB/s） | 1.013x | 零收益 |
| qkv（N1152 K896） | 6.4μs（163 GB/s） | 0.986x | 零收益 |

模索引环形缓冲变体反而 0.59-0.65x（寄存器数组被扔进 local memory——实现陷阱本身
有防坑价值）。**SASS 证据**：`cuobjdump` 显示 base kernel 编译器已批量发射
8-10 个连续 LDG——流水化早已存在，手工加深无新增收益。假设证伪。

## 4. 实验二：纯流式读探针 —— 真正的地板是结构性的

`bench_stream.cu`：无计算的纯 uint4 流式读，同形状同 warp 布局：

| 形状 | 纯读时间 | 纯读带宽 | 对应 GEMV 时间 |
|------|----------|----------|----------------|
| lmhead-like（152k warps） | 324.8μs | 838 GB/s | 322μs（**98% 无差异**） |
| gateup-like（9728 warps） | 13.8μs | 632 GB/s | 12.75μs |
| down-like（896 warps） | 8.6μs | 507 GB/s | 11.8μs |
| o-like（896 warps） | 6.6μs | ~121 GB/s | 6.6μs（**完全相同**） |
| qkv-like（1152 warps） | 7.6μs | ~136 GB/s | 6.4μs |

**结论**：GEMV 计算在内存流之上零开销；小 N kernel 耗时由依赖延迟链 +
kernel 启动/排空地板决定，与带宽和计算均无关。**唯一结构性杠杆是减少
kernel 数量/合并工作**——这实证了本仓融合战略方向的正确性，同时关闭了
"kernel 内微优化"一整条错误路线。

## 5. 实验三：epilogue（bias+rope+scatter）融合探针 —— 上限 2%，暂缓

每层三个小 kernel：bias 1.51μs + rope 1.32μs + scatter 1.48μs（eager 口径）。
融合设计干净：rope 对 (d, d+half_d) 的 bias 加法与旋转同线程顺序完成，
零跨线程依赖；k/v 终值同线程直写分页 cache，省 k_buf/v_buf 中间往返。

探针结果（`bench_epilogue.cu`）：

- **方法学教训**：eager 链计时测的是 CPU launch 开销（每 kernel ~8μs），
  对 graph 生产路径完全失真；改 CUDA graph 捕获重放后才得有效数字
- graph 口径：3-kernel 链 58μs/24层 vs 融合 25μs/24层，**段加速 2.3x**，
  每层省 1.38μs → 每 step ~33μs ≈ **端到端 ~2%**
- bitwise：最小化复现（`dbg_rope.cu`）0/64 证明原理可行；但完整探针存在
  稀疏末位差异（q 124/896、pool_k 单行）未定位——不排除 harness 逻辑 bug
  或 fp contraction 上下文差异

**决策：暂缓实施，转 proposed 笔记**。理由：(1) ~2% 边际收益不抵集成复杂度
（须覆盖 direct-paged/contiguous/batch/prefill 全部变体）与数值契约风险；
(2) bitwise 未闭合前不得进生产；(3) 仓内 preload 审计教训——孤立段收益须先
经组合链验证，而 2% 在噪声边缘。重访触发：batch decode 普及时 epilogue
权重上升、或跨层 add_rmsnorm 等同族融合打包实施时一并评估。

## 6. 边界

- 全部数字绑定 RTX 5070 Ti + 本模型几何；kernel 延迟地板的具体数值随架构变
- attention 310μs（短 ctx 下纯延迟约束）尚未深挖——num_splits 网格在 graph
  捕获时固定，长短上下文的结构权衡是未来调查对象
- 归因 CSV 为 eager 口径；graph 内 kernel 排序/重叠略有差异
