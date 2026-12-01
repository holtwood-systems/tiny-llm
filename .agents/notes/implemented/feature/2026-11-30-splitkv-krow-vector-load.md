# Agent Note: split-KV attention K 行向量加载

Status: implemented

## Problem

direct split-KV attention 在当前 B=8 生产配置下约占 kernel time 15%。既有
GQA-packed 原型已经证明“减少 GQA 重复读取”的内存共享收益真实存在，但其
并行度下降与串行归约同步成本抵消收益，不能生产化（见
[2026-11-30-gqa-packed-splitkv-attention](../../rejected/feature/2026-11-30-gqa-packed-splitkv-attention.md)）。
这并不排除另一类更小的缺口：原 QK 循环由一个线程对同一 token 的 K 行
逐 half 串行读取，单条 load 只有 2 字节；`head_dim=64` 时一行本是连续
128 字节，可以用更宽的向量加载降低 load 指令数并提高每线程在途字节数，
同时不改变每个 token 的 FP32 累加顺序。

## Decision

decode online-softmax 的 QK 阶段在 `head_dim % 8 == 0` 且当前 K 行指针
16B 对齐时按 `uint4`/16B 读取 K 行，再按原 `d` 升序逐个解包做 FP32 累加；
`head_dim=64` 使用编译期展开，其它满足倍数与对齐条件的 head_dim 使用动态
向量循环，不满足条件时保留原标量路径。tile、split、GQA 映射、online
softmax、V 累加和 CUDA Graph launch 形状不变。

## Evidence

原始数据在 `docs/performance/results/data/2026-11-30-splitkv-krow-vector/`，
摘要见 `docs/performance/results/2026-11-30-rtx4090-attention-krow-vec8.md`。

- 孤立 24 层 CUDA Graph 原型（RTX 4090、seq_len=460、Qwen 几何）
  B=8/split8 为 492.1→230.3 µs（−53.2%），B=8/split16 为
  610.1→254.5 µs（−58.3%）；partial 与输出 bitwise 全同。
- scalar-unroll 对照臂在同一原型框架下只有约 −0.9%，说明主收益来自
  K 行向量加载，而不是 `head_dim=64` 常量展开本身。
- 真实 GGUF FFI batch decode graph-on 交替 A/B（B=8、prompt448、100
  decode step/进程、4 对进程）：3.053145→2.832894 ms/step（−7.21%），
  checksum 相同。
- 全量 ctest 285/285 通过；targeted memcheck 0 errors，racecheck
  0 hazards / 0 warnings。
- prompt192 FFI 配对（贴近 serving work 平均 prompt）为 −3.79%，checksum
  相同；小形状 sweep 显示 visible 8/32 的 direct splitkv8 有 0.4–0.5µs
  级小幅回归，visible≥64 转为正收益。paged-serving 配对闭环证据见
  paged-serving `benchmarks/serving/results/2026-11-30-RTX4090-krow-vec8/`。

## Alternatives considered

- GQA-packed 大重构——它消除 7 倍重复 KV 读取的最强理由仍然成立；但既有
  RTX 4090 原型已显示最优配置仍慢 7%，本轮不重开该路线。
- warp-per-token QK 归约——内存访问更规则且并行粒度更细；但会改变每个
  token 的 FP32 加法顺序，失去当前 bitwise 论证，未采用。
- cp.async / shared-memory staging——更符合 Hopper 头部方案的流水线方向；
  但会引入额外 smem 写读、同步和容量约束，在 load width 已被证明是主因后
  才可单独评审，本轮不叠加变量。
- 只保留孤立原型不生产化——风险最低；但原型 bitwise 与交替 FFI 收益均
  明确，且生产实现保留运行时 fallback，因此采用小范围生产接入。

## Consequences

收益：QK 阶段 K 行 load width 从 2B 提高到 16B；RTX 4090 FFI graph batch
decode 实测 step time 降低约 7.2%，且输出 checksum 相同。实现范围小，
不引入新 workspace、launch 形状或数值重排。

代价与边界：`decode_online_softmax_range` 增加运行时 alignment/head_dim
分支；`head_dim=64` 有编译期展开专用路径，其它几何的性能未单独证明。
paged-serving graph-batch 配对闭环显示 TPOT p50 c1–c8 下降
1.7%–2.9%、c1–c4 throughput 提升约 1.3%–1.4%，因此现在可以把结论限定为
小幅 serving 正收益；c8 throughput 受 TTFT/排队噪声影响未分辨。
若未来改 K/V pool 布局或引入非 16B 对齐视图，必须保留现有运行时
fallback 语义。
