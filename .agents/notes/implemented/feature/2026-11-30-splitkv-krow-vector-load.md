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
16B 对齐时按 16B 粒度读取 K 行，再按原 `d` 升序逐个解包做 FP32 累加；
`head_dim=64` 使用编译期展开，其它满足倍数与对齐条件的 head_dim 使用动态
向量循环，不满足条件时保留原标量路径。tile、split、GQA 映射、online
softmax、V 累加和 CUDA Graph launch 形状不变。解包使用显式 16-bit 位提取
和 `__ushort_as_half`，不依赖 `reinterpret_cast<const half2*>(&x)` 的严格
别名行为。外层行读取集中在 `qk_load_vec8`：CUDA>=11.2 用
`__builtin_assume_aligned` 保留 16B load codegen，再用 `memcpy` 复制到
`uint4` 对象表示；CUDA 11.0/11.1 没有该 device builtin，保留原
`reinterpret_cast<const uint4*>` fallback 以维持 CUDA 11.0+ 兼容。

小形状 sweep 后补充保守门控：可见长度 `<64` 时仍走标量路径，避免
visible 8/32 的 0.4–0.5µs 级回归；visible≥64 后按对齐条件启用 vec8。
曾按 RTX 4090 sweep 把 direct paged 单遍也固定为标量，但 RTX 5070 Ti/sm120
复测显示该全局禁用会让长窗口 direct 单遍明显退化，说明该现象具有架构
相关性；最终不保留 direct 单遍禁用。生产默认 direct split-KV、
contiguous/legacy 以及 visible≥64 路径仍使用 vec8。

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
  相同；该 prompt192 配对使用 `/root/tiny-llm-base/build/libtiny_llm.a` 与
  vec8 worktree 的独立 `libtiny_llm.a` 分别链接两个 benchmark binary，不依赖
  旧 object 前置覆盖，因此关闭了 FFI baseline linking 疑问。小形状 sweep
  显示 visible 8/32 的 direct splitkv8 有 0.4–0.5µs 级小幅回归，
  visible≥64 转为正收益；后续实现按该边界加入 visible≥64 门控。RTX 5070
  Ti/sm120 复核证明不能把 direct 单遍全局禁用当成通用修复；移除该禁用后
  visible512/1024 direct 单遍恢复与未禁用 vec8 binary 基本持平，同 binary
  ctest 285/285 通过；prompt192 FFI 在 sm120 上 checksum 相同、final 与
  pregate 差距约 0.15%–0.30%。进一步 batch100 三臂 sweep 显示 direct 单遍
  长窗口 final 相对 scalar base 约 −21% 到 −22%，contiguous/legacy 长窗口仍有
  架构相关退化；这些不是生产默认路径。memcpy helper 与旧 `uint4` 读取的
  LDG.E.128 指纹均为 30，长窗口稳定路径差异约 ±0.2% 内；helper 版本 ctest
  285/285、memcheck 0 errors、racecheck 0 hazards。scalar base 对 memcpy
  helper final 的 prompt192 FFI 均值约 −3.93%，checksum 相同。paged-serving
  配对闭环证据见 paged-serving `benchmarks/serving/results/2026-11-30-RTX4090-krow-vec8/`。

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
- 无条件改成裸 `memcpy`——形式上最简洁；但 sm120 SASS 对照显示它没有生成
  128-bit load（LDG.E.128=0），会直接丢失本优化的核心收益，因此必须与
  CUDA>=11.2 的 alignment hint 一起使用。
- 为形式化类型安全无条件使用 assume-aligned memcpy——能消除所有路径的
  `uint4` reinterpret 读取；但 CUDA 11.0/11.1 不支持该 device builtin，而项目仍
  声明 CUDA 11.0+，因此保留版本条件 fallback，不提升最低 CUDA 版本。

## Consequences

收益：QK 阶段 K 行 load width 从 2B 提高到 16B；RTX 4090 FFI graph batch
decode 实测 step time 降低约 7.2%，且输出 checksum 相同。实现范围小，
不引入新 workspace、launch 形状或数值重排。

代价与边界：`decode_online_softmax_range` 增加运行时 alignment/head_dim
分支；`qk_load_vec8` 增加一个 CUDA 版本条件分支，现代 CUDA 用 memcpy 改善
对象表示来源，旧 CUDA 11.0/11.1 仍保留惯用 `uint4` reinterpret fallback。
`head_dim=64` 有编译期展开专用路径，其它几何的性能未单独证明。
visible<64 现在刻意保留标量路径，因此这些形状不再享受 vec8 收益，但也
避免已测回归；visible 由 device memory 动态读取，该门控仍保持 CUDA
Graph replay 语义。direct paged 单遍不做全局禁用，避免把 RTX 4090 上的
局部负收益过拟合成跨架构退化；若未来该路径成为生产瓶颈，应先做架构
感知或布局级证据，再考虑专门 dispatch。paged-serving graph-batch 配对闭环显示 TPOT p50 c1–c8 下降
1.7%–2.9%、c1–c4 throughput 提升约 1.3%–1.4%，因此现在可以把结论限定为
小幅 serving 正收益；c8 throughput 受 TTFT/排队噪声影响未分辨。
若未来改 K/V pool 布局或引入非 16B 对齐视图，必须保留现有运行时
fallback 语义。
