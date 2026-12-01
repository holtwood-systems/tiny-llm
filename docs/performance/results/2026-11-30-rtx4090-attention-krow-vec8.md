# RTX 4090 attention decode K 行 vec8 加载

日期：2026-11-30。硬件：RTX 4090 / sm_89 / CUDA 12.8.61 / driver 570.86.10。
模型：qwen2.5-0.5b-instruct-q4_k_m.gguf。原始数据：
`data/2026-11-30-splitkv-krow-vector/`。

## 结论

decode online-softmax 的 QK 阶段现在在 `head_dim % 8 == 0` 且 K 行指针
16B 对齐时按 `uint4`/16B 读取 K 行，再按原 `d` 升序逐个解包做 FP32 累加；
`head_dim=64` 使用编译期展开，其它几何保留动态向量循环或标量 fallback。
该改动不改变 split/tile/GQA/V 累加结构，也不改变每个 token 的 FP32 加法
顺序。

RTX 4090 证据链为正向：

- 孤立 24 层 CUDA Graph 原型（seq_len=460，Qwen 几何）B=8/split8：
  492.1→230.3 µs（−53.2%）；B=8/split16：610.1→254.5 µs（−58.3%）。
  partial 与最终输出 bitwise 全同。 scalar-unroll 对照臂只有约 −0.9%，
  说明主收益来自更宽的 K 行加载，而不是 `head_dim=64` 常量展开本身。
- 真实 GGUF FFI batch decode graph-on 交替 A/B（B=8、prompt448、每进程
  100 decode step、4 对交替进程）：baseline 平均 3.053145 ms/step，
  vec8 平均 2.832894 ms/step，**−7.21%**；四对配对为 −7.14% 到 −7.32%，
  checksum 全部相同。
- 单序列 direct splitkv 的既有 kernel sweep 口径（与 2026-11-29 归档基线
  对比，作为辅助证据）：split8 11.165→9.728 µs（−12.9%），split16
  10.032→8.477 µs（−15.5%）。

## 正确性与 sanitizer

- 原型：B=1/B=8、split8/split16 的 partial bad=0，output bad=0，
  maxabsdiff=0。
- 全量 `ctest`：285/285 passed，0 failed（部分真实模型用例按既有规则 skip）。
- targeted compute-sanitizer（PagedDirect、splitkv dispatch、batch graph
  bucket 共 12 个用例）：memcheck 0 errors；racecheck 0 hazards / 0 warnings。
- FFI A/B checksum 相同：`1551918391831971210`。

## 2026-12-01 补充：prompt192 FFI 与小形状边界

为贴近 paged-serving work 数据集 prompt 长度（mean 189.845、median 189），
补跑真实 GGUF FFI batch decode graph-on、prompt192、B=8、split8 三组交替
进程 A/B。base 平均 2.804384 ms/step，vec8 平均 2.698177 ms/step，
**−3.79%**；三组 delta 为 −3.815%/−3.742%/−3.804%，checksum 全部相同
（`7959593750005994220`）。原始 CSV：`ffi192_graph_batch_ab.raw.csv`。
该结果说明 prompt448 的 −7.21% 不能直接外推到 serving 短 prompt；serving
端预期收益应更小。

补充 `tiny_llm_kernel_bench --dpa-bench` 小形状 sweep（visible
8/32/64/128/512/1024，block_size 16，split8，base/vec8 独立 binary 顺序
配对）。生产默认 `direct_splitkv:8` 中位数：visible 8/32 分别约
+6.0%/+7.1%（小幅回归，绝对差约 0.4–0.5µs/kernel），visible 64/128
约 −5.4%/−3.9%，visible 512/1024 约 −14.4%/−16.2%。`direct_splitkv`
相对非 split 的 bitwise 字段在若干几何为 false，这是 split-KV 归约顺序的
既有语义，并非 vec8 引入；`within_tolerance` 全为 true。原始 JSONL：
`krow_smallshape_{base,vec8}_v*.jsonl`。该边界不影响 work 数据集
（decode 起始 visible≥128）的 serving 解释。后续实现先做保守修正：
visible<64 时保留标量路径。曾短暂考虑把 direct paged 单遍也固定为标量，
但 RTX 5070 Ti/sm120 复测显示该禁用会让长窗口 direct 单遍明显退化
（visible512 约 0.035→0.044ms，visible1024 约 0.068→0.086ms），说明
RTX 4090 上的 direct 单遍回归具有架构相关性，不能用全局禁用解决；
最终只保留 visible≥64 门控。移除该禁用后的 final sm120 binary 在
visible512/1024 direct 单遍回到 0.0351/0.0678ms，与未禁用 vec8 的
pregate binary 基本持平。生产默认 direct split-KV 与 visible≥64
场景不受影响。

## FFI baseline 链接审计补充

prompt448 早期 FFI 曾使用旧 attention object 前置的链接技巧，因此 baseline
解析路径需要额外审计。后续更贴近 serving 的 prompt192 配对已经不再依赖该
技巧：同一个 `benchffi192.o` 分别链接 `/root/tiny-llm-base/build/libtiny_llm.a`
与 vec8 worktree 构建的独立 `libtiny_llm.a`，生成两个独立 benchmark binary
后交替执行。因而 prompt192 的 −3.79% 与 checksum 相同结论不受 object
前置覆盖是否成功影响；paged-serving 配对也使用两个独立 release binary。

## 边界

- kernel/FFI 层收益不等于端到端吞吐；paged-serving graph-batch 配对闭环
  已确认 TPOT 小幅改善，但 c8 throughput 受 TTFT/排队噪声影响未分辨。
- 向量路径只在运行时满足 `head_dim%8==0`、16B 对齐且 visible≥64 时启用；
  不满足时保留原标量读取。Qwen2.5-0.5B 的 `head_dim=64` 命中编译期展开
  路径。半字解包使用显式位提取，不依赖严格别名行为。
- RTX 5070 Ti/sm120 数据只用于新增架构的正确性与相对方向复核，不覆盖
  RTX 4090 serving 结论。它显示 direct 单遍禁用会造成架构相关退化，因此
  最终没有保留该禁用；raw JSONL 为 `krow_gate_sm120_{pregate,gated,final}_bs16.jsonl`。
  同一 final binary 在 RTX 5070 Ti/sm120 + CUDA 13.3 下 ctest 285/285 通过；
  prompt192 FFI graph-on B=8 split8 两轮交替为 pregate 3.638–3.666ms/step、
  final 3.649–3.672ms/step，差异约 0.15%–0.30% 且 checksum 均为
  `7959593750005994220`，原始 CSV 为 `ffi192_graph_batch_sm120_ab.raw.csv`。
- 本次只改 K/QK 读取。V 侧、warp-per-token 归约、cp.async staging 与
  GQA-packed 均未叠加；其中 GQA-packed 大重构仍维持既有负结果。
