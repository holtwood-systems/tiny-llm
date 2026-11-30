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

## 边界

- 该收益是 kernel/FFI 层证据，不是 paged-serving closed-loop 吞吐承诺；
  合入后仍需在 paged-serving 用四臂闭环验证 c1/c4/c8。
- 向量路径只在运行时满足 `head_dim%8==0` 与 16B 对齐时启用；不满足时保留
  原标量读取。Qwen2.5-0.5B 的 `head_dim=64` 命中编译期展开路径。
- 本次只改 K/QK 读取。V 侧、warp-per-token 归约、cp.async staging 与
  GQA-packed 均未叠加；其中 GQA-packed 大重构仍维持既有负结果。
