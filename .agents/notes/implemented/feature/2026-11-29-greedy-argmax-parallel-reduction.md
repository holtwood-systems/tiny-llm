# Agent Note: greedy argmax 两趟并行归约

Status: implemented

## Problem

CUPTI activity 归因（RTX 4090、真实 Qwen2.5-0.5B、FFI decode）显示
`greedy_argmax_kernel` 每 step 固定 ~133–136us，与 batch 行数无关：

- 每个序列行只有 1 个 block（256 线程）串行扫描 151936 词表，
  grid=B（1–8）个 block 在 128 SM 的 GPU 上利用率 <7%；
- 该行显存流量仅 304KB/行，纯延迟/并行度受限，不是带宽受限；
- 占 decode step 墙钟比例：B=1 graph 2.08ms 中约 6.4%，B=8 graph
  3.46ms 中约 3.9%，是排名第三的 kernel 类别且明显属于浪费。

## Decision

用确定性的两趟归约替换单 block 扫描，精确保持现有语义：

1. partial kernel：`<<<dim3(rows, S), 256>>>`，每个 block 扫描该行的一个
   连续词表切片，用与现状完全相同的 `is_better`（值降序、索引升序）
   与 NaN 跳过规则计算切片最优，写入静态 device workspace。
2. reduce kernel：`<<<rows, S>>>` 每行一个 warp 归约 S 个 partial，
   同样的 `is_better`；`logits[0]` 为 NaN 时返回 0 的边界语义在
   reduce 中保留。
3. 正确性依据：`is_better` 定义全序，max 归约满足结合律/交换律，
   与切片划分无关；空切片产出单位元 `(-INF, vocab_size)` 永不胜出，
   与单 block 扫描逐项对照等价。
4. workspace 用编译期固定大小的 `__device__` 静态数组（8 行 × 32 切片），
   避免 cudaMalloc 破坏 CUDA graph capture；rows>8 回落现有单 block
   kernel。静态数组跨流不可重入，本引擎单进程单实例顺序使用，约束写入
   头文件注释。

## Rejected alternatives

- **每行单 block 加宽到 1024 线程**：改动最小，但并行度仅 ×4
  （~135→~34us），仍只用 8 个 SM；两趟可到 ~5–10us。
- **atomicMax 打包 (value,index) 单趟**：无需 workspace，但浮点到位序的
  单调变换加 NaN/平局语义 bit 级技巧复杂、验证成本高；两趟归约逻辑
  直白且逐项可对照。
- ** cooperative groups 网格同步单 kernel**：grid sync 不能被 CUDA
  graph capture，直接排除。

## Verification

- 既有 `test_ffi.cpp` argmax 单/批量测试不动 API 直接覆盖新实现；
- 补充切片边界/全 NaN 行/平局索引的 oracle 对照测试；
- 远程 RTX 4090 ctest + FFI 归因 harness 复测量化收益。

## Result（2026-11-29 RTX 4090 实测）

- argmax kernel 每 step 135.9→8.0us（B=8，17×）；交替 A/B 墙钟：
  B=8 graph 3.464→3.343ms/step（−3.5%）、B=1 graph 2.185→2.012ms/step
  （−7.9%）。
- ctest 281/282（1 个模型依赖跳过，0 失败）；FFI/graph/eager checksum
  逐位一致。
- 证据：`docs/performance/results/2026-11-29-rtx4090-cupti-kernel-attribution.md`。
- 测量教训：非交替的跨 session 对比一度显示"wall 未变"（时钟漂移），
  交替 A/B 是分离真实收益的必要手段。

## 备选方案

- 单 block 内多次往返扫描：放弃，并行度仍为 256 线程，无法填满 SM。
- 动态 workspace cudaMalloc：放弃，破坏 CUDA graph capture 且引入分配开销。
- cub DeviceReduce：放弃，引入块间不确定性且需额外依赖，tie-break 语义需手工包装。

## 结果与代价

- 收益：B=8 kernel 耗时 135.9→8.0us/step（17×）；FFI graph 交替 A/B wall B=8 −3.5%、B=1 −7.9%；serving 闭环 c8 graph-batch TPOT −3.5%、c1 −6.5%（paged-serving 复测包证据）。
- 代价：静态 __device__ workspace 跨流不可重入，依赖引擎单实例顺序调用（已在实现注释披露）；rows>8 或小词表回落原路径。
- 正确性：is_better 为全序、归约可结合可交换，tie-break 与 NaN 语义逐位保持；ctest 281/282（1 个缺模型跳过）。
