# Agent Note: greedy argmax 两趟并行归约

Status: implemented

## Problem

`greedy_argmax_kernel` 每行只 launch 一个 block（256 线程）扫描 151936 词表，
B=1 grid=1、B=8 grid=8，并行度饥饿；CUPTI 归因显示耗时固定约 135us/step，
占 B=1 kernel 时间 5.5%，且为固定成本不随 B 摊薄。

## Decision

`kernels/sampling.cu` 实现两趟并行归约：`batch_size <= 8 && vocab_size > 256` 时，
partial kernel grid (32, batch_size) 每行 32 个连续切片各自 block 内归约写入静态
`__device__` workspace，reduce kernel 每行一个 warp 对 32 个 partial 做 shuffle 归约。
rows > 8 或小词表回落原单 block 路径。

语义保持论证：`is_better`（值降序、index 升序）为全序，归约可结合可交换，
结果与切片划分无关；NaN 不参与比较、首项 NaN 固定返回 0 的语义逐位保持。
静态 workspace 避免 cudaMalloc，不破坏 CUDA graph capture；代价是跨流不可重入，
依赖引擎单实例顺序调用（已在实现注释披露）。

## Alternatives considered

- 单 block 内多次往返扫描：放弃，并行度仍为 256 线程，无法填满 SM。
- 动态 workspace cudaMalloc：放弃，破坏 CUDA graph capture 且引入分配开销。
- cub DeviceReduce：放弃，引入块间不确定性且需额外依赖，tie-break 语义需手工包装。

## 结果与代价

- kernel 级：B=8 argmax 每 step 135.9→8.0us（17×）。
- FFI graph 交替 A/B（3 轮）：B=8 3.464→3.343ms/step（−3.5%）；B=1 2.185→2.012
  （−7.9%）。初次非交替测量曾出现 wall 不变的时钟漂移假象，交替测量为必要方法。
- serving 闭环（paged-serving RTX 4090 复测包）：c8 graph-batch TPOT p50 −3.5%、
  c1 −6.5%，与 FFI 预测吻合。
- 正确性：ctest 281/282 通过（1 个缺第二模型跳过），0 失败。
- 代价：静态 workspace 跨流不可重入；rows>8 或小词表不受益。
