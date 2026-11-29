# Agent Note: KV OOM 泄漏测试改用进程内分配记账

Status: implemented

## Problem

`KVCacheTest.CreateFailsOnHugeAllocationWithoutLeak` 用 device-wide `cudaMemGetInfo` 比较失败前后的空闲显存。并行 `ctest -j8` 时，同一张 GPU 上其他测试进程的分配会改变该值，造成无代码回归下的假阳性。cuflash 的 mempool 修法不能直接复用：KVCacheManager 使用同步 `cudaMalloc`，实验确认其不计入 CUDA default mempool 的 `UsedMemCurrent`。

## Decision

为 KVCacheManager 的主显存池加入进程内 live-bytes 计数：成功 `cudaMalloc` 后增加，所有 `cudaFree` 路径在释放成功后减少，并通过 `debugLivePoolBytesForTesting()` 暴露显式 test hook。OOM 测试改为比较该计数前后值，同时覆盖成功创建/销毁后的归零语义。计数只覆盖 KV pool，不声称覆盖 append_pos 或其他 CUDA 分配。

## Alternatives considered

- **继续使用 `cudaMemGetInfo`**：零改动，但在并行 ctest 下本质上是跨进程全局口径，假阳性不可避免。
- **复制 cuflash 的 default mempool 记账**：KVCacheManager 使用同步 `cudaMalloc`；远程实验证明 `cudaMalloc` 后 `UsedMemCurrent` 不变化，无法观察该池。
- **改用 `cudaMallocAsync` 只为可测试性**：会让测试口径驱动生产分配契约，扩大行为和性能面，不符合 KISS。
- **把该测试标记为串行**：能避开 ctest 内部竞争，但不能防御同机其他进程，也隐藏而非修正测试口径问题。
- **删除泄漏断言**：最简，但会丢失 create/destructor 释放路径的回归保护。

## Consequences

并行 ctest 下该用例不再被其他进程污染；代价是 KVCacheManager 增加一个原子计数和测试专用读数接口。该计数不是通用显存 profiler，也不替代 sanitizer 或系统级显存观测。

## Verification

RTX 4090 定向、串行与并行 ctest 证据归档在 `docs/performance/results/2026-11-29-rtx4090-kv-oom-accounting.md`。
