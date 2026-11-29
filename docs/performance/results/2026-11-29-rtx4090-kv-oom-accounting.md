# 2026-11-29 RTX 4090 KV OOM 泄漏测试口径修复

## Provenance

RTX 4090 / sm_89 / CUDA 12.8，Release 构建。该证据是测试口径与工程治理记录，不是性能优化报告。

## 根因

原 `KVCacheTest.CreateFailsOnHugeAllocationWithoutLeak` 使用 device-wide `cudaMemGetInfo`。并行 `ctest -j8` 中，同一张 GPU 上的其他测试进程会同时分配/释放显存，因此空闲显存差值不能归因于本进程。

cuflash 的 default mempool 修法不能直接复用：KVCacheManager 使用同步 `cudaMalloc`。探针 `cuda-malloc-mempool-probe.csv` 显示 `cudaMalloc` 前后 default mempool `UsedMemCurrent` 均为 0，说明该计数观察不到 KV pool。

## 修复口径

- KV pool 成功 `cudaMalloc` 后增加进程内 live-bytes；
- 所有 `cudaFree` 路径在释放成功后减少；
- 测试通过 `debugLivePoolBytesForTesting()` 比较前后值；
- 同一用例同时覆盖 huge allocation 失败路径和成功创建/销毁路径。

## RTX 4090 验证

| 口径 | 结果 |
|---|---|
| 定向 `KVCacheTest.CreateFailsOnHugeAllocationWithoutLeak` | passed |
| 串行 `ctest --output-on-failure` | **277/277 passed** |
| 并行 `ctest -j8 --output-on-failure` | **277/277 passed** |

原始日志：`data/2026-11-29-kv-oom-accounting/`。

## 边界

live-bytes 只覆盖 KVCacheManager 主显存池，不是通用 CUDA 显存 profiler，也不覆盖 append_pos 或其他 DeviceBuffer。并行验证只证明该测试不再被 ctest 内并发进程污染，不证明 GPU 上不存在其他外部进程干扰。
