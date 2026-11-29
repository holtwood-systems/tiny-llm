# 2026-11-29 direct+splitkv8 targeted compute-sanitizer

RTX 4090 / sm_89 / CUDA 12.8，对默认翻转后的关键路径做 targeted sanitizer。
GTest filter：

```text
PagedDispatchTest.DefaultDirectUsesSplitKv8WhileLegacyDefaultsToSinglePass:
PagedDispatchTest.SplitKvEntryActuallyWritesPartials:
SplitKvTest.GraphReplayWithGrowingVisibleMatchesEager:
FfiPagedDispatchTest.BatchDecodeGraphBucketsMatchScalar
```

覆盖 direct+splitkv 默认语义、partials 写入、splitkv CUDA Graph capture/replay
增长 visible 一致性，以及 FFI batch decode graph bucket 路径。

- `racecheck.log`：4/4 passed，**0 hazards / 0 errors / 0 warnings**
- `memcheck.log`：4/4 passed，**0 errors**

边界：这是 targeted kernel/FFI/graph 路径，不是全量 275 用例 sanitizer，也不是
真实 GGUF 模型端到端 canary。
