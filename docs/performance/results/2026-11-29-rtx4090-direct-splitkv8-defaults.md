# 2026-11-29 RTX 4090 direct+splitkv8 默认配置验证

## Provenance

RTX 4090 sm_89，CUDA 12.8，Release 构建。性能依据为同日归档的 `2026-11-29-rtx4090-dpa.md`；本报告记录默认翻转后的正确性门禁，不新增端到端性能声明。

## 决策口径

默认 `TLLM_PAGED_ATTENTION` 改为 direct/auto；当实际走 direct/auto 且 `TLLM_ATTN_SPLITKV` 未设置时默认 split=8。显式 legacy 且未设置 split 仍为 1，因此 `TLLM_PAGED_ATTENTION=legacy` 是单点 rollback。选择 8 而非 16 是保守折中：RTX 4090 sweep 中 direct_splitkv=8 相对 legacy 单遍约 1.37×–4.83×，短窗口固定开销低于 16。

## 验证

- `PagedDispatchTest.*`：15/15 passed，新增默认 direct=split8、explicit legacy=single-pass 语义测试。
- 全量 `ctest`：275/275 passed。
- split>1 改变 fp32 归约顺序；正确性依据是 split-KV oracle 容差与同 split 下 direct/legacy bitwise 门禁，不承诺与旧单遍逐位相同。
- 远程无 GGUF，未测真实模型 canary 或端到端 TPOT。

原始日志：`data/2026-11-29-direct-splitkv8-defaults/`。

## Targeted sanitizer

RTX 4090 compute-sanitizer targeted filter 覆盖默认 direct+splitkv 语义、partials、splitkv CUDA Graph replay 与 FFI batch graph bucket：racecheck 4/4、0 hazards / 0 errors / 0 warnings；memcheck 4/4、0 errors。原始日志见 `data/2026-11-29-direct-splitkv8-sanitizer/`。这不是全量 275 用例 sanitizer，也不是真实模型端到端验证。
