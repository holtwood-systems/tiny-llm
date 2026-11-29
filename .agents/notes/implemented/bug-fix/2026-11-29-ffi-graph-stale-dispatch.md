# Agent Note: FFI decode graph 的固化参数与 dispatch key

Status: implemented

## Problem

scalar FFI decode CUDA Graph 有两个相互独立但同源的固化问题。第一，`visible_blocks` 来自首个 decode 的 host 块数，却会作为 `table_len` 固化进 attention kernel；块表随后增长时，graph replay 仍按首个块数截断，真实 Qwen2.5-0.5B FFI row-graph checksum 与 eager 不一致。第二，graph replay 绕过 `TLLM_PAGED_ATTENTION` / `TLLM_ATTN_SPLITKV` 的每次调用解析，运行中修改或注入非法值后仍重放旧 kernel 配置。

## Decision

scalar decode 视图的 `visible_blocks` 在 decode 路径固定为 `max_num_blocks`；该值只是块表越界保护，实际遍历仍由 device `decode_len` 界定。prefill 不进 graph，仍使用本次块表长度。

scalar graph 与 batch graph bucket 在捕获时记录 `TLLM_PAGED_ATTENTION` 与 `TLLM_ATTN_SPLITKV` 的原始字符串。replay 前重新读取；不一致时销毁旧 graph，先按当前 env direct execute 本步，再按当前 env 重新 capture。非法 env 因此在 replay 前就会走普通 direct 路径并显式失败，不会被旧 graph 吞掉。

## Alternatives considered

- **禁用 scalar/batch decode graph。** 正确性最简单，但放弃已验证的 launch 开销收益，且 batch decode 的默认性能契约依赖 graph bucket，否决。
- **按解析后的有效 mode/split 建多图缓存。** 命中率更高，但要在 FFI 层重复 transformer 内部 env 解析或暴露新内部接口；多图资源管理也更复杂。原始字符串键保守、简单，成本只是等效写法不同也会重录。
- **只在文档禁止运行中改 env。** 现有代码注释与测试契约明确要求每次调用解析，且非法值必须干净失败；文档化限制会悄悄改变契约，否决。

## Consequences

收益是 graph replay 不再漏读增长后的块表，也不能绕过运行中的 dispatch env；真实模型 row-graph 与 eager 输出恢复一致。代价是运行中反复切换 env 会重复 direct execute + capture，慢但正确；语义等效但字符串不同的写法（如未设置与显式 `direct`）也会保守重录。`TLLM_FFI_CUDA_GRAPHS` 仍在 load 时确定，不承诺运行中切换 graph 总开关。

## Verification

RTX 4090 / CUDA 12.8：

- `FfiPagedDispatchTest.ScalarDecodeGraphMatchesEagerAcrossBlockGrowth`：prompt 48、block size 16、decode 20 步；graph 与 eager token 序列和完整概率分布逐位一致。修复前从第 17 步（首次进入第 5 块）分叉。
- `FfiPagedDispatchTest.InvalidSplitKvEnvFailsCleanly`：capture 后把 `TLLM_ATTN_SPLITKV` 改为 `garbage`，逐序列显式失败，不再被 replay 吞掉。
- `FfiPagedDispatchTest.BatchDecodeGraphDoesNotBypassInvalidSplitKvEnv`：batch bucket 同口径通过。
- `FfiPagedDispatchTest.*`：13/13 通过。
- 全量 `ctest`：282/282 通过。
- targeted compute-sanitizer：memcheck `ERROR SUMMARY: 0 errors`；racecheck `0 hazards displayed (0 errors, 0 warnings)`。原始日志在 `docs/performance/results/data/2026-11-29-ffi-graph-stale-dispatch/`。
- 真实 Qwen2.5-0.5B-Instruct Q4_K_M 门控测试：11/11 通过。
- 真实 Qwen FFI matrix：修复后 `row_graph` checksum `1551918391831971210`，与 `row_eager`、batch 默认路径一致；见 `docs/performance/results/2026-11-29-rtx4090-realmodel-ffi-batch.md`。
