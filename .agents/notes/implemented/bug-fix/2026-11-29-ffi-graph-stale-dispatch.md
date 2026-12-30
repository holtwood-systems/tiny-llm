# Agent Note: FFI decode graph 的固化参数与 dispatch key

Status: implemented

## Problem

scalar FFI decode CUDA Graph 有两个相互独立但同源的固化问题。第一，`visible_blocks` 来自首个 decode 的 host 块数，却会作为 `table_len` 固化进 attention kernel；块表随后增长时，graph replay 仍按首个块数截断，真实 Qwen2.5-0.5B FFI row-graph checksum 与 eager 不一致。第二，graph replay 绕过 `TLLM_PAGED_ATTENTION` / `TLLM_ATTN_SPLITKV` 的每次调用解析，运行中修改或注入非法值后仍重放旧 kernel 配置。

还有一种失效与行数有关。[批量图](../feature/2026-11-11-dev14-batch-decode-graph-buckets.md)
末尾的 `copy_rows_indexed` 记录了目标缓冲区 `d_batch_hidden` 的地址。它按
ABI 总行数扩容，而图按合法 decode 行数分桶。先捕获两行的图，再加入一条
prefill，旧图仍可能命中。扩容释放旧地址，图可能写入旧存储，后处理却从
新地址读取。即使扩容当步走逐行路径，后续重用旧桶时仍然有风险。

## Decision

scalar decode 视图的 `visible_blocks` 在 decode 路径固定为 `max_num_blocks`；该值只是块表越界保护，实际遍历仍由 device `decode_len` 界定。prefill 不进 graph，仍使用本次块表长度。

scalar graph 与 batch graph bucket 在捕获时记录 `TLLM_PAGED_ATTENTION` 与 `TLLM_ATTN_SPLITKV` 的原始字符串。replay 前重新读取；不一致时销毁旧 graph，先按当前 env direct execute 本步，再按当前 env 重新 capture。非法 env 因此在 replay 前就会走普通 direct 路径并显式失败，不会被旧 graph 吞掉。

在 `tinyllm_step` 替换 `d_batch_hidden` 前释放所有已捕获的批量图，先销毁
可执行实例再销毁图。下一次使用各桶时直接执行并按需重新捕获。保留标量图、
此前捕获失败的回退状态，以及容量足够时的重放路径。`d_batch_logits` 与
`d_next_tokens` 用于图外的后处理。参见
[CUDA Graphs 中的图更新](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)。

设置 `TLLM_FFI_DEBUG=1` 时，在批量图启动调用成功后输出桶大小和
`replay submitted`。该记录只证明已提交重放，需要结合步末同步、逐行结果
和测试退出码判断是否完成。捕获记录本身不能证明曾重放过。

## Alternatives considered

- 将输出拷贝移出捕获可以每次直接传入当前地址，也会给每个重放步增加一次
  kernel 启动。按扩容失效只在容量增长后重新捕获。
- 一次分配八行可以覆盖纯 decode 桶。混批还包括 prefill 和无效行，原始
  槽位可以大于 7，八行不能覆盖所有调用。

- **禁用 scalar/batch decode graph。** 正确性最简单，但放弃已验证的 launch 开销收益，且 batch decode 的默认性能契约依赖 graph bucket，否决。
- **按解析后的有效 mode/split 建多图缓存。** 命中率更高，但要在 FFI 层重复 transformer 内部 env 解析或暴露新内部接口；多图资源管理也更复杂。原始字符串键保守、简单，成本只是等效写法不同也会重录。
- **只在文档禁止运行中改 env。** 现有代码注释与测试契约明确要求每次调用解析，且非法值必须干净失败；文档化限制会悄悄改变契约，否决。

## Consequences

收益是 graph replay 不再漏读增长后的块表，也不能绕过运行中的 dispatch env；真实模型 row-graph 与 eager 输出恢复一致。代价是运行中反复切换 env 会重复 direct execute + capture，慢但正确；语义等效但字符串不同的写法（如未设置与显式 `direct`）也会保守重录。`TLLM_FFI_CUDA_GRAPHS` 仍在 load 时确定，不承诺运行中切换 graph 总开关。

## Verification

2026-12-30，`FfiPagedDispatchTest.MixedBatchGrowthMatchesIndependentRows`
使用两个独立句柄。参照句柄关闭 graph，一次输入一行。待测句柄先用两行
decode，再插入三 token prefill。合格行数仍为 2，总行数从 2 增长到 3，
两条序列也都要写入第二个 KV 块。随后按合格行数 1 到 8、两种错误行、
首中末三种位置组合成 48 批，扩容到十行后再回到两行。短块表恢复后继续
到下一块边界。所有输入均在合成模型的 64 项词表内。

本轮 CUDA 12.8、sm_86 编译和链接通过。无设备的 CTest 收集 288 项，
127 项通过，161 项跳过，包括本用例。另用临时主机模拟替换设备调用与模型
计算，保留实际的 `tinyllm_step`、缓冲区与图管理路径，Clang 18 下开启
ASan、UBSan。旧版扩容后仍保留三张旧图，回放时两行桶命中过期地址。
修复后先释放三个桶的执行实例与图，再释放旧缓冲区，标量图仍有效。
混批模拟通过，交换四行桶的输出会触发逐行断言。此结果不验证 CUDA kernel
数值、真实 stream 时序或 GPU 性能，设备复测入口见 [S1](../../../../ROADMAP.md)。

2026-11-29 的 RTX 4090 / CUDA 12.8 记录只覆盖当时的块表与环境变化。
缓冲区扩容后的图重放仍须使用新版本独立复测。

- `FfiPagedDispatchTest.ScalarDecodeGraphMatchesEagerAcrossBlockGrowth`：prompt 48、block size 16、decode 20 步；graph 与 eager token 序列和完整概率分布逐位一致。修复前从第 17 步（首次进入第 5 块）分叉。
- `FfiPagedDispatchTest.InvalidSplitKvEnvFailsCleanly`：capture 后把 `TLLM_ATTN_SPLITKV` 改为 `garbage`，逐序列显式失败，不再被 replay 吞掉。
- `FfiPagedDispatchTest.BatchDecodeGraphDoesNotBypassInvalidSplitKvEnv`：batch bucket 同口径通过。
- `FfiPagedDispatchTest.*`：13/13 通过。
- 全量 `ctest`：282/282 通过。
- targeted compute-sanitizer：memcheck `ERROR SUMMARY: 0 errors`；racecheck `0 hazards displayed (0 errors, 0 warnings)`。原始日志在 `docs/performance/results/data/2026-11-29-ffi-graph-stale-dispatch/`。
- 真实 Qwen2.5-0.5B-Instruct Q4_K_M 门控测试：11/11 通过。
- 真实 Qwen FFI matrix：修复后 `row_graph` checksum `1551918391831971210`，与 `row_eager`、batch 默认路径一致；见 `docs/performance/results/2026-11-29-rtx4090-realmodel-ffi-batch.md`。
