# Agent Note: tinyllm_step ABI v3——逐序列 seq_status、惰性 positions 与分页 decode CUDA Graph

Status: implemented

## Problem

ABI v2 下 `tinyllm_step` 的失败语义是调用级的：任何序列出错（分配失败、
decode `seq_len != 1`、kernel 异常）都让整个调用返回 `TLLM_ERR`，调用方
无法区分"整批没跑"和"某一条序列挂了"，更无法让健康序列继续推进。上层
（paged-serving）不得不把单序列故障放大为整批 `BackendError`。

同时存在两个耦合问题：

- `positions` 在 v2 末期被收紧为严格校验（见
  [2026-11-08-ffi-ignored-inputs](../bug-fix/2026-11-08-ffi-ignored-inputs.md)），
  失败即 `TLLM_ERR`——这与"逐序列归因、不株连 batch"的新失败模型直接冲突；
- 分页 decode 每步要为一组 kernel 付 launch 开销，batch=1~4 的服务场景
  launch overhead 占比可观，但 kernel 地址与参数结构每步都重建。

## Decision

`tinyllm_step` 的 ABI v3 参数、切片布局及返回码见
[公共 C 头文件](../../../../include/tiny_llm/ffi.h)。

- 新增必填出参 `seq_status[num_sequences]`：每序列写 `TLLM_SEQ_OK`（0）
  或 `TLLM_SEQ_ERR`（负）。`TLLM_OK` 只表示"调用本身执行完"，逐序列
  失败不再株连 batch；非法调用级参数（nullptr、`num_sequences <= 0`）
  仍返回 `TLLM_ERR`。
- `positions` 恢复为**惰性参数**：后端 `SeqState` 内部跟踪位置，参数
  不参与校验也不参与计算。这一条取代
  [2026-11-08-ffi-ignored-inputs](../bug-fix/2026-11-08-ffi-ignored-inputs.md)
  中的 positions 严格校验决定；该笔记的几何字段校验决定不受影响。
- decode `seq_len != 1` 不再是调用级拒绝：该序列记 `TLLM_SEQ_ERR`、
  不消耗 token 切片、不推进 KV/position，其余序列正常执行（原校验的
  "防 `toks[0]` 误用"意图由跳过切片实现）。
- 输入预校验拒绝的行不推进 `SeqState`。层内失败时可能已经写入部分 KV，
  不能据此推断已回滚所有写入。
- 批量工作区按需整体构造。第一次分配的六个缓冲区必须全部就绪才允许使用，
  中途失败由成员析构释放，后续调用可以重新分配。过去仅检查首个缓冲区，
  使后五处分配失败后再次调用会使用未初始化的成员。
- `tinyllm_step` 在 C 接口内把未归属到单行的异常转换为 `TLLM_ERR`。
  调用级失败时所有输出均不可用。只针对首次分配失败验证了重试，不能假定
  异步设备错误或后处理失败后也能安全重放整步。
- 同一批次既有成功行又有失败行时，公共后处理仍会读全部行。先在同一条流上
  清零失败行的 hidden，避免读取未初始化的数据或上一步结果。失败行的
  `next_tokens` 仍不可用。全成功时没有额外设备操作，全部失败时跳过后处理。

序列失败与输入布局分开处理。长度合法但未分配的行仍占据输入切片，
见[混批输入分片](../bug-fix/2026-12-29-ffi-row-slices.md)。

策略 1（分页）decode 路径接入 CUDA Graph 重放：

- kernel 地址固化进 graph，token/位置/可见长度经固定 device buffer
  每步 H2D 后 `cudaGraphLaunch`；`TLLM_FFI_CUDA_GRAPHS=0` 可整体关闭
  回退逐 kernel launch。
- graph 资源（exec/graph/g_hidden_row）挂进 `TinyLlmHandleImpl`，由
  `~TinyLlmHandleImpl()` 统一回收——与
  [2026-11-08-ffi-load-failure-leak](../bug-fix/2026-11-08-ffi-load-failure-leak.md)
  的析构清理路径共用，load 失败中途路径同样覆盖。

配套：paged-serving `src/tiny_llm_ffi.rs` extern 声明与同批 PR 同步
v3 签名；`cross-repo-contracts.md` §10.1 记录双仓契约。

## Alternatives considered

- 以最后一次分配成功作为就绪信号可以防止使用半成品，但保留了之前已分配的
  显存，重试时可能再次占用同等空间。整体构造使失败当场释放已有成员。
- **保留 v2 严格 positions 校验，只加 seq_status。** 校验失败仍要
  `TLLM_ERR` 整批拒绝，与逐序列归因模型冲突；要么把校验降级为逐序列
  失败——但后端根本不读 positions，为不消费的参数维持一套校验只会
  制造误报面，惰性化更诚实。
- **positions 惰性 + decode `len != 1` 仍整批 `TLLM_ERR`。** 混合模型：
  调用方必须预判哪些错误是调用级哪些是序列级，语义不一致。统一到
  逐序列后，`len != 1` 的防护意图（防误读 `toks[0]`）由"不消耗切片"
  完整保留。
- **per-seq CUDA Graph（每序列一张图）。** 图按 batch 形状固化，序列数
  变化就要重录；整批一张图 + 固定 device buffer 覆盖变长参数更省。
- **graph 资源在 `tinyllm_free` 单独释放。** master 析构统一回收刚落地
  （[ffi-load-failure-leak](../bug-fix/2026-11-08-ffi-load-failure-leak.md)），
  另开释放路径会让 load 中途失败路径重新漏掉 graph 资源。

## Consequences

Benefits:

- 单序列故障可隔离：健康序列继续推进，上层能把缺失输出归因到具体
  `seq_id`。
- 分页 decode 每步省一组 kernel launch 开销；batch 形状不变时零重建成本。
- 调用级错误包括参数违约、共享缓冲区分配失败与公共后处理失败。
  可归属到具体序列的错误使用逐行状态。

Costs and limits:

- `seq_status` 成为必填出参——所有调用方（含 paged-serving extern）必须
  同步升级，v2/v3 混用会在 ABI 边界直接崩溃，双仓 PR 必须同批评审。
- `positions` 惰性意味着调用方位置记账错误不会再被后端发现；防线从
  "后端校验"移回"调用方与 `SeqState` 天然一致"——这是契约文档承诺的
  设计，不是校验保证。
- CUDA Graph 依赖 kernel 参数可固化：后续若引入每步变化的 kernel 形状
  （如变长 split-KV），该路径需重录或回退。

## Verification

2026-12-30 在主机模拟分配器上，先 prefill 两行，再分别令首次批量 decode
的第 1 至 6 次 `cudaMalloc` 返回分配失败。修复前六处均有 C++ 异常越过
接口，五处无法正常重试。修复后六处均返回 -1，两行位置不变，移除故障后
在原句柄上各成功推进一步，句柄释放后模拟分配数归零。对新分配行填入
非有限标记，检查 48 组混批的末端投影输入，读取未写入行从 7 次降到 0。
模拟保留了实际 FFI 主机代码，未运行 GPU kernel。设备验证沿用
[混批扩容测试](../bug-fix/2026-11-29-ffi-graph-stale-dispatch.md)。

- `FfiPagedDispatchTest` 8/8：`PartialBatchFailureDoesNotCascade` 验证
  逐序列隔离；env 注入失败验证 `seq_status` 归因；
  `TinyLlmStepInertPositionsAndPerSeqLenCheck` 验证惰性 positions +
  `len != 1` 逐序列失败。
- `FFITest` 5/5 真实模型（Qwen2.5-0.5B GGUF，RTX 5070 Ti / sm_120）：
  含 `PagedKVStrategyMatchesContiguous` 策略 1/2 C ABI 差分。
- lib + tests + bench 全量 nvcc 编译通过。
