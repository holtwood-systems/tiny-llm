# RTX 4090 真实 Qwen GGUF FFI batch decode matrix（2026-11-29）

## 结论

在真实 Qwen2.5-0.5B-Instruct Q4_K_M GGUF、B=8、prompt=448、每次测量 100 个 decode step 的 FFI 口径下：

- 默认 batch decode + CUDA Graph：**3.459825 ms/step**
- 默认 row-wise decode + CUDA Graph：**13.110602 ms/step**
- batch/row step 时间比：**3.789×**
- batch eager / batch graph：**1.055×**
- row eager / row graph：**1.140×**
- 默认 `direct/auto + split-KV=8` 相对 batch legacy graph：**2.875×**
- 默认 `direct/auto + split-KV=8` 相对 batch direct single-pass graph：**3.815×**

这里的 “step” 是一次 `tinyllm_step` 处理 8 行 decode 的墙钟；batch/row 都处理同样 8 行。折合约 **2312 decode token/s**（8 / 3.459825 ms）只是固定满 batch、无调度、无采样 logprobs 的 FFI harness 上界，不是 serving 吞吐承诺。

本次测量还捕获并验证了一个真实正确性 bug：修复前 `row_graph` checksum 与 `row_eager` 不一致；修复后二者一致。该 bug 是 scalar FFI decode graph 把首个 decode 的 host 块数固化进 attention 的 `table_len`，块表增长后 replay 漏读后续 KV block。

## 环境与模型

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，24 GB |
| CUDA | runtime/driver 12.8 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf` |
| 模型来源 | ModelScope `Qwen/Qwen2.5-0.5B-Instruct-GGUF`；与 Hugging Face `9217f5d` 文件哈希一致 |
| 文件大小 | 491,400,032 bytes |
| SHA256 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| 模型几何 | hidden=896，24 层，14 Q heads，2 KV heads，vocab=151936 |
| 基线源码 | `6f21e82` 之后的工作区，含本报告同批 graph bugfix |

## 测量方法

使用 `bench_ffi_real_batch.cu`：

- B=8，block size=16，每序列 35 个物理块；
- 每轮先逐序列 prefill 448 token；
- 4 个 warmup decode step 后测量 100 个 decode step；
- 只测 decode 段 `tinyllm_step` 墙钟；模型加载、prefill、序列释放不计入；
- 每个配置独立进程，进程内 3 轮；
- token checksum 只是把每步 8 个 greedy token 混合成的 canary，用于发现路径分叉，不是完整概率分布证明。

配置语义：

- `batch_*`：`TLLM_BATCH_DECODE=1`
- `row_*`：`TLLM_BATCH_DECODE=0`
- `*_graph`：`TLLM_FFI_CUDA_GRAPHS=1`
- `*_eager`：`TLLM_FFI_CUDA_GRAPHS=0`
- 默认组不显式设置 `TLLM_PAGED_ATTENTION` / `TLLM_ATTN_SPLITKV`
- `batch_legacy`：`TLLM_PAGED_ATTENTION=legacy`
- `batch_direct1`：`TLLM_PAGED_ATTENTION=direct`、`TLLM_ATTN_SPLITKV=1`

原始数据：

- [清理后的 CSV](data/2026-11-29-realmodel-ffi-batch/realffi-matrix-final.csv)
- [含日志的原始 stdout](data/2026-11-29-realmodel-ffi-batch/realffi-matrix-final.raw.txt)
- [benchmark 源码](https://github.com/holtwood-systems/tiny-llm/blob/master/docs/performance/results/data/2026-11-29-realmodel-ffi-batch/bench_ffi_real_batch.cu)

## 结果

| mode | 3 轮 ms/step | median ms/step | checksum |
|---|---:|---:|---|
| `batch_graph` | 3.459620 / 3.459825 / 3.464580 | **3.459825** | `1551918391831971210` |
| `row_graph` | 13.110456 / 13.110602 / 13.113396 | **13.110602** | `1551918391831971210` |
| `batch_eager` | 3.651283 / 3.651043 / 3.656913 | **3.651283** | `1551918391831971210` |
| `row_eager` | 14.942127 / 14.944202 / 14.944968 | **14.944202** | `1551918391831971210` |
| `batch_legacy` | 9.944440 / 9.948060 / 9.946115 | **9.946115** | `13385839513294069370` |
| `batch_direct1` | 13.196046 / 13.197688 / 13.228076 | **13.197688** | `13385839513294069370` |

派生比值（median）：

| 对比 | 比值 |
|---|---:|
| `row_graph / batch_graph` | **3.789×** |
| `batch_eager / batch_graph` | **1.055×** |
| `row_eager / row_graph` | **1.140×** |
| `batch_legacy / batch_graph` | **2.875×** |
| `batch_direct1 / batch_graph` | **3.815×** |
| `batch_direct1 / batch_legacy` | **1.327×** |

## 解释与边界

1. 这是真实 GGUF 的 FFI decode 口径，比合成 GGUF 更接近生产，但仍不是 serving 端到端：固定 B=8、固定长度、无调度器、无请求到达分布、无 logprobs 输出。**serving 闭环对照证据已存在**：paged-serving 在同机型、同模型、当前 HEAD 的四臂 closed-loop 矩阵（`benchmarks/serving/results/2026-11-29-RTX4090-current-dev13/report.md`）显示 graph-batch/graph-scalar 吞吐 c8 +88.3%——方向与 FFI 一致、幅度收窄，符合"serving 含 prefill/调度/采样/HTTP 等批量路径外开销"的预期；两者口径不同，不能互相换算。
2. `batch_graph` 相对 `batch_eager` 只有约 1.055×，因为 batch 路径已经把大量逐行 GEMM/attention 合并，剩余 launch 开销小于 row-wise 路径；row-wise graph 的 1.140×不代表 batch graph 的收益上限。
3. `legacy` 与 `direct1` 的 checksum 相同但不同于默认 split=8，是不同 attention 数值路径的 canary；不能据此断定哪条路径错误。默认 split=8 的正确性依据是 split-KV oracle 容差、同 split 下 direct/legacy bitwise 门禁和 eager/graph 一致性。
4. token checksum 只覆盖 greedy token，不覆盖完整 logits/probability distribution。本次 bug 另有合成模型测试比较完整概率分布，容差为 0。
5. 初次重跑 final matrix 时曾漏设 `TLLM_BATCH_DECODE`，导致名义 row 组实际仍走默认 batch decode；该轮数据已丢弃。最终 CSV 的 `batch_decode` 列逐行确认配置生效。这也说明性能 matrix 必须把关键 env 回写进原始数据，不能只靠命令行注释。
6. 远程机器没有 `nsys`；`ncu` 虽存在，但以 root 运行仍因 `ERR_NVGPUCTRPERM` 无法访问 GPU performance counters。已归档 `cudaProfilerStart/Stop` probe harness 与错误输出（`bench_ffi_real_profile.cu`、`ncu-probe.csv`）。因此本报告不做 kernel 级时间归因；后续若要分解 GEMM/attention/LM head，需要改用 CUDA events、CUPTI activity 或另一台允许 performance counters 的机器。

## 与同批正确性修复的关系

修复前首轮 matrix 中 `row_graph` checksum 为 `3575666409744974940`，而 `row_eager` 为 `1551918391831971210`。根因是 scalar FFI decode 构造 `PagedKVCacheView` 时把当步 host 块数写入 `visible_blocks`；CUDA Graph capture 将其固化为 attention kernel 的 `table_len`。块表增长后 replay 仍按首个块数截断。

修复后 decode 使用固定 pool 上界 `max_num_blocks`，实际可见长度由 device `decode_len` 界定；最终 matrix 中 `row_graph` 与 `row_eager` checksum 恢复一致。另一个同批修复是 graph capture 记录 attention dispatch env 原始字符串，env 改变时销毁重录，避免 replay 绕过每次调用解析契约。
