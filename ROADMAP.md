# Tiny-LLM 路线图

> 目标：把 Tiny-LLM 做成**可在面试中完整讲述的端到端推理引擎作品**——
> 真实模型、真实硬件、可复现数字、有对比基线。
> 原则：每完成一项，更新 README「项目状态」表，把 ❌ 改成 ✅。

## 下一轮验证（2026-12-30）

已有 [DEV-14 批量 graph 分桶](.agents/notes/implemented/feature/2026-11-11-dev14-batch-decode-graph-buckets.md)。
本轮优先回答两个问题。混合批次里无效行会不会改变其他行的输出？真实请求里
有多少行使用了批量路径？下面的待办按执行顺序排列，历史 GPU 记录保留原日期。

### S0 和 S1　先核对测试是否真正执行

- [x] CPU 使用 `python3 -m unittest discover -s tests -p 'test_*.py'`。
  `tests/test_gpu_gate.py` 验证空集合、跳过、禁用和失败不会通过，同日重跑保留两份日志。
- [x] 主机输入切片已分离到 `tests/test_ffi_step_input.cpp`。有 GoogleTest
  头文件与库时可直接运行下面两项测试，无需 CUDA。完整 CMake 构建需重新
  configure 一次以收集新文件。

```bash
set -e
out="$(mktemp -d)"
c++ -std=c++17 -pthread tests/test_ffi_step_input.cpp -lgtest_main -lgtest -o "$out/ffi-step"
"$out/ffi-step"
```

- [x] `tests/test_ffi_paged_dispatch.cpp` 新增 `MixedBatchGrowthMatchesIndependentRows`。
  参照句柄关闭 graph 和批量，逐行执行。待测句柄先执行两条 decode，随后插入
  多 token prefill，两条 decode 同时跨块。再覆盖合法行数 1 至 8，首、中、末
  三种位置分别插入未登记行或块表过短的行。48 组混批后再回到两行，检查
  短表恢复后的后续 token。模拟重放能检出旧地址和故意交换行的两种错误。
- [x] CUDA 12.8.93、sm_86、GoogleTest 1.14 构建通过。无设备环境的 CTest
  收集 288 项，实际通过 127 项、跳过 161 项、失败 0 项。新混批用例被跳过。
  [输出地址失效](.agents/notes/implemented/bug-fix/2026-11-29-ffi-graph-stale-dispatch.md)与
  [分配失败恢复](.agents/notes/implemented/feature/2026-11-09-abi-v3-seq-status-graphs.md)
  另用临时主机模拟验证。临时模拟器没有进入正式测试集。
- [ ] 真实设备上按下方命令确认新用例完成、扩容后重新捕获并实际提交重放。
  再用 Compute Sanitizer 的 memcheck、initcheck 复跑该用例，要求零错误。
  另测整桶计算失败，核对该桶所有行的失败标记。记录已经发生的 KV 写入，
  不把输入预检失败后的成功重试当作设备写入回滚的证据。
- [ ] 在获准使用的 CUDA 设备上，使用 Qwen2.5-0.5B-Instruct 与不同 GQA
  几何的第二模型运行完整门禁。保存各自哈希和实际用例总数，检查新增测试有执行
  记录。任意失败、缺项或跳过均停在 S1。再用同一次构建的静态库运行相邻仓
  `paged-serving/ROADMAP.md` 中的策略 1/2 集成回归。

```bash
set -e
: "${TLLM_GGUF_TEST_MODEL:?}" "${TLLM_GGUF_TEST_MODEL_2:?}"
export TLLM_GGUF_TEST_MODEL TLLM_GGUF_TEST_MODEL_2
unset TLLM_FFI_DEBUG TLLM_BATCH_DECODE TLLM_FFI_CUDA_GRAPHS
GPU_GATE_LOG_DIR="$(mktemp -d)"
export GPU_GATE_LOG_DIR
printf 'GPU gate logs %s\n' "$GPU_GATE_LOG_DIR"
bash scripts/run-gpu-gate.sh
```

单独运行下列诊断。正常回退到 eager 也能通过 token 对照，所以必须从日志中
确认三个桶都出现捕获和重放。B=2 在扩容后至少还要捕获一次。提交重放后
仍需步末同步和输出校验成功。记录独立于性能数据，禁用或跳过均不通过。

```bash
set -e
test_bin="${BUILD_DIR:-$PWD/build}/tiny_llm_tests"
filter=FfiPagedDispatchTest.MixedBatchGrowthMatchesIndependentRows
trace="$(mktemp)"
printf 'S1 trace %s\n' "$trace"
TLLM_FFI_DEBUG=1 "$test_bin" --gtest_color=no --gtest_filter="$filter" > "$trace" 2>&1
grep -Fq "[       OK ] $filter " "$trace"
for b in 2 4 8; do
  grep -Fq "batch decode graph B=$b captured" "$trace"
  grep -Fq "batch decode graph B=$b replay submitted" "$trace"
done
test "$(grep -Fc 'batch decode graph B=2 captured' "$trace")" -ge 2
for n in 1 3 5 6 7; do
  grep -Fq "TLLM_BATCH_DECODE: $n rows -> fallback" "$trace"
done
```

### S2 和 S3　测清路径再决定是否扩桶

1. 在 `src/ffi.cpp` 的 `tinyllm_step` 先用 `TLLM_FFI_DEBUG=1` 观察分派。
   校验依据为预扫描后的合格行数。分页 KV、`logprobs_k == 0`、批量开启时，
   2、4、8 行尝试批量，其他数量逐行执行。prefill、无效行、连续 KV 和
   logprobs 请求分开统计。用 `TLLM_BATCH_DECODE=0` 做无批量尝试的对照。
2. 若现有日志不足以对账，在 handle 内补默认关闭的计数器。每桶记录尝试、
   成功、失败行数，区分首次直接运行、实际 graph 重放和捕获失败回退。
   合格行数应等于批量尝试行加逐行处理的合格行。关闭诊断时无新增同步，
   不改 C ABI。缺少分母时不估计命中率。
3. 正式对照前取消设置 `TLLM_FFI_DEBUG`。两臂都设 `TLLM_FFI_CUDA_GRAPHS=1`，
   只切换批量开关。`TLLM_CUDA_GRAPHS` 属于独立引擎。用同一个 Rust 二进制在
   c1/2/4/8 各重复三次，交换顺序再跑一轮。回归定位时依次关闭批量和 FFI graph，
   单独保留诊断记录。
4. 若回退行数多，仍需用同窗口、去重后的关键路径时间估算可省比例。若该比例
   小于同配置重复波动，保留现有桶。只有占比足够且重复结果稳定，再提分组试验，
   验收时覆盖乱序、尾行和块表隔离。任何 token 差异都先回到原路径。

## 阶段 0：诚实基线（已完成）

- [x] 清理文档中无法复现的性能数字与不存在的配置项
- [x] README 明确标注已实现/未实现边界

## 阶段 1：端到端跑通真实模型（最高优先级）

- [x] 本机 CUDA 构建环境（CUDA 12.9 toolkit + gcc 13，`cmake --build` 全绿）
- [x] 用真实 GGUF 模型验证加载路径（Qwen2.5-0.5B-Instruct Q4_K_M，469MB，291 tensors）：
      架构感知配置提取、vocab 派生、Q5_0/Q4_K/Q6_K 反量化，与 Python gguf 参考实现一致
- [x] `--inspect` CPU-only 检查模式（无需 GPU 即可验证任意 GGUF 文件）
- [x] 修复加载路径暴露的真实 bug（架构前缀硬编码、vocab_size 来源错误、
      未知量化类型静默假设 FP16），均有回归测试
- [x] 实现 tokenizer（Qwen2.5 为 gpt2 风格 BPE，GGUF 内嵌 tokens+merges，从 GGUF 读取）
      ——手写 Qwen2 预分词正则 + GPT-2 字节编码 + BPE，与 HuggingFace tokenizers
      库 30 例 417 token 逐 id 差分对齐，decode 无损往返
- [x] GPU 环境验证权重上传与端到端生成（RTX 3060 实测：
      `tiny_llm_demo model.gguf --prompt "..."`，prefill ~170ms、decode ~10 tok/s，输出合理文本）
- [x] 与 llama.cpp 同模型同输入对比输出一致性（token 级 diff）：
      前 14 个 token 与 llama-server（同 prompt、greedy）完全一致；后续分歧源于
      W8A16 与 Q4_K_M 量化方案的精度差异（argmax 边界翻转），非架构错误

**完成证据**：一条命令从 GGUF 到文本输出，且与 llama.cpp 输出对齐。

## 阶段 2：可复现的性能基准

- [x] 编写 benchmark 驱动（固定预热/迭代/统计口径，CUDA Event + 宿主计时）
      —— `tiny_llm_bench` schema v2（同请求 TTFT / TPOT / tok/s / 常驻显存差值，
      warmup/iters/统计口径固定；峰值显存须由外部采样器或 profiler 另测）
- [x] 指标：TTFT、TPOT、decode 吞吐（tok/s）、常驻显存差值
- [ ] 对比基线：llama.cpp（同硬件、同模型、可解释的量化差异）
      —— `docs/performance/results/2026-08-18-rtx3060.md` 是已审计的 schema v1
      历史快照；tiny-llm 自身 schema v2 clean A/B 已完成，llama.cpp 同口径正式复测仍待完成
- [x] kernel 级瓶颈分析 —— ncu/nsys 本机不可用（`ERR_NVGPUCTRPERM` / importer
      缺失），改用仓库内微基准 `tiny_llm_kernel_bench`（C0）作为替代证据
- [x] 将实测数字回填 docs/performance/（附硬件/软件版本/复现命令）
      —— 见 `docs/performance/results/2026-08-18-decode-optimization.md`
- [x] ncu 逐 kernel 剖析（2026-10-26）—— ncu 恢复可用，产出 decode kernel
      占比与利用率；nsys importer 仍缺失。见
      `docs/performance/results/2026-10-26-ncu-decode-profile.md`

**当前证据**：clean commit `565da79` 的 schema v2 五组配对 A/B 中，CUDA Graph
使 TPOT 跨进程中位数 8.322 → **5.225 ms/token**（-37.2%），decode 吞吐
120.168 → **191.384 tok/s**（+59.3%）；10 个进程的原始 JSONL 与限制已归档。
历史 schema v1 仅用于说明优化沿革，不与正式数字混算。

## 阶段 3：选一个推理加速主题做深（二选一）

**选项 A：CUDA Graphs（已选，已完成）**
- [x] decode 阶段 graph capture/replay，配置开关
      —— 默认开启，`TLLM_CUDA_GRAPHS=0` opt-out（见 `cuda-graphs.md`）
- [x] before/after 的 launch 开销与 TPOT 对比数字
      —— schema v2 在 clean commit 上完成五组交错配对 A/B；TPOT 5/5 组下降，
      原始 JSONL、聚合、复现命令与限制见
      `docs/performance/results/2026-08-23-cuda-graphs-ab.md`

**完成证据**：一个有数字、有 profiling 证据、能讲清取舍的优化故事。
（C1 转置权重 M==1 快路径是本批另一个核心加速点，与 CUDA Graphs 叠加。）

**选项 B：Speculative Decoding（草稿模型 n-gram 或小型同构模型）**
- [ ] 接受率统计与端到端加速比
- [ ] 与标准 decode 的正确性差分测试

**完成证据**：一个有数字、有 profiling 证据、能讲清取舍的优化故事。

## 阶段 4：工程完整度（面试加分项）

- [x] GQA 真实模型验证：Qwen2.5-0.5B **14→2** 端到端；kernel 级另验 Llama-3.2 风格
      **32→8** 与 **MQA 16→1**（`tests/test_kernels.cu`）
- [x] 第二个真实 GGUF 端到端门控（`TLLM_GGUF_TEST_MODEL_2`，SmolLM2-360M-Instruct
      Q8_0，GQA 15→5，2026-10-26；见 `docs/performance/results/2026-10-26-gpu-gate.md`）
- [ ] 长上下文 KV Cache 显存实测曲线
- [ ] 失败路径审计：加载损坏文件、显存不足、超长输入的行为与测试
- [x] 导出 C ABI（`ffi.h`/`ffi.cpp`：`tinyllm_load` / `tinyllm_step` / `tinyllm_allocate_sequence`
      / `tinyllm_free_sequence` / `tinyllm_free`），供 paged-serving 调度层接入
- [x] 与 [paged-serving](https://github.com/holtwood-systems/paged-serving) 的调度层对接：Rust `tiny-llm`
      feature + build.rs 链接 + `TinyLlmExecutor`；分页 KV 策略 1 默认启用，3 并发 e2e
      与 llama.cpp greedy 对齐（2026-08-18，`phase-2-e`）
- [x] C ABI 正常 greedy 的批量末端后处理：`logprobs_k == 0` 时每序列完成 layer forward
      后立即把末层 hidden 写入 GPU batch buffer；循环结束后批量执行 final RMSNorm、LM head
      与 argmax，并在 `tinyllm_step` 末尾一次回传整批 token。真实模型与 host/logprobs
      路径对照、分页/连续 KV 差分与 paged-serving 三并发 e2e 均已复验。
- [x] Ragged RoPE 位置前置原语：内部 CUDA API 可接收 `[num_tokens]` device 绝对位置数组，
      非连续、非单调位置与 CPU half-split RoPE 参考逐元素对照通过；它没有改变 C ABI，也尚未
      接入 FFI 的 Transformer layer forward。
- [x] 分页 KV 的合格 decode 行已有 2、4、8 行批量 Transformer 前向与 graph 分桶。
- [ ] 其他行数和 ragged prefill 的进一步批量化按 S2、S3 的数据决定。

> **状态**：**active**。`phase-2-e` tag 记录 2026-08 面试就绪快照；其后的开发（正确性修复与功能打磨）在 CHANGELOG 中延续记录，未勾选项保留在「不做什么」清单供恢复开发时逐项评估。

## 面试讲述要点（完成后自查）

1. 能在 10 分钟内讲清：架构、量化方案、KV Cache 设计、瓶颈与优化过程
2. 每个性能数字都能回答：基线是什么、硬件是什么、怎么复现
3. 能回答"为什么不用 llama.cpp/vLLM"：学习目的、可控性、以及从它们学到的设计
