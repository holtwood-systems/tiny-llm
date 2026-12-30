# tiny-llm

tiny-llm 是一个用 CUDA/C++17 编写的学习型 LLM 推理引擎。它从真实 GGUF 模型出发，完成权重解析、反量化、W8A16 推理、KV cache 管理和 token 生成，并通过 C ABI 供 [paged-serving](https://github.com/holtwood-systems/paged-serving) 调用。

项目状态：**active**。它不是一个生产推理框架，目标是把一条小规模但完整的运行时路径写清楚、测清楚。

## 目前实现了什么

- GGUF 解析与反量化：F16/F32/Q4_0/Q5_0/Q8_0/Q4_K/Q6_K
- W8A16 推理路径：INT8 权重、FP16 激活；生产权重使用转置/列内置换布局，小 M decode 投影使用 M∈{2,4,8} 的专用/融合 kernel，其他形状回退通用路径
- 手写 BPE tokenizer，已与 HuggingFace tokenizers 做逐 id 差分
- temperature / top-k / top-p 采样和端到端文本生成
- 显式 KV cache，以及 block table + scatter/gather 的分页 KV；paged decode 默认 direct + split-KV=8，显式 `legacy` 可单点回退
- decode 行批量前向：策略 1、`logprobs_k == 0` 且通过校验的 decode-only 行数
  B∈{2,4,8} 时，按 batch 执行 RMSNorm，以及 Q/K/V/O 与 FFN 投影；当前 FFI
  固定行 stride 视图下还合并 K/V scatter，默认 direct+split-KV attention
  也按行合并
- CUDA Graphs decode：scalar graph 与按 B 分桶的 batch graph；不满足批量条件的行集合回退逐序列路径
- 供 serving 控制面使用的 C ABI

Qwen2.5-0.5B-Instruct（Q4_K_M）和 SmolLM2-360M-Instruct（Q8_0）都做过真实权重端到端验证。kernel 级还覆盖过 GQA 32→8 和 MQA 16→1 形状。

当前批量路径不是完整 ragged batching：prefill、logprobs 与策略 2 调用保持逐序列；decode-only 行数 B∉{2,4,8} 时，这些 decode 行也回退逐序列。非默认 attention 模式只使 attention 逐行执行，不会自动取消批量投影。split-KV>1 会改变 fp32 归约顺序，因此只承诺容差内等价，不承诺与旧单遍路径逐位相同。

## 证据快照

这些数字都有硬件、模型、commit 和原始结果包；不要把它们外推到其他环境。

- RTX 4090、官方 Qwen2.5-0.5B-Instruct Q4_K_M 的固定 FFI decode matrix：B=8 默认 batch graph 为 3.459825 ms/step，row graph 为 13.110602 ms/step，batch/row 为 3.789×；这是固定 harness 证据，不是 serving 吞吐。见 [`docs/performance/results/2026-11-29-rtx4090-realmodel-ffi-batch.md`](docs/performance/results/2026-11-29-rtx4090-realmodel-ffi-batch.md)。
- RTX 4090 closed-loop serving 四臂对照：graph-batch 相对强基线 graph-scalar 吞吐 c2 +40.2%、c4 +63.5%、c8 +88.3%，c1 持平；该结果绑定单模型、单硬件、work 数据集和 2026-11-29 commit。见 [paged-serving 报告](https://github.com/holtwood-systems/paged-serving/blob/master/benchmarks/serving/results/2026-11-29-RTX4090-current-dev13/report.md)。
- RTX 4090 permuted vec4 W8A16 推广：FFI 交替 A/B 在增量口径下 B=1 −5.8%、B=4 −15.5%、B=8 −1.6% ms/step，checksum canary 逐位一致；同报告记录 ctest 285/285。见 [`docs/performance/results/2026-11-30-rtx4090-w8a16-permuted-rollup.md`](docs/performance/results/2026-11-30-rtx4090-w8a16-permuted-rollup.md)。
- RTX 4090 attention K-row vec8 的 serving 配对验证：decode TPOT p50 在 c1–c8 下降 1.7%–2.9%，c1–c4 吞吐约 +1.3%–1.4%；c8 吞吐受 TTFT/排队噪声支配，不作为负因果结论。见 [paged-serving 配对报告](https://github.com/holtwood-systems/paged-serving/blob/master/benchmarks/serving/results/2026-11-30-RTX4090-krow-vec8/report.md)。

更多性能、sanitizer 和 kernel 证据在 `docs/performance/results/`。

## 构建和测试

要求：compute capability 7.0+ 的 NVIDIA GPU、CUDA 11.0+、CMake 3.18+、GCC 9+ 或 Clang 10+。

```bash
git clone https://github.com/holtwood-systems/tiny-llm.git
cd tiny-llm

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure --timeout 300
```

普通 `ctest` 在缺少真实模型时会跳过部分 GGUF 门控用例。发布前使用完整 GPU 门禁：

```bash
TLLM_GGUF_TEST_MODEL=/path/to/qwen2.5-0.5b.gguf \
TLLM_GGUF_TEST_MODEL_2=/path/to/second-model.gguf \
  ./scripts/run-gpu-gate.sh
```

脚本会检查两个模型变量，拒绝空测试集、失败、跳过和禁用项。每次运行单独记录环境、commit、模型哈希和完整输出。可用 `GPU_GATE_LOG_DIR` 指定工作树外的日志目录。复测顺序见[路线图](ROADMAP.md)。

## 使用和集成

- `tiny_llm_demo --inspect model.gguf` 可以查看 GGUF 配置和 tensor 摘要。
- 公共 C++ API 在 `include/tiny_llm/`。
- C ABI 边界在 [`include/tiny_llm/ffi.h`](include/tiny_llm/ffi.h)，消费方是 `paged-serving`。
- 架构和 decode attention 设计见 `docs/architecture/`。

## 项目边界

本仓库负责模型权重到 token 生成的数据面，不负责：

- serving 调度、准入控制和 HTTP API：见 [paged-serving](https://github.com/holtwood-systems/paged-serving)
- FlashAttention 的独立深挖：见 [cuflash](https://github.com/holtwood-systems/cuflash)
- Triton 对照实现：见 [trifuse](https://github.com/holtwood-systems/trifuse)

## 仓库结构

```text
include/tiny_llm/   # 公共头文件和 C ABI
src/                # 主机端 C++ 实现
kernels/            # CUDA kernels
tests/              # 单元测试、差分测试和门控测试
docs/               # 架构、性能和验证文档
scripts/            # GPU gate 与辅助工具
```

## License

[MIT](LICENSE)
