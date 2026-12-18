# tiny-llm

tiny-llm 是一个用 CUDA/C++17 编写的学习型 LLM 推理引擎。它从真实 GGUF 模型出发，完成权重解析、反量化、W8A16 推理、KV cache 管理和 token 生成，并通过 C ABI 供 [paged-serving](https://github.com/holtwood-systems/paged-serving) 调用。

项目状态：**active**。它不是一个生产推理框架，目标是把一条小规模但完整的运行时路径写清楚、测清楚。

## 目前实现了什么

- GGUF 解析与反量化：F16/F32/Q4_0/Q5_0/Q8_0/Q4_K/Q6_K
- W8A16 推理路径：INT8 权重、FP16 激活
- 手写 BPE tokenizer，已与 HuggingFace tokenizers 做逐 id 差分
- temperature / top-k / top-p 采样和端到端文本生成
- 显式 KV cache，以及 block table + scatter/gather 的分页 KV
- decode attention 多路径实现，包括 direct paged decode 和 split-KV
- CUDA Graphs decode
- 供 serving 控制面使用的 C ABI

Qwen2.5-0.5B-Instruct（Q4_K_M）和 SmolLM2-360M-Instruct（Q8_0）都做过真实权重端到端验证。kernel 级还覆盖过 GQA 32→8 和 MQA 16→1 形状。

## 证据快照

这些数字都有硬件、模型、commit 和原始结果包；不要把它们外推到其他环境。

- RTX 3060 Laptop，schema v2 配对 A/B：CUDA Graphs 使 TPOT 从 8.322 ms 降到 5.225 ms（-37.2%），decode 吞吐从 120.168 tok/s 提升到 191.384 tok/s。TTFT 不声明改善。见 [`docs/performance/results/2026-08-23-cuda-graphs-ab.md`](docs/performance/results/2026-08-23-cuda-graphs-ab.md)。
- RTX 4090，batch=1 decode 64 token：graphs on 为 2.267 ms/token、441.1 tok/s。见 [`docs/performance/results/2026-11-05-rtx4090.md`](docs/performance/results/2026-11-05-rtx4090.md)。
- 2026-11-29 的 RTX 4090 归档结果报告全量 ctest 280/280 通过，见 [`docs/performance/results/2026-11-29-rtx4090-fp16-smallm-lmhead.md`](docs/performance/results/2026-11-29-rtx4090-fp16-smallm-lmhead.md)。更早的 252/252 记录对应当时较小的测试套件，两者不能直接混算。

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

脚本会检查两个模型变量，任一测试失败或被跳过都会返回非零状态，并记录环境、commit、模型哈希和完整输出。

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
