# 2026-11-29 RTX 4090 paged KV gather 融合验证

## Provenance

RTX 4090 sm_89，CUDA 12.8，CMake Release；远程干净源码目录覆盖被测补丁。patch 后 `ctest` 274/274 passed（含 fused/separate 等价性测试）。

## 优化内容

新增 `paged_gather_blocks_kv` host/device 变体：一次块表解析同时读 K/V pool 到 scratch。非法块 id 时 K/V 写 0，语义与分开 gather 相同。只影响 legacy gather 路径；direct attention 不做 gather。

## 结果

decode 形状 `visible≤128, chunk_dim=128`：separate 0.00566 ms，fused 0.00288 ms（kernel pair 1.968×）。24 层 CUDA Graph replay 孤立链 0.04324→0.02116 ms（2.044×，约 0.920 µs/layer）。这不是端到端 TPOT；远程无 GGUF，未测 TPOT。

原始文件见 `data/2026-11-29-paged-gather-kv/`。
