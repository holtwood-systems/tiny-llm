# 2026-11-29 RTX 4090 FP16 small-M LM head

## Provenance

RTX 4090 sm_89，CUDA 12.8，Release。对象是 FP16 transposed LM head batch decode：原 rows kernel 用 `blockIdx.y` 逐行计算，权重列随 M 重复读取；新 small-M kernel 让一个 warp 持有 M 行累加器，权重每 lane 只读一次。逐行 lane-k 归约顺序不变。

## 正确性

prototype 输出 bitwise bad=0；生产新增 M=4 batch rows 与逐行 M=1 bitwise 测试通过；RTX 4090 全量 ctest 280/280 passed；targeted memcheck 0 errors，racecheck 0 hazards / 0 warnings。

## Kernel 证据

M=8,K=896，20 次计时：

| N | rows kernel | small-M | speedup |
|---:|---:|---:|---:|
| 32768 | 0.200909 ms | 0.060570 ms | 3.317× |
| 65536 | 2.061414 ms | 0.237517 ms | 8.679× |

这是大 vocab FP16 LM head kernel 口径，不是端到端 TPOT。

## 大 vocab 合成 FFI batch graph

为避免继续使用过小 vocab 的集成口径，合成 GGUF bench 已提升到 vocab=32768，hidden=896、24 层、14 Q heads、2 KV heads、FFN=4864，B=8，prompt 448，测量 100 次 batch decode step 墙钟。baseline 使用本特性合入前的 `w8a16_matmul.cu` object，并以同名成员替换静态库；`nm` 验证 baseline object/binary 中 small-M FP16 符号为 0、新二进制为 3，避免 A/B 两边误链接同一实现。

正向 base→small-M 与反向 small-M→base 交替各跑多轮，按 100 step 平均：

| 运行顺序 | rows baseline median | small-M median | median 差 |
|---|---:|---:|---:|
| base 先跑，3 轮 | 2.899466 ms/step | 2.846422 ms/step | 1.019× |
| small-M 先跑，5 轮 | 2.854458 ms/step | 2.820126 ms/step | 1.012× |

单轮范围重叠且个别配对方向反转；合并 8 轮的中位数为 baseline 2.876962 ms/step、small-M 2.822038 ms/step，约 1.019×。因此该集成口径只支持“弱正向、未观察到稳定退化”，不支持把 kernel 级 3.317×–8.679× 外推为 step 或端到端收益。合成 GGUF、缩小上下文与 wall-clock 口径仍不是现实 GGUF 端到端 TPOT/TTFT。

原始数据：`data/2026-11-29-fp16-smallm-lmhead/`。
