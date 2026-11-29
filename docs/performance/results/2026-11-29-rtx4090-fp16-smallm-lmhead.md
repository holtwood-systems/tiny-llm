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

这是大 vocab FP16 LM head kernel 口径，不是端到端 TPOT。合成 FFI bench 的 vocab=64，LM head 太小且本轮墙钟波动大，因此不作为采纳依据；原始 CSV 仅归档。

原始数据：`data/2026-11-29-fp16-smallm-lmhead/`。
