# 2026-11-29 RTX 4090 decode 小 kernel 组合链测量

## Provenance

RTX 4090 sm_89，CUDA 12.8，Release 构建。该测量把已落地的四项融合放在同一条 24 层孤立 kernel 链中比较，避免把四个独立 microbenchmark 的节省机械相加。

## 口径

每层 separate 链 9 个节点：add、RMSNorm、Q/K/V bias×3、K/V scatter×2、K/V gather×2。fused 链 4 个节点：add+RMSNorm、QKV bias、KV scatter、KV gather。省略两条链共同的 GEMM/attention/RoPE/SiLU/residual，因此这不是完整 layer，更不是端到端 TPOT。

## 结果

| 24 层孤立链 | 总耗时 |
|---|---:|
| separate，216 nodes | 0.23569 ms |
| fused，96 nodes | 0.12884 ms |

graph replay 层面 **1.829×**，折合每层节省约 **4.452 µs**。机械折算 24 层约 106.8 µs/token，但这只是该孤立边界链理论上界，不能写成端到端收益。

原始文件：`data/2026-11-29-composite-small-kernels/`。
