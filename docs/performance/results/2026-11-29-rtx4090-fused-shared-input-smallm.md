# 2026-11-29 RTX 4090 共享输入 small-M W8A16 融合

## Provenance

RTX 4090 sm_89，CUDA 12.8，Release 构建。对象是把共享输入的 Q/K/V（fused3）与 gate/up（fused2）small-M projection 放入同一扁平 column space；每个输出列仍由一个 warp 按原 small-M kernel 的 k 维顺序归约。生产 fallback、M=1、prefill 大 M 与非转置路径不变。

原始数据：`data/2026-11-29-fused-shared-input-smallm/`。

## 正确性

- kernel 级 fused2/fused3 与分开 small-M 在 M=2/4/8 下输出 bitwise 一致，覆盖非 warp 对齐尾块。
- FFI batch decode 定向测试通过。
- 全量 `ctest`：**279/279 passed**；真实 GGUF/tokenizer 用例仍按既有条件 skip。
- targeted compute-sanitizer：memcheck 0 errors，racecheck 0 hazards / 0 warnings。

## 组合链证据

24 层、每层不同权重的 CUDA Graph q/k/v/o/gate/up/down 组合链，5 轮：

| 路径 | median ms/replay |
|---|---:|
| separate projections | 2.548122 |
| fused Q/K/V + gate/up | 2.100286 |

组合链口径 **1.213×**。这不是端到端 TPOT，但避免了热 cache 单形状 microbenchmark 的误判。

## 合成大几何 FFI batch graph

合成 GGUF 接近 Qwen2.5-0.5B 几何，B=8，visible 449–548，测量 graph replay 段 `tinyllm_step` 墙钟，3 轮：

| binary | median ms/step | 单轮 ms/step |
|---|---:|---|
| baseline | 3.082196 | 3.019972, 3.125705, 3.082196 |
| fused | 2.697708 | 2.737576, 2.697708, 2.660343 |

合成 FFI batch graph 口径 **1.143×**。边界：合成 GGUF、缩小 vocab、无真实 tokenizer/模型流量；不能外推真实 GGUF 端到端 TPOT/TTFT。

## M=1 扩展负证据

同一融合思路试扩展到 M=1 时，bitwise 定向测试通过；但 24 层冷权重组合链在正/反测量顺序下波动很大，median 收益只有约 1.08×–1.13×且单轮可低于 1.0，不能稳定证明收益。因此生产实现不启用 M=1 融合。原始数据在 `fused-m1-chain*.csv`。
