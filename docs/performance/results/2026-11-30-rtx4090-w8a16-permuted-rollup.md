# RTX 4090 w8a16 全量 permuted vec4 推广（FFI 交替 A/B 证据）

日期：2026-11-30。硬件：RTX 4090（远程）。模型：qwen2.5-0.5b-instruct-q4_k_m.gguf。
基线 A：master 3258599（wo/w2-only permuted）；被测 B：全量推广（wq/wk/wv/w1/w3
+ 融合 kernel permuted 向量化）。结论边界：仅适用于该模型/硬件/口径，不外推。

## 实现

- `w8a16_matmul_smallm_fused_permuted_kernel<MVAL,COUNT>`：融合 kernel 的列内置换
  向量化变体；`launchSmallMFused` 内部按 K%128/gs%128 规则 dispatch，签名不变。
- transformer 逐投影 11 处（q/k/v×3 组 + w1/w3）切 `w8a16_matmul_permuted`。
- loader 两路径（GGUF/binary）wq/wk/wv/w1/w3 共 10 处 permuted=true。
- 决策细节：`.agents/notes/implemented/feature/2026-11-30-w8a16-permuted-vec4-rollup.md`。

## 正确性

- ctest 285/285 通过 0 失败。融合 bitwise 测试改造为生产契约口径：fused 传
  permuted 布局 vs 逐投影标准布局标量 smallm transposed，M∈{2,4,8} 逐位一致
  （operand N 含 896/128/130 非对齐尾块）；新增 gs%128!=0 fused 拒绝回退测试。

## FFI 交替 A/B（graph on，TLLM_BATCH_DECODE=1，3 轮交替，6 步/轮取均值）

| B | A(wo/w2-only) ms/step | B(全量) ms/step | 增量变化 | 逐轮范围 |
|---|----------------------|----------------|----------|----------|
| 1 | 1.7951 | 1.6910 | −5.8% | −2.4%~−12.2%（B1 波动较大） |
| 2 | 1.8033 | 1.6981 | −5.8% | −4.7%~−6.6% |
| 4 | 2.3625 | 1.9958 | −15.5% | −15.5%~−15.6%（极稳定） |
| 8 | 3.1090 | 3.0588 | −1.6% | −1.5%~−1.8% |

逐轮原始数据：`data/2026-11-30-w8a16-permuted-rollup/ab_rollup_ffi_result.txt`。
每个 B 值内两臂 checksum canary 逐位一致。B2/B4/B8 逐轮方差小、方向一致。

形态解读（非承诺）：M=4 收益最大与微基准 round2 的 kernel 级形态（M=4 −46%
为各 M 峰值）一致——M=4 时内存流改善未被计算密度掩盖；B8 时 wall 瓶颈已
转向 oproj/down+attention，fused 增量被稀释。叠加 wo/w2 轮的累计参考
（跨两次独立测量，非正式口径）：B1 2.1805→1.6910（−22.5%）、
B4 2.6275→1.9958（−24.0%）、B8 3.3346→3.0588（−8.3%）。

注：harness 带 CUPTI 采集，wall 含采集开销，两臂一致、仅相对比较有效；
checksum canary 逐臂一致（非完整 logits 证明）。

## 边界

- M∉{1,2,4,8} 逐行 fallback 走 m1_permuted（bitwise 等价）；prefill 大 M 走
  非转置路径不受影响。
- 本次测量为**增量**收益（在 wo/w2 已优化基础上叠加），非相对原始 baseline。
