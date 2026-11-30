# RTX 4090 CUPTI kernel 归因（permuted vec4 落地后）

日期：2026-11-30。commit：0212739。口径：eager（TLLM_FFI_CUDA_GRAPHS=0，
graph 内 kernel CUPTI 时间戳为 0 无法采集——本次采集曾验证）；eager kernel
时长可信但总和含启动/尾斜率，高于 graph wall，占比仅作相对比较。
模型：qwen2.5-0.5b-instruct-q4_k_m.gguf。原始数据：
`data/2026-11-30-cupti-attribution-post-permuted/`（attrib_eager_b1/b8.csv，
每 step 末 3 轮平均）。

## B=1（kernel time 2155us/step）

| kernel | us/step | 占比 |
|--------|---------|------|
| w8a16_matmul_m1_transposed x120（qkv/gate/up 逐投影 GEMV） | 713.3 | 33.1% |
| w8a16_matmul_m1_permuted x48（oproj/down，已优化） | 318.9 | 14.8% |
| attention_decode_paged_splitkv x24 | 316.4 | 14.7% |
| fp16 lm head x1（固定） | 289.1 | 13.4% |
| elementwise/小 kernel 群 x24/类（add_rmsnorm 89+rmsnorm 87.5+combine 69.5+scatter 54.7+bias_qkv 53.1+rope 52.2+silu_mul 49.3+add 49.2） | ~504 | 23.4% |

## B=8（kernel time 3385us/step）

| kernel | us/step | 占比 |
|--------|---------|------|
| w8a16 smallm_permuted x48（oproj/down，已优化） | 1055.0 | 31.2% |
| 融合 gate/up（smallm_fused Li2）x24 | 650.6 | 19.2% |
| attention splitkv batch x24 | 515.0 | 15.2% |
| 融合 qkv（smallm_fused Li3）x24 | 336.1 | 9.9% |
| fp16 lm head smallm x1（固定） | 313.1 | 9.2% |
| elementwise/小 kernel 群（固定，同 B=1 构成） | ~504 | 14.9% |

## 结论

1. wq/wk/wv/w1/w3 的标量解码路径（B=1 GEMV 33% + B=8 融合 29%）是 permuted
   vec4 机制未覆盖的最大剩余类——立项见
   `.agents/notes/proposed/feature/2026-11-30-w8a16-permuted-vec4-rollup.md`。
2. lm head 289-313us 已达纯读带宽地板 1.06-1.15×（272MB 权重），不立项。
3. elementwise 约 504us/step 固定成本为延迟/占用率地板（单 kernel 2-3.7us
   操作 ~14KB 数据），graph 内真实占比待 graph 口径取证，暂缓。

边界：eager 口径、该模型/硬件；kernel 时长含 eager 启动效应，占比不换算
graph wall 收益。
