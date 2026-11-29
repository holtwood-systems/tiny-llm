# oproj/down small-M GEMM 效率优化（候选，未立项）

- 状态：proposed（feature）
- 日期：2026-11-29
- 依据：`docs/performance/results/2026-11-29-rtx4090-cupti-kernel-attribution.md`

## 问题

CUPTI 归因显示 oproj/down（非融合 small-M W8A16 GEMM）在 B=8 占 kernel 时间
34.3%（1280.6us/step），且随 B 近线性增长（B2/4/8 = 525/914/1281us）。
对比融合 QKV kernel 的单位投影成本低得多。

## 已核实的 kernel 结构事实（读源码所得，未实测验证）

- `w8a16_matmul_smallm_transposed_kernel<MVAL>`：一 warp 一列，权重每 lane 读一次
  摊薄 M 行；内循环 K/32 次迭代、每次 M 个独立累加器 FMA（ILP=M）。
- 粗算 B=8 oproj+down 纯 FMA 需求约 24us/step（FP32 峰值口径），实测 1281us，
  差距约 50 倍——既不是纯带宽也不是纯 FMA 吞吐瓶颈，疑似延迟/占用率受限。
- 逐列 warp 数 = N（oproj 896 列 → 896 warps = 28 blocks×4warps 口径），
  RTX 4090 128 SM，占用率天花板低；且每列 input 重复读取 N 次（L1/L2 命中兜底）。

## 候选方向（未评估）

1. 多列 per warp 或 block 级 tiling 提升占用率与 input 复用。
2. int8 权重解码与 scale 乘法移出内循环（每 k 重复 scales_t 读取可提提升缓存友好性）。
3. split-K 增加并行度（K=896/4864 较长，单 warp 串行链 K/32 次迭代）。

## 约束

- 语义必须逐位保持（weight 读取顺序影响浮点求和顺序——归约顺序变化会改变数值，
  需要逐位或容差证据，参照 argmax 修复的论证标准）。
- 需要先做单 kernel 微基准分解延迟构成，再决定是否立项；不要凭猜测重写。
