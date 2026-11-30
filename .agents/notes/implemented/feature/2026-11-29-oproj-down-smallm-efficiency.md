# Agent Note: oproj/down small-M 列内置换向量化 GEMM

Status: implemented

## Problem

CUPTI 归因（`docs/performance/results/2026-11-29-rtx4090-cupti-kernel-attribution.md`）
显示 oproj/down 非融合 small-M W8A16 GEMM 在 B=8 占 kernel 时间 34.3%
（1280.6us/step），随 B 近线性增长（B2/4/8 = 525/914/1281us）。粗算 B=8 纯 FMA
需求约 24us/step，实测约 50 倍差距——瓶颈构成未分解。

两轮隔离微基准（24 层独立权重 chain、oproj+down 合并工作集 123MB > 72MB L2、
CUDA graph capture+replay、变体逐轮交替；harness 与数据在
`docs/performance/results/data/2026-11-30-smallm-oproj-down-decomp/`）分解出：

1. 整数除法 `k/group_size` 是大头：down M=8 v0→v1（仅消除除法）41.6→29.8us。
2. 权重流地板 v3（memonly）≈14.4us 不随 M 变化；M=2 各变体已全部贴近地板，
   即 kernel 是**内存并行度受限**（每 warp 在途字节不足），不是带宽受限
   （同工作集 memcpy D2D 有效读带宽 459.6 GB/s，远高于 kernel 达成值）。
3. input 重复读取成本随 M 增长（v1→v2 差距）。
4. 手工 4x 展开（v4）反而更差（38.3us）：寄存器 40→48 无 spill 但调度/ILP
   模式变坏——负结果。

## Decision

采用**列内置换布局 + 向量化解码**（微基准 v6_permvec4），scoped 仅 wo/w2：

- 布局：加载时一次性置换，`pos(r) = (r & ~127) | ((r&31)<<2) | ((r>>5)&3)`，
  K%128==0 时为列内双射。效果：列内连续 4 字节依次对应逻辑
  k = lane+32*(4g+j)——lane 的一次 uint32 加载恰好得到其原 stride-32 k 序列的
  4 个连续元素。**每 lane 的 k 子集与累加顺序与标量 transposed kernel 完全
  一致，输出 bitwise 相同**（微基准 bad_bits=0；ctest bitwise 测试通过）。
- scale：group_size%128==0 时每个 128-k 窗口不跨量化组，每组一次加载、
  无需逐 k 除法（loader 恒 gs=128）。
- 收益机制：权重读取指令 4x 变宽提高每 warp 在途字节数，同时消除除法
  依赖链；归约顺序不变故无数值风险。
- 范围：`w8a16_matmul_permuted` 新入口仅服务 transformer.cpp 四处非融合
  调用点（oproj×3 + down×1）。wq/wk/wv/w1/w3 不动——其 data_t 被融合 kernel
  （w8a16_matmul3/2_same_input_transposed）消费，融合 kernel 不在本次范围。
- 调度契约：K%128==0 且 gs%128==0 且 M∈{1,2,4,8} 走向量化置换 kernel；
  K%128!=0 时 loader 按同一规则不置换、入口走标准 transposed 调度（行为
  逐位不变）；K%128==0 但 gs%128!=0（生产不存在）强制非转置路径保证正确性。

## Alternatives considered

- v5 非置换 vec4（k→lane 映射改变）：微基准最快（combo M=8 15.3us vs v6 17.7us）
  但非逐位（max_abs_diff≤2.4e-4，少量 bit 差）。放弃：数值论证标准不满足，
  且 M=8 差距主要来自 input 读取次数而非权重解码。
- 列阻塞（v7_cols2 / v8_permvec4c2，每 warp 2 列）：微基准全面更差——列方向
  并行度已足，阻塞只增加寄存器压力。方向明确否定。
- 纯除法消除（v1 shiftdiv）：M=8 与 v6 近似持平（18.2 vs 17.7us）但 M=2/4 无
  收益；v6 全 M 一致受益且同为 bitwise，故选 v6。
- 全局置换（所有 w8a16 权重）：拒绝。融合 kernel 消费的布局契约会被破坏，
  收益证据不覆盖融合路径，风险/收益不对等。
- split-K 增加并行度：放弃。引入跨 warp 归约改变数值，且 M=2 已在权重流
  地板说明并行度非瓶颈、在途字节才是。

## 结果与代价

- 微基准（combo oproj+down per_kernel_us，逐轮交替）：v6 vs v0 baseline
  M=2 7.38 vs 9.6（−23%）、M=4 9.61 vs 17.7（−46%）、M=8 17.69 vs 25.2（−30%）。
- 正确性：ctest 284/284 通过 0 失败（含新增
  PermutedFastPathBitwiseMatchesScalarDispatch——M∈{1,2,4,8}×{oproj,down 形状}
  +gs=256 边界全部 bitwise；PermutedEntryNonConformingFallsBack 回退正确性）。
- FFI 交替 A/B（RTX 4090，qwen2.5-0.5b Q4_K_M，graph on，3 轮交替）：
  B=1 2.1805→1.8072ms/step（−17.1%）、B=2 1.8784→1.8148（−3.4%）、
  B=4 2.6275→2.3614（−10.1%）、B=8 3.3346→3.1067（−6.8%）。每个 B 值内两臂
  checksum canary 逐位一致；B4/B8 逐轮方差 <0.1%。详见
  `docs/performance/results/2026-11-30-rtx4090-smallm-permuted-vec4.md`。
- 代价：wo/w2 的 data_t 布局语义改变（列内置换），任何未来直接消费这两张
  权重 data_t 的新 kernel 必须知晓契约（入口与 loader 注释均已披露）；
  M∉{1,2,4,8} 的 prefill 不受益（走非转置路径，与现状一致）。

## Risks

- M=8 收益主要来自权重流加速，input 重复读取成本仍在；serving 端到端
  收益未经测量，不外推。
- gs%128!=0 的假想模型走非转置慢路径（生产不存在，loader 恒 128）。
