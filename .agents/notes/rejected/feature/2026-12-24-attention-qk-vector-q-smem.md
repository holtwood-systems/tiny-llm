# Agent Note: attention QK dot 向量读取 shared Q

Status: rejected — 真实模型 B=8 attention 退化约 4.1 μs，scalar shared Q load 已足够高效

## Problem

`38a2b12` 后 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、固定 prompt448 paged batch
B=8 eager CUPTI 中 attention batch splitkv 约 379 μs/step。`decode_online_softmax_range`
的 QK score 阶段使用 `qk_dot_vec8`：K 行已按 `uint4` 向量加载，但 Q 从 shared memory
做 8 次 scalar half load；静态 SASS 中可见大量 `LDS`。

## Proposal

被否决的方案：把 attention decode 动态 shared memory 基址声明为 16-byte 对齐，
`qk_dot_vec8` 每个 8-dim chunk 同时对 Q 与 K 做 `uint4` 读取，仍按 d+0..d+7 原顺序
执行 `score += q*k`；不改布局、split、block size 或 API。

## Evidence

实现后 bitwise 门禁 34/34 通过（split/paged/contiguous dispatch），checksum 完全一致，
但真实模型测量没有收益：

- B=8 eager CUPTI attention batch splitkv：`379.408 → 383.512 μs/step`（**+4.104 μs，
  +1.08%**）；total kernel duration 算术和 `1868.787 → 1879.236 μs`（+0.56%），
  kernel 数保持 199。
- B=4 attention：`252.766 → 252.798 μs`（+0.032 μs，噪声）；total -0.43% 为噪声。
- 两个 batch checksum 均与 baseline 一致，说明数值契约成立，失败是性能形态问题。

合理归因：Q 在同一 token tile 内被所有 token 线程以相同 d 顺序读取，shared memory
broadcast/scalar load 已被编译器有效处理；`uint4` 加载后还需位提取/解包并占用额外
寄存器，收益小于开销。该归因是解释而非完整因果证明；结论以实测为准，改动已完全回退。

## Alternatives considered

- **保持 scalar Q shared load** — 最终选择；真实模型证明它比 uint4 Q 更快。
- **把 Q 预载到寄存器跨 tile 复用** — 每线程 head_dim=64 需要大量寄存器，occupancy
  代价高，本轮未实施。
- **使用 half2 点积或 tensor core** — 改变舍入/归约顺序，破坏数值契约，否决。
- **改 V 累加线程映射/并行归约** — 可能增加活跃 warp，但改变 fp32 累加顺序，工程与
  数值风险大，未混入。
- **只优化 K 加载** — K 已是 `uint4` 向量路径，无进一步合法宽度。

## Consequences

- 不生产化，`kernels/attention.cu` 保持 `38a2b12` 原样；未来不要仅凭静态 `LDS`
  数量再次立项“向量读取 shared Q”，除非先有新的硬件/编译器或不同 head_dim 正证据。
- 方法论：shared broadcast load 的静态指令数不等于真实瓶颈；任何 attention load
  形态改动都必须在真实模型 eager CUPTI 与 paired wall 下裁决。
- 测量原始输出可在会话临时目录重跑相同 harness；本负结果不产生新数据提交。
