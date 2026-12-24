# Agent Note: gate/up pair-tail input 布局

Status: rejected — B=8 收益被 producer 成本抵消，B=4 gate/up 与 producer 均退化

## Problem

`2fc4e48` 后 gate/up+SiLU 约449 μs/step，是最大段。down pairinput 证明相邻两个
128-k group 的 activation 连续摆放、16-byte load 有收益；但 gate/up K=896 不满足
K%256==0（896=3×256+128），现有 pair kernel 只支持整 pair。isolated 24 层冷权重
原型中“3 full pairs + 1 lane tail”pairtail kernel 相对 laneinput 为
0.436288→0.426368 ms（1.023×），bitwise bad=0。

## Proposal

被否决方案：FFN RMSNorm 新增 `add_rmsnorm_inplace_pairtail_dualwrite` 直接写
pair-tail 布局，gate/up 新增 pairtail input kernel 消费它；transformer 在 cc12、
M∈{4,8}、`hidden_dim%256==128` 时启用。不新增 pack 节点，standard output 保持权威。

## Evidence

完整实现后所有新增 bitwise/拒绝测试通过（RMSNorm pairtail hidden896/512/128、
gate/up pairtail M4/8、tail/non-tail 形状、standard/permuted 输出均一致），但真实模型
RTX 5070 Ti/Qwen2.5-0.5B Q4_K_M、prompt448 paged batch eager CUPTI：

| 段 | B=8 base | B=8 fused | B=4 base | B=4 fused |
|----|----------:|-----------:|---------:|----------:|
| gate/up epilogue | 447.982 μs | **434.177 μs（1.032×）** | 341.689 μs | 351.837 μs（更慢） |
| FFN RMSNorm | 66.076 μs | **73.788 μs（+11.7%）** | 66.714 μs | 74.801 μs（+12.1%） |
| total device-time | 1856.944 μs | 1855.870 μs（-0.06%） | 1554.064 μs | 1574.357 μs（+1.31%） |

kernel 数不变，checksum 一致。B=8 gate/up 节省约13.8 μs，但 producer 慢约7.7 μs，
净收益约1 μs（噪声）；B=4 gate/up 本身退化约10 μs，加上 producer 成本后 total
+1.31%，明确不可接受。全部生产改动已回退。

## Alternatives considered

- **保持 laneinput 不变** — 最终选择；B=4 与 total 证据都更好。
- **只对 M=8 启用 pairtail** — 最强理由是 B=8 gate/up 确实快约13.8 μs；但 producer
  仍慢7.7 μs，净收益仅约6 μs（0.3% total），wall 难以闭合，复杂度/收益不匹配。
- **保持 lane producer、独立 pack 生成 pairtail** — 多一个每层 kernel 节点，净收益
  更不可能覆盖 pack 成本，否决。
- **只优化 producer 输出映射** — producer 当前 vecperm store 已是 coalesced `uint2`，
  pairtail 偏移分支使其反而慢约12%，再优化空间不足。
- **改权重布局让 weight 也 pair-wide** — 需改 loader/所有消费者/fallback，风险远大于
  当前约0.3%上限，未立项。

## Consequences

- 不生产化；`kernels/rmsnorm.*`、`kernels/w8a16_matmul.*`、`src/transformer.cpp`
  与测试全部恢复 `2fc4e48`。
- 重要结论：producer layout 的额外分支成本不可忽略；不能只看 consumer kernel 的
  孤立加速比。B=4 的 gate/up pairtail 也没有正收益，不能按 M=8 外推。
- 未来若 hidden_dim 支持完整256倍数或改变 RMSNorm/weight 布局，可重新评估，但必须
  同时测量 producer+consumer 链与真实模型 wall。
