# Agent Note: 不给 attention/W8A16 kernel 变体贴四分类标签

Status: rejected — production/oracle/fallback 是调用上下文而非互斥身份，集中贴标签会复制并很快腐化现有契约

## Problem

`kernels/attention.cu` 与 `kernels/w8a16_matmul.cu` 已积累连续/direct、单遍/split-KV、逐行/batch、转置/permuted/fused 等多层变体。跨仓轻量化审查提出按
production / oracle / experiment / fallback 标注分类，希望降低后续删减或重排时的理解成本。

## Proposal

在两个 `.cu` 文件头部维护一张变体分类表，或在每个 kernel 旁贴上述四类标签；不删代码、不改调度，只增加静态说明。

## Alternatives considered

- **集中四分类表** — 最强理由是新读者能一眼看到哪些 kernel 可删或只是实验；但分类不是互斥身份：
  `attention_decode` 既是 legacy/contiguous 生产路径，也是 direct paged 差分测试的逐位 oracle；
  `w8a16_matmul_reference` 既是测试 oracle 和 `g_force_reference` 诊断路径，也是小输出与非 fast-M 形状的生产 fallback；
  split-KV 已是 direct decode 的生产默认，而单遍路径同时承担运行时 fallback。单标签必然失真，多标签又退化成逐调用点文档。
- **只标 experiment** — 能避免把多角色生产路径误标；但当前 fast/fused/permuted 变体均已进入生产调度或明确 fallback，没有稳定独立的 experiment 集合，标注几乎为空。
- **维持现状** — 保留 `attention.cuh` / `w8a16_matmul.cuh` 的入口契约、`.cu` dispatch 注释和 Transformer 调用点注释，信息虽分散但按真实调用上下文表述。采纳此项。

## Acceptance criteria

- 不新增四分类表或逐 kernel 标签；
- 后续清理变体时按调用点、dispatch 条件和测试/oracle 关系逐一论证，不以静态标签作为删除依据；
- 若未来把 experiment 改成编译期或独立 binary 边界，再重访分类。

## Risks

新读者仍需跨 header、dispatch 与 Transformer 调用点阅读才能判断变体角色；接受该成本，因为它低于维护一套必然多义、易过期的平行分类系统的成本。
