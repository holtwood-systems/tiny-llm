# Agent Note: paged batch split-KV Step4 双组并行

Status: implemented

## Problem

`4818ca9` 后 paged B=8 attention（split5，约351 μs/step）仍是剩余较大段。当前
`decode_online_softmax_range` 的 Step4 V 累加在 head_dim=64、block128 时只有前64线程
工作，后64线程空闲；B8 split5 的 chunk/tile_size=90，每个 d 线程顺序扫描90个 token
并重算 exp。

split>1 已是非 bitwise 契约；但 `num_splits==1` 必须与单遍逐位一致。可只在 paged batch
kernel 的 split>1 大 tile 路径让两组64线程各处理 tile 一半 token，再用 shared
partial_hi[64] 合并。

## Decision

1. `decode_online_softmax_range` 增加模板参数 `kParallelStep4=false`（默认 false）与
   可选 `partial_hi/num_splits` 参数；`kParallelStep4=true` 仅在 paged batch split-KV
   kernel 中实例化。
2. 当 `head_dim==64 && nthreads==128 && num_splits>1 && tile_size>=64` 时：
   - `tid<64` 处理 token [0, mid)，`tid>=64` 处理 [mid, tile_size)，mid=(tile_size+1)/2；
   - 两组仍按 token 升序、同 `__expf(scores[i]-m_new)` 与 V 累加；
   - 第二组把 partial 写入 batch kernel 自己的 shared tail `partial_hi[64]`，
     `__syncthreads()` 后第一组合并并更新 `out_acc`。
3. 其他 paged/continuous kernel 保持 `kParallelStep4=false`，原 AttentionSmemLayout 与
   原 Step4 代码不变；`partial_hi` 只占用 batch kernel 的额外 shared 尾部。
4. `num_splits==1` 或小 tile 走原路径，保持 split1 逐位锚点；split>1 接受新的 fp32
   合并顺序（既有非 bitwise 契约）。

实现与测量证据见
[RTX 5070 Ti paged batch parallel Step4 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-paged-batch-parallel-step4.md)。

## Alternatives considered

- **在共享 helper 里用 runtime 分支开启并行** — 最初尝试会让 continuous kernel 即使
  不进入分支也退化约2%（codegen/shared layout变化）；改为模板只在 batch kernel 实例化，
  恢复 continuous SASS/性能。
- **全局扩大 AttentionSmemLayout red** — 会影响所有 attention kernel shared 布局；
  改为只在 batch kernel 的 shared tail 追加 partial_hi。
- **对所有 tile 开启** — tile28 continuous 退化、tile56 neutral；用 tile_size>=64
  门控，让大 tile 受益。
- **改 Step1/QK dot 或 V load 布局** — 已有 shared-Q/shfl/unroll 负证据；本轮只并行
  Step4 空闲线程。
- **split1 也改并行** — 会破坏 num_splits==1 逐位锚点，否决。

## Consequences

- RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448 paged batch eager CUPTI：
  B=8 attention `351.33 → 310.59 μs/step`（**-11.6%**），total
  `1797.30 → 1757.78 μs`（**-2.20%**）；B=4 attention
  `251.92 → 241.80 μs`，total `1522.85 → 1507.92 μs`（**-0.98%**）；kernel 数保持
  175/174。continuous B1 对照 attention 180.09→181.15 μs、total
  1346.49→1350.31 μs 为噪声，continuous SASS 与 baseline 一致。
- production CUDA Graph wall：B=8 prompt448 6轮 delta `-1.397%, -1.137%, +5.160%,
  -2.123%, -2.192%, -2.339%`，median **-1.760%**、mean -0.671%、5/6负；B=4
  prompt448 4轮 `+0.794%, -3.645%, +1.260%, -1.431%`，median **-0.319%**、
  mean -0.756%、2/4负；B=8 prompt960 4轮 `-5.946%, -3.468%, -7.822%, -5.218%`，
  median **-5.582%**、mean -5.614%、4/4负。各 variant checksum 轮次间稳定。
- SASS：仅3个 paged batch kernel instantiation 变化，其余120/120 device function
  normalized streams 与 baseline 一致；测量 binary 与最终 build 123/123一致。
- 验证：SplitKv/Paged/Contiguous 35/35；完整 ctest 324/324（仅可选第二模型 fixture
  skip）；targeted 54/54；compute-sanitizer 89 tests memcheck0/racecheck0。
- 仅覆盖 paged batch kernel head_dim64/block128、split>1 且 tile>=64；continuous/
  paged scalar/其他 head_dim/prefill 不变；split>1 非 bitwise 契约不变，split1 anchor
  保持。
