# Agent Note: paged split-KV Step4 双组并行

Status: implemented

## Problem

`4818ca9` 后 paged B=8 attention（split5，约351 μs/step）仍是较大段。
`decode_online_softmax_range` 的 Step4 V 累加在 head_dim=64、block128 时只有前64线程
工作，后64线程空闲；大 tile 下每个 d 线程顺序扫描大量 token 并重算 exp。

split>1 已是非 bitwise 契约，但 `num_splits==1` 必须与单遍逐位一致；同时 batched
paged split-KV 与逐行 paged split-KV 在同一 split 下必须保持逐位一致，否则批量路径
失去一个重要的逐行回归 oracle。只在 batch kernel 并行 Step4 会在大 tile 下破坏这个
同 split 逐位契约，而原回归的 visible 太小、不会激活门控，无法暴露分歧。

## Decision

1. `decode_online_softmax_range` 增加模板参数 `kParallelStep4=false`（默认 false）与
   可选 `partial_hi/num_splits` 参数。
2. paged batch split-KV kernel 与逐行/scalar `attention_decode_paged_splitkv_kernel
   <false/true>` 都实例化 `kParallelStep4=true`；continuous kernel 保持 false。
3. 当 `head_dim==64 && nthreads==128 && num_splits>1 && tile_size>=64` 时：
   - `tid<64` 处理 token `[0, mid)`，`tid>=64` 处理 `[mid, tile_size)`，
     `mid=(tile_size+1)/2`；
   - 两组仍按 token 升序、同 `__expf(scores[i]-m_new)` 与 V 累加；
   - 第二组把 partial 写入调用 kernel 自己的 shared tail `partial_hi[64]`，
     `__syncthreads()` 后第一组合并并更新 `out_acc`。
4. batch kernel 与 row-wise paged kernel 各自在 shared tail 追加 `partial_hi`；不扩大
   全局 `AttentionSmemLayout`，continuous kernel shared 布局不变。
5. `num_splits==1` 或小 tile 走原路径，保持 split1 逐位锚点；split>1 接受新的 fp32
   合并顺序（既有非 bitwise 契约）。
6. `SplitKvBatchTest.BatchedPagedSplitKvMatchesRowwiseKernels` 使用 visible
   `{0, 7, 263}` 与40块块表；visible263 在 split4 下 chunk66，实际激活 parallel
   Step4，同时保留空行、小行与非法中间块 zero-row 覆盖。

batch 侧实现与测量证据见
[RTX 5070 Ti paged batch parallel Step4 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-paged-batch-parallel-step4.md)；
row-wise 扩展、契约修复与 scalar-row 测量见
[RTX 5070 Ti paged row-wise parallel Step4 报告](../../../../docs/performance/results/2026-12-24-rtx5070ti-paged-rowwise-parallel-step4.md)。

## Alternatives considered

- **只在 batch kernel 并行，接受 row-wise 分叉** — 范围最小、row-wise 不付 shared
  代价；但会破坏同 split batch-vs-rowwise 逐位契约，使批量路径失去直接逐行回归
  oracle，且旧测试因 visible 太小而静默漏检，否决。
- **回退 batch parallel Step4** — 能立即恢复逐位一致且实现最简单；但会放弃已验证的
  paged B=8 attention -11.6%、total -2.20% 与 prompt960 wall median -5.582% 收益，
  否决。
- **在共享 helper 里用 runtime 分支全局开启并行** — 最初尝试会让 continuous kernel
  即使不进入分支也退化约2%（codegen/shared layout变化）；改为模板只在 paged kernel
  实例化，恢复 continuous SASS/性能。
- **全局扩大 AttentionSmemLayout red** — 会影响所有 attention kernel shared 布局；
  改为只在启用 kernel 的 shared tail 追加 partial_hi。
- **对所有 tile 开启** — tile28 continuous 退化、tile56 neutral；用 tile_size>=64
  门控，让大 tile 受益。
- **改 Step1/QK dot 或 V load 布局** — 已有 shared-Q/shfl/unroll 负证据；本方案只并行
  Step4 空闲线程。
- **split1 也改并行** — 会破坏 num_splits==1 逐位锚点，否决。

## Consequences

- 初始 batch 落地（baseline `4818ca9`，RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、
  prompt448 paged batch eager CUPTI）：B=8 attention `351.33 → 310.59 μs/step`
  （-11.6%），total `1797.30 → 1757.78 μs`（-2.20%）；B=4 attention
  `251.92 → 241.80 μs`，total `1522.85 → 1507.92 μs`（-0.98%）。production wall
  B=8 prompt448 median -1.760%，prompt960 median -5.582%。
- row-wise 扩展（baseline `15170d5`，FFI strategy1 scalar-row B=1 eager CUPTI）：
  prompt960 attention `315.43 → 220.15 μs/step`（-30.21%），total
  `1521.62 → 1424.82 μs`（-6.36%）；production CUDA Graph wall 6轮 median
  **-5.589%**、mean -5.063%、5/6轮为负。prompt448 chunk 低于门控，parallel 分支
  不执行；观察到 attention `211.50 → 200.43 μs` 是 codegen/layout 副作用，不作为
  机制收益。
- 正确性：强化后的 batch-vs-rowwise bitwise 测试在 visible263/parallel 激活路径
  通过；完整 ctest 324/324；targeted 54/54；compute-sanitizer memcheck 0 errors、
  racecheck 0 hazards。
- SASS：row-wise 扩展只改变2个 `attention_decode_paged_splitkv_kernel<false/true>`
  instantiation，其余121/123 device function 与 `15170d5` 一致；continuous 与
  paged batch instantiation 不变。
- 代价：row-wise dynamic shared 增加 `head_dim` floats（head_dim64 为256 B）；split>1
  相对旧 row-wise 的 fp32 累加顺序改变。正确性继续依赖 split1 bitwise anchor、独立
  oracle 容差与同 split batch-vs-rowwise bitwise，而不是跨版本 bitwise。
- 边界：仅覆盖 paged split-KV head_dim64/block128、split>1 且 tile>=64；continuous、
  prefill、其他 head_dim 不变。若任一 paged kernel Step4 结构改变，必须同步另一侧或
  显式放弃并记录同 split bitwise 契约。
