# Agent Note: 默认启用 direct paged attention 与 split-KV=8

Status: implemented

## Problem

paged decode 默认仍是 legacy gather + 单遍 attention。RTX 5070 Ti 与 RTX 4090 sweep 均显示：direct 单遍短窗口更快但长窗口不占优；split-KV 长窗口收益很大但短窗口比 direct 单遍慢。单独把任一开关翻正都不能形成无歧义默认配置。

## Decision

默认配置改为组合：`TLLM_PAGED_ATTENTION` 未设置时等价于 `auto/direct`，`TLLM_ATTN_SPLITKV` 未设置且实际走 direct/auto 时为 8；显式选择 `legacy` 时未设置的 split 仍为 1，使单点 rollback 保留旧行为。显式 split 取值仍覆盖默认；`num_splits=1` 的单遍锚点保留。选择 8 而非 16 是保守折中：RTX 4090 上 direct_splitkv=8 在所有测量 shape 均快于 legacy 单遍，同时短窗口固定开销低于 16。

后续例外（RTX 5070 Ti 证据）：paged batch `batch==8` 且实际走 batched fused split-KV
时默认改为 split4；B=2/B=4、scalar/continuous/legacy 与显式 env 覆盖保持本文语义。
见 [batch-8 paged decode default split-KV=4](./2026-12-24-batch8-splitkv4-default.md)。

## Alternatives considered

- **保持 legacy+单遍默认** — 数值语义最保守；但 RTX 4090 上 direct_splitkv=8 对所有测量 shape 都快 1.37×–4.83×，继续默认会放弃已验证收益，否决。
- **只默认 direct、不默认 split** — 短窗口更优；但 visible≥1024 长窗口 direct 单遍略慢于 legacy，不能作为统一默认，否决。
- **默认 split=16** — 长窗口最快；但短窗口固定开销高于 8，而 8 已全 shape 快于 legacy，选择更保守的 8。
- **按 visible 长度自适应** — 理论最优；但 decode graph 重放时 visible length 在 device 内存，host launch 形状不能随步改变，本次否决。

## Consequences

- **收益**：默认 paged decode 同时消除 gather 并利用 split-KV 并行化长窗口；RTX 4090 kernel sweep 中相对 legacy 单遍约 1.37×–4.83×。
- **代价**：split>1 改变 fp32 归约顺序，不承诺与旧单遍逐位相同；已有 oracle 容差门禁为 2e-3，实测最大约 6.1e-05。prefill 不受影响。strategy 2 连续 KV 初始不受影响，后续已由 [continuous split-KV 默认](2026-12-24-contiguous-splitkv-default.md) 接入同一 split 语义。显式 `TLLM_PAGED_ATTENTION=legacy` 可单点回退到旧寻址与旧单遍默认值。

## Verification

RTX 4090 clean rebuild 中 `PagedDispatchTest.*` 15/15 passed，全量 `ctest` 275/275 passed。新增门禁确认未设置时 direct=split8、显式 legacy 未设置 split 时仍为单遍。验证归档在 `docs/performance/results/2026-11-29-rtx4090-direct-splitkv8-defaults.md`。targeted compute-sanitizer 覆盖 direct+splitkv 默认、partials、splitkv graph replay 与 FFI batch graph bucket：racecheck 4/4、0 hazards，memcheck 4/4、0 errors（`docs/performance/results/data/2026-11-29-direct-splitkv8-sanitizer/`）。远程无 GGUF，未测真实模型 canary 或端到端 TPOT。
