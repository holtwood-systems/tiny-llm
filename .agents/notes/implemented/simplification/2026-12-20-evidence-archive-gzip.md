# Agent Note: 大型证据日志改用可逆 gzip 归档，raw 重算工具透明解压

Status: implemented

## Problem

`docs/performance/results/data/` 同时保存活跃 benchmark 附件、raw JSONL 与
正确性门禁日志。2026-12-20 对抗性审查复核到：全仓 58 个
`.log/.jsonl/.out/.err` 共 14.16 MiB，其中 7 个不小于 256 KiB 的归档文件
占 12.29 MiB。它们高度可压缩（gzip -9 后约 0.64 MiB），但全部是证据：
既不能按“日志噪音”删除，也不能为了瘦身牺牲可重算性。

其中两类文件有不同消费方式：DPA v1/v2 raw JSONL 由
`scripts/summarize_dpa.py` 与 `tests/test_dpa_summary.py` 直接重算；
sm52/gpu-gate 失败日志和 krow gate 输出主要供人审计。CUDA arch 笔记还把
sm52 失败日志误写为 `2026-11-05-gpu-gate.log`，实际文件是
`2026-11-05-gpu-gate-sm52-failed.log`，导致大日志看似无引用。

证据归档纪律已有两条相邻约束：[`DPA raw 重算`](../testing/2026-10-04-dpa-raw-summary-reproduction.md)
要求 raw 能独立复核统计；[`docs 证据排除格式门禁`](../process/2026-12-01-ci-format-docs-evidence-scope.md)
要求证据内容冻结，不能像源码一样事后重排。需要补的是存储容器边界：
冻结的是 payload 字节，不禁止用可逆压缩容器保存同一 payload。

## Decision

tiny-llm 的证据归档采用以下最小边界：

1. `docs/performance/results/data/` 中不小于 256 KiB 的既有
   `.log/.jsonl/.out/.err` 证据输出改为 gzip 归档，文件名追加 `.gz`；
   本批覆盖 7 个文件：2 个 DPA raw、1 个 RTX 4090 DPA raw、1 个 sm52
   gpu-gate 失败日志、3 个 krow gate JSONL。
2. 压缩使用 gzip level 9 且无原始文件名/mtime（效果等价于 `gzip -9 -n`），
   删除原路径前必须用 SHA-256 验证“原文件字节”与“`.gz` 解压字节”完全
   一致。证据冻结对象是解压后的
   payload；gzip 只是可逆容器，不重排、不编辑内容。
3. `docs/performance/results/data/SHA256SUMS` 记录压缩后 `.gz` artifact
   的 SHA-256。该清单只服务压缩 artifact 完整性核验，不实施 portfolio
   已降级的完整 evidence manifest schema。
4. `scripts/summarize_dpa.py` 对 `.jsonl` 与 `.jsonl.gz` 透明读取；历史
   DPA raw 的测试改指向压缩文件。重算逻辑、schema 校验和数值容差不变。
5. 小 summary、metadata、输入数据、运行脚本当前直接生成的文件以及低于
   256 KiB 的证据保持 plain text。未来新增证据在归档时按同一阈值判断；
   不做全仓库无差别压缩。
6. [CUDA arch 默认守护笔记](../bug-fix/2026-11-05-cuda-arch-default-never-applies.md)
   就地修正事实：sm52 失败批日志的正确归档名是
   `2026-11-05-gpu-gate-sm52-failed.log`（本批后为 `.gz`）。

## Alternatives considered

- **继续全部 plain text 入库** — 直接 `grep`、浏览器阅读和逐行 diff 最方便，
  也完全不需要读取适配；但 7 个不可再生的冻结证据占 12.29 MiB 工作树，
  其中 sm52 失败日志单文件 5.35 MiB，体量与日常审计频率明显不匹配，否决。
- **删除大日志或只保留 summary** — checkout 最轻，也避免压缩格式复杂度；
  但 sm52 全零输出、DPA sample 与 krow gate raw 是结论可审计性的本体，
  summary 不能重建失败细节和逐样本分布，违背证据不可变性的真实价值，否决。
- **外置 release artifact** — 能让当前 checkout 更轻，并保留 SHA-256/URL；
  但审计开始依赖 release 资产可用性与额外下载步骤，且这些文件已经存在于
  公开 git 历史，外置不能缩小历史 pack。对最大仅 5.35 MiB 的证据增加
  发布资产运维面，否决。
- **实施完整证据 manifest** — 机器可读 provenance 与 claim 边界最强；
  但 portfolio 已在 2026-12-20 把 509 行 schema 降级为 experimental，
  当前问题只需要 artifact 完整性，不需要复活一套无人消费的状态机，否决。

## Consequences

- **收益**：7 个大型证据在 checkout 中从 12.29 MiB 降为约 0.64 MiB
  （约 5.2%），raw 重算能力保留；`SHA256SUMS` 可用标准工具核验压缩
  artifact；sm52 证据链从“误引用/看似孤儿”恢复为可定位证据。
- **代价与已知上限**：
  - 公开 git 历史不会因本批缩小；旧 plain blob 仍留在历史里，压缩副本
    反而新增约 0.64 MiB 历史对象。本决定只改善当前 checkout、浏览噪音
    与未来归档边界，不声称减少 clone pack。
  - `.gz` 不再适合浏览器内直接阅读和行级 diff；审计需用 `zcat/zgrep`
    或仓库重算工具。小文件保持 plain，限制该成本只落在大型归档证据上。
  - `summarize_dpa.py` 增加压缩输入分支；如果未来 artifact 种类扩展到
    更多格式，不应继续堆格式特判，应重访统一归档/下载边界。
- **重访条件**：证据体积继续增长到 checkout 不可接受、需要离线发布资产、
  或压缩 artifact 开始阻碍日常审计时，重访是否改为 release artifact；
  若未来确需机器可读 provenance，按 portfolio 决策只从最小字段起步。

## Verification

- 压缩前逐文件计算原 payload SHA-256；写入 `.gz` 后解压重算，7/7 完全一致
  才删除原路径。
- `cd docs/performance/results/data && sha256sum -c SHA256SUMS` 覆盖本批
  7 个 `.gz`；`gzip -t` 同批通过。
- `python3 -m unittest discover -s tests -p 'test_dpa_summary.py' -v`：
  17/17 通过，继续从压缩后的 DPA v1/v2 raw 重算全部统计与校验负例；
  同一 v1 payload 的 plain 与 gzip 输入产生字节一致的重算输出。
- `npm ci && npm run build`（`docs/`）：VitePress build 完成。
- `node scripts/verify-notes.mjs` 通过。
