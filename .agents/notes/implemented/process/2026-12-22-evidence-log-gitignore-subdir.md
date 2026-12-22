# Agent Note: 证据日志 gitignore 例外覆盖子目录 + 缺失日志如实披露

Status: implemented

## Problem

2026-12-22 跨仓证据审计发现：根 `.gitignore` 的例外规则
`!docs/performance/results/data/*.log` 中 `*` 不跨目录，只覆盖 `data/` 直接
子文件，**不覆盖 `data/<证据包>/` 子目录**。审计核实（`git ls-files` + 磁盘
对照 + `git log --all` 确认从未入库）以下被报告引用但永久缺失的日志：

- `data/2026-11-06-sanitizer/` 四份 sanitizer 日志（`sanitizer-memcheck.log`、
  `sanitizer-racecheck.log`、`racecheck-after-fix.log`、`memcheck-after-fix.log`）；
  该目录只剩 README.md，而 portfolio 证据索引曾声称"含修复前后日志"。
- `data/2026-11-29-add-rmsnorm/ctest-before.log` / `ctest-after.log`。
- `data/2026-11-29-paged-scatter-kv/ctest-after.log`。
- `data/2026-11-29-qkv-bias/ctest-after.log`。

缺失文件无法重新归档——历史硬件（RTX 4090 远程环境）与当时的软件状态不可
复原，事后重跑只能是新证据而非补缺。

## Decision

- `.gitignore` 例外改为 `!docs/performance/results/**/*.log`，覆盖任意深度
  子目录，与 cuflash 同日修复的写法一致。
- 不伪造、不重跑冒充历史证据；在受影响报告就地如实标注"未归档"及原因，
  明确汇总数字是唯一记录、证据强度降级的边界。
- sanitizer README 顶部加证据缺口披露块；三份 11-29 报告在"原始文件"清单
  逐项标注。
- portfolio 证据索引中"含修复前后日志"的失实声明同步修正（在 portfolio 仓
  单独提交）。

## Alternatives considered

- **重新跑 compute-sanitizer 生成新日志补进历史目录** — 能让目录看起来完整；
  但新日志的硬件、commit、日期都与 2026-11-06 不同，放进历史证据包会混淆
  provenance，违背证据冻结原则。如需复验应作为新的独立证据包归档。
- **直接删除缺失文件的引用行** — 最省事；但隐藏了证据曾经存在且缺失的事实，
   reviewer 对照时无法分辨"从未归档"与"引用笔误"，不如如实披露。
- **不做披露只修 gitignore** — 防止未来再犯但留下既有的失实引用；
  证据治理的价值恰恰在于对既有缺口也如实标注。

## Consequences

- **收益**：未来归档不再被子目录规则缺陷吞掉；既有缺口对 reviewer 透明，
  证据索引声明恢复为真；与 cuflash/cuda-foundations 同批修复形成一致的
  证据治理口径。
- **代价**：四份报告出现"未归档"标注，视觉上暴露了历史失误——这正是意图
  所在；sanitizer 汇总数字的证据强度永久低于原始日志，引用时需附带该边界。
- **验证**：`git check-ignore -v` 对 `data/<子目录>/x.log` 应不再命中忽略；
  `npm run verify-notes` 通过；受影响报告的引用清单与磁盘实际文件一致。
