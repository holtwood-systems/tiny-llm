# Agent Note: 证据归档 gitignore 强制门（check-evidence-ignored.sh）

Status: implemented

## Problem

原始证据文件（`*.log`、`*.csv` 等）若被 .gitignore 匹配，`git add` 会静默跳过：
证据从未入库，报告却继续引用它，且缺失往往在数月后审计时才发现。2026-12-22
本仓群已在三个仓披露过同类事故（tiny-llm 子目录例外不递归、cuflash/cuda-foundations
历史日志从未入库），当时的结论之一是"靠窄例外加人工核对，够用但不是强制门"。

## Decision

引入 `scripts/check-evidence-ignored.sh` 作为强制门，并接入 CI（`evidence-gate.yml`，
push 与 PR 触发）。脚本做两层审计：

1. **配置审计**（CI 确定性）：对每个证据目录（`docs/performance/results`）在三层深度
   探测 log/csv/out/txt/json 五种后缀的合成路径，任何探针被 `git check-ignore`
   匹配即失败。它是纯 committed 规则的函数，所以 CI 能拦住 .gitignore 回归——
   即使丢失的文件本身永远到不了 CI。
2. **文件审计**（主要本地价值）：证据目录内现存的"未跟踪且被忽略"文件
   就是正在发生的静默丢失，响亮报错。

归档新证据前本地运行 `bash scripts/check-evidence-ignored.sh`；失败时按输出
指引收窄规则或补**递归**例外（`!<dir>/**/*.log`，单层 `<dir>/*.log` 不覆盖
子目录——这正是 tiny-llm 事故的原始形态，脚本探针会复现它）。
## 首次运行即捕获现役漏洞

脚本首轮运行即在 tiny-llm 捕获同构缺口：`*.out` 全局忽略在证据目录无例外，
而仓内已有 3 个被跟踪的 `.out` 证据文件（历史遗留），未来 `.out` 证据会被静默吞掉。
同批已补 `!docs/performance/results/**/*.out` 例外。这层价值是纯文档约定
无法提供的。


## Alternatives considered

- **只写文档约定归档时自查**：最强理由是零成本；但本轮审计已证明人工核对
  会跨仓、跨月失效，纯文档约定正是事故成因之一。
- **pre-commit 钩子而非 CI**：能更早拦截；但钩子按 clone 可选装，CI 是唯一
  不可绕过的强制面，且配置审计在 CI 中已是确定性的，钩子收益增量小。
- **接入 verify-notes.mjs 统一入口**：少一个文件；但证据门禁与笔记校验是
  不同关注点，且 verify-notes 在各仓实现已分化，合并反而增加耦合。

## Consequences

代价：每个仓多一个脚本与一个极简 CI 工作流（秒级）；证据目录清单硬编码在
脚本顶部，新增证据根目录时需手动扩展（脚本会对不存在的目录打印 info 跳过）。
收益：.gitignore 回归在 CI 红灯而非数月后的审计缺口；归档动作有明确预检命令。
已知上限：探针后缀矩阵是枚举近似，不能覆盖未来全新的证据格式——出现新格式时
应同时加进 `PROBE_EXTS`。重访触发：证据目录结构变更或新证据格式出现。
