# Agent Note: 笔记治理工具瘦身——单脚本零依赖、归档去封印

Status: implemented

## Problem

跨仓对抗性审查（2026-12-20）确认：笔记治理 machinery 在 8 个仓复制了 62 个
TS 脚本约 7.5k 行且版本已分叉；所有仓靠 `npx tsx` 临场解析运行校验，tsx 未写入
任何 devDependencies、无锁定；归档封印机制（archive CLI + 测试 + manifest
校验，每仓 500 余行）在全工作区只服务过 2 篇归档笔记。流程投入与实际使用
严重错配。

## Decision

本仓治理工具与全部 8 个采用仓同批瘦身为同一版本（决策母版见 portfolio 仓
`.agents/notes/implemented/simplification/2026-12-20-note-governance-slimming.md`）：

1. 校验合并为单个零依赖 `scripts/verify-notes.mjs`（Node >=18 直跑），检查规则
   逐项移植不变，本仓存量活跃笔记原样全部通过；
2. 删除归档 machinery（archive CLI、封印校验、回归测试、锚点体检脚本）与
   `archived/manifest.json`；归档降级为手工 `git mv` 冻结，无封印无 manifest；
3. skill 文档减薄，随机制消亡的归档/校验参考文档删除；
4. 笔记格式与目录纪律不变——瘦身对象是 machinery，不是纪律。

## Alternatives considered

- **tsx 入 devDependencies + lock 的最小修复**——解决未锁定但保留 982 行/仓的
  脚本体量与几乎无人使用的归档封印，否决。
- **集中分发治理工具**——根除复制漂移但引入分发机制本身的新维护面，且各仓
  独立 clone 后无法自足校验，否决。
- **废弃笔记体系**——笔记本身是跨仓决策追溯的关键资产；保留纪律、砍掉
  machinery 才是对症方案，否决。

## Consequences

- **收益**：脚本从 982 行 TypeScript（8 个文件）降到约 230 行零依赖 JavaScript
  （1 个文件）；tsx/npx 未锁定问题消失，无 node_modules 的干净检出可离线校验；
  分叉面收缩到单文件。
- **代价与已知上限**：归档失去机械封印，冻结靠纪律而非哈希校验；脚本仍是
  每仓一份复制，若再次分叉应重访集中分发。重访条件：协作者增多、归档篡改
  事故或脚本分叉复发。

## Verification

`node scripts/verify-notes.mjs` 与 `npm run verify-notes` 在本仓通过，
存量活跃笔记零修改原样通过；无 node_modules 与网络依赖。
