---
name: write-notes-like-deepseek
description: Use when a change is non-trivial (behavior, architecture, cross-file contracts, process/tooling, testing strategy, or on-disk/wire/config formats), when choosing between technical alternatives, superseding a decision, or writing a postmortem. Records the why and rejected options in .agents/notes/ with a script-enforced gate; skips purely mechanical edits (CRUD, styling, patches, tagging, formatting).
---

# Write Notes Like DeepSeek

> 方法提炼自 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) 的工程实践。本 Skill 只做一件事：为什么这样改、放弃了什么、怎么证明改对了，都留在一处，给下一个改这段代码的人用。

## 红线：先判要不要写

**快速返回——以下属于纯机械或局部改动，不写 Note，直接改代码：**

- 纯排版格式化、错别字、无歧义重命名
- 样式调整（不改行为）
- 依赖补丁（不改行为）、版本发布打标
- 常规 CRUD、单模块内看 diff 即懂的显式逻辑修复（无跨文件影响）

**命中以下任何一项即非平凡，必须写**：改了**行为**、**架构**、**跨文件契约**、**流程与工具链**、**测试策略**、**落盘 / 网络 / 配置格式**——或其他维护者日后可能重访的决定。一句话：**代码和单测说不出来的意图、边界、取舍，就是非平凡。** 判不准时，从严。

三条守则：

1. **优先就地同步，非必要不新建**：已有归属的改动直接更新那篇老笔记的事实（路径、符号、默认值），不追加流水账。
2. **禁止把一篇 Note 改写成另一个决定**：决定翻转 → 新开一篇并互链；事实修正 → 就地改。
3. **写新篇当场审计**：按模块名/关键词搜 proposed + implemented + rejected；命中当场分类（无关 / 部分重叠互链 / 完全吸收删或归档 / 过时提案 reject 或删），分类结果和新篇一起落盘，禁止推迟。

> 优先级：宿主项目的 `AGENTS.md` 与用户的直接指令高于本 Skill。

## 1. 路径即分类

每条 Note 的路径就是身份：`{lifecycle}/{class}/yyyy-mm-dd-topic.md`

**Lifecycle：** `proposed`（想法阶段）· `implemented`（已落地，与代码同批同步）· `rejected`（审慎否掉且能防重犯，否则删）· `archived`（已冻结的历史记录，见 §6）

**Class（封闭集 6 个）：** `feature` 新能力 · `bug-fix` 修缺陷 · `simplification` 只删不增 · `architecture` 结构怎么搭 · `process` 工具和流程 · `testing` 测试策略

细判据见 `references/classification.md`；不建 `INDEX.md`。

## 2. 文件格式（校验脚本核对）

前三行固定：`# Agent Note: <标题>` / 空行 / `Status: <状态>`，状态与所在 lifecycle 一致。Body 首节必须 `## Problem`，然后：

- `proposed`：`## Proposal` → 自由节 → `## Alternatives considered` → `## Acceptance criteria` → `## Risks`
- `implemented`：`## Decision`（现在时） → 自由节 → `## Alternatives considered` → `## Consequences`；禁止残留提案态标题
- `rejected`：冻结的 proposal 形态，结论在 `Status:` 行

**备选方案必写且只记真实考虑过的对手方案**：先写它最强的理由再否定，没有过的选项不要编。模板见 `templates/`，展开见 `references/note-format.md`。

## 3. 动手前检索历史决策

1. 入口注释（若有 `// Note: ...` 锚点）顺着读；
2. 分类树物理切片：架构看 `implemented/architecture/`，避坑看 `rejected/`；
3. 精准检索：`rg --hidden --glob '!.agents/notes/archived/**' "<关键词>" .agents/notes/`；
4. 模块文档的相对链接下钻。

**问用户之前先自己查**——以上能答的事实不占用户时间，只有真正的取舍才提问。

## 4. 什么时候写、什么时候改

- **重构/改名/移包/参数改动** → 原地更新持有该决定的老 Note 事实，正文永保现在时；
- **新想法还没动手** → 先写 `proposed`；
- **施工完转 implemented** → 同批改动里：移动目录、改 Status、`## Proposal` 改写为现在时 `## Decision`、验收/风险折进 `## Consequences`、删计划段；
- **被部分取代** → 两篇都留、互链；
- **被完全取代** → 新 Note 吸收旧篇独特理由后，能删则删，仍有独立防坑杠杆则归档（见 §6）；
- **被否决** → 能防重犯转 `rejected/`（`Status: rejected — <一句话原因>`），否则物理删除。

场景矩阵与改写清单见 `references/when-to-write.md`。

## 5. 怎么写好

- `## Consequences` 同时写代价和收益；简化必写已知上限与重访触发条件；
- 跨 Note 引用用相对 Markdown 链接，不裸数字；
- 写完后过 `references/quality-gate.md` 自检，只向用户报缺口和写得好的地方（≤5 行）；
- 行文与去泄露见 `references/prose-checklist.md`；简化机会见 `references/simplification-checklist.md`。

## 6. 归档与校验

**归档是手工操作，无封印、无 manifest**：`git mv` 到 `archived/<class>/` 即冻结，之后不再改正文；取代互链写在新笔记里，不写进归档篇。`archived/` 内容不参与日常校验，也不作为当前行为依据——评审时以 `implemented/` 为准。过时提案不进归档，转 rejected 或删除。

校验只剩一个命令、零依赖（Node >=18）：

```sh
npm run verify-notes   # = node scripts/verify-notes.mjs：目录结构 + 格式 + 相对链接
```

接入 CI 直接调同一命令即可。

## References

按需加载：

- `references/note-format.md` — 头块与 body 骨架展开
- `references/classification.md` — 6 class 判定与边界
- `references/when-to-write.md` — 何时新建 / 更新 / 流转
- `references/prose-checklist.md` — 行文与去泄露自检
- `references/simplification-checklist.md` — 简化机会自检
- `references/quality-gate.md` — 写后语义自检与汇报形态
