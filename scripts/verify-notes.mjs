#!/usr/bin/env node
/**
 * Verify the Agent Note tree: structure, header format, required sections,
 * and internal relative links. Single dependency-free script (Node >=18).
 * Run: node scripts/verify-notes.mjs
 * Notes root: .agents/notes under cwd, or AGENT_NOTE_ROOT env.
 */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { dirname, resolve, sep } from "node:path";

const LIFECYCLES = ["proposed", "implemented", "rejected"];
const CLASSES = ["feature", "bug-fix", "simplification", "architecture", "process", "testing"];
const ROOT_ALLOWLIST = new Set(["AGENTS.md", "CLAUDE.md"]);
const noteRoot = resolve(process.env.AGENT_NOTE_ROOT ?? resolve(process.cwd(), ".agents/notes"));

function listMd(dir, prefix) {
  if (!existsSync(dir)) return [];
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) continue;
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) out.push(...listMd(resolve(dir, entry.name), rel));
    else if (entry.isFile() && entry.name.endsWith(".md")) out.push(rel);
  }
  return out;
}

function walkNoteTree() {
  const notes = [];
  const errors = [];
  if (!existsSync(noteRoot)) return { notes, errors };
  for (const entry of readdirSync(noteRoot, { withFileTypes: true })) {
    if (entry.name === "INDEX.md") {
      errors.push("structure: INDEX.md — centralized Agent Note indexes are forbidden; browse the lifecycle/class tree or search the repository");
      continue;
    }
    if (entry.isDirectory() && entry.name !== "archived" && !LIFECYCLES.includes(entry.name)) {
      errors.push(`structure: ${entry.name}/ — unknown lifecycle folder (allowed: ${LIFECYCLES.join(", ")}, plus archived/)`);
    }
  }
  for (const lifecycle of LIFECYCLES) {
    for (const match of listMd(resolve(noteRoot, lifecycle), lifecycle).sort()) {
      const segs = match.split("/");
      if (segs.length === 2 && ROOT_ALLOWLIST.has(segs[1] ?? "")) continue;
      if (match.endsWith(".zh.md")) continue;
      const cls = segs[1];
      const base = segs[2];
      if (segs.length !== 3 || cls === undefined || base === undefined) {
        errors.push(`structure: ${match} — expected {lifecycle}/{class}/file.md (got depth ${segs.length})`);
        continue;
      }
      if (!CLASSES.includes(cls)) {
        errors.push(`structure: ${match} — unknown class folder "${cls}" (allowed: ${CLASSES.join(", ")})`);
        continue;
      }
      if (!/^\d{4}-\d{2}-\d{2}-.+\.md$/.test(base)) {
        errors.push(`structure: ${match} — filename must be yyyy-mm-dd-topic.md`);
        continue;
      }
      notes.push({ lifecycle, rel: match, date: base.slice(0, 10) });
    }
  }
  return { notes, errors };
}

const STATUS = {
  proposed: /^Status: proposed$|^状态[:：] ?(?:proposed|已提议)$/,
  implemented: /^Status: implemented$|^状态[:：] ?(?:implemented|已实现)$/,
  rejected: /^Status: rejected — .+$|^状态[:：] ?(?:rejected|已否决) — .+$/,
};

const PROBLEM_FIRST = ["## Problem", "## 问题"];

const REQUIRED = {
  proposed: [
    ["## Proposal", "## 提议", "## 方案", "## 提案"],
    ["## Acceptance criteria", "## 验收标准", "## 验收条件", "## 接受标准"],
    ["## Risks", "## 风险"],
  ],
  implemented: [
    ["## Decision", "## 决定", "## 决策"],
    ["## Consequences", "## 后果", "## 影响", "## 结果", "## 结果与代价", "## 影响与验证"],
  ],
  rejected: [
    ["## Proposal", "## 提议", "## 方案", "## 提案"],
  ],
};

const BANNED_IMPLEMENTED = new Set([
  "## proposal", "## plan", "## migration plan", "## acceptance criteria",
  "## 提议", "## 方案", "## 提案",
  "## 计划", "## 规划", "## 迁移计划",
  "## 验收标准", "## 验收条件", "## 接受标准",
]);

const ALTERNATIVES_RE = /^## (?:Alternatives considered|.{0,8}?(?:替代方案|备选(?:方案)?))$/;
const FORMAT_ADOPTED = "2026-07-05";
const GRANDFATHER = "<!-- agent-note-format: alternatives-not-recorded (pre-format Agent Note) -->";

function headingBase(h) {
  return h.replace(/[（(].*$/, "").trimEnd();
}

/** Normalize BOM/CRLF, then mask fenced code and HTML comment regions. */
function maskSource(raw) {
  const normalized = raw.replace(/^﻿/, "").replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  const fenced = new Array(lines.length).fill(false);
  const commented = new Array(lines.length).fill(false);
  let inFence = false;
  let inComment = false;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    fenced[i] = inFence;
    commented[i] = inComment;
    if (!inComment && /^\s{0,3}```/.test(l)) {
      fenced[i] = true;
      inFence = !inFence;
    } else if (inFence) {
      fenced[i] = true;
    }
    if (inFence) continue;
    const openIdx = inComment ? -1 : l.indexOf("<!--");
    const closeIdx = l.indexOf("-->");
    if (inComment) {
      commented[i] = true;
      if (closeIdx !== -1) inComment = false;
    } else if (openIdx !== -1) {
      commented[i] = true;
      if (closeIdx === -1 || closeIdx < openIdx) inComment = true;
    }
  }
  return { lines, fenced, commented };
}

function isProseLine(src, i) {
  if (src.fenced[i] || src.commented[i]) return false;
  return !/^\s*>/.test(src.lines[i]);
}

const { notes, errors } = walkNoteTree();
const LINK_REGEX = /\[([^\]]+)\]\(([^)]+)\)/g;

for (const note of notes) {
  const fail = (msg) => { errors.push(`format: ${note.rel} — ${msg}`); };
  const noteFullPath = resolve(noteRoot, note.rel);
  const rawText = readFileSync(noteFullPath, "utf8");
  const src = maskSource(rawText);
  const { lines } = src;
  const proseIdx = [];
  for (let i = 0; i < lines.length; i++) if (isProseLine(src, i)) proseIdx.push(i);
  const prose = proseIdx.map((i) => lines[i]);

  if (!/^# Agent Note[:：] ?\S/.test(lines[0] ?? "")) fail("line 1 must be `# Agent Note: <title>`");
  if (lines[1] !== "") fail("line 2 must be blank");

  const re = STATUS[note.lifecycle];
  if (re && !re.test(lines[2] ?? "")) fail(`line 3 must match ${note.lifecycle} status grammar (${String(re)})`);
  if (lines[3] !== "") fail("line 4 must be blank");

  const looksLikeStatusLine = (l) => {
    const t = l.trim();
    return Object.values(STATUS).some((r) => r.test(t));
  };
  const statusCount = prose.filter(looksLikeStatusLine).length;
  if (statusCount !== 1) fail("Status: line must appear exactly once");

  const h2s = prose.filter((l) => l.startsWith("## ")).map((l) => l.trimEnd());
  const bases = h2s.map(headingBase);
  if (!PROBLEM_FIRST.includes(headingBase(h2s[0] ?? ""))) {
    fail(`first section must be ## Problem or ## 问题 (got ${JSON.stringify(h2s[0] ?? "<none>")})`);
  }

  for (const group of REQUIRED[note.lifecycle] ?? []) {
    if (!group.some((h) => bases.includes(h))) fail(`missing one of ${JSON.stringify(group)}`);
  }

  if (note.lifecycle === "implemented") {
    for (const h of bases.filter((x) => BANNED_IMPLEMENTED.has(x.toLowerCase()))) {
      fail(`banned in implemented: ${h}`);
    }
  }

  const hasSection = bases.some((h) => ALTERNATIVES_RE.test(h));
  const hasGrandfather = rawText.includes(GRANDFATHER);
  if (hasSection && hasGrandfather) fail("carries both ## Alternatives considered and grandfather comment — drop the comment");
  if (!hasSection && !hasGrandfather) {
    fail("missing ## Alternatives considered / ## 备选方案");
  }
  if (hasGrandfather && note.date >= FORMAT_ADOPTED) fail(`grandfather comment only valid before ${FORMAT_ADOPTED}`);

  // Relative markdown links inside active notes must resolve within the tree.
  let match;
  while ((match = LINK_REGEX.exec(rawText)) !== null) {
    const rawTarget = match[2]?.trim();
    if (!rawTarget) continue;
    if (rawTarget.startsWith("http://") || rawTarget.startsWith("https://") || rawTarget.startsWith("#") || rawTarget.startsWith("mailto:") || rawTarget.includes("…")) {
      continue;
    }
    const fileTarget = rawTarget.split("#")[0];
    if (!fileTarget) continue;
    const resolvedTarget = resolve(dirname(noteFullPath), fileTarget);
    if (!resolvedTarget.startsWith(noteRoot + sep)) continue;
    if (!existsSync(resolvedTarget)) {
      errors.push(`link: ${note.rel} -> "${rawTarget}" target file does not exist`);
    }
  }
}

if (errors.length) {
  for (const e of errors) console.error(e);
  process.exit(1);
}

console.log(`ok: ${notes.length} note(s) tree, format and relative links verified`);
