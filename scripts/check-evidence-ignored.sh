#!/usr/bin/env bash
# check-evidence-ignored.sh — evidence-archive gitignore pre-gate
#
# Why: raw evidence artifacts (*.log, *.csv, ...) inside evidence directories
# must never be matched by .gitignore. An ignored artifact is silently skipped
# by `git add`, so the evidence never enters the repo while reports keep
# referencing it — incident class disclosed 2026-12-22 across tiny-llm /
# cuflash / cuda-foundations (see .agents/notes).
#
# Audit 1 (config, deterministic in CI): probe synthetic paths at several
#   depths inside every evidence dir; fail if any probe is ignore-matched.
#   This is a pure function of committed ignore rules, so CI catches
#   regressions even though the lost files themselves never reach CI.
# Audit 2 (files, mainly local value): any untracked file inside an evidence
#   dir that is ignore-matched is a silent-loss candidate right now.
#
# Run before committing new evidence:  bash scripts/check-evidence-ignored.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# Evidence directories of this repository (roots that intentionally archive
# raw artifacts). Extend when new evidence roots appear.
EVIDENCE_DIRS=(
  "docs/performance/results"
)

# Artifact extensions evidence archives use or plausibly will use.
PROBE_EXTS=(log csv out txt json)

fails=0

for dir in "${EVIDENCE_DIRS[@]}"; do
  if [ ! -d "$dir" ]; then
    printf 'info: evidence dir %s does not exist (nothing to audit)\n' "$dir"
    continue
  fi
  for ext in "${PROBE_EXTS[@]}"; do
    for probe in \
      "$dir/evidence-probe.$ext" \
      "$dir/probe-a/evidence-probe.$ext" \
      "$dir/probe-a/probe-b/evidence-probe.$ext"; do
      if git check-ignore -q -- "$probe"; then
        printf 'FAIL: evidence probe ignored: %s\n' "$probe" >&2
        fails=$((fails + 1))
      fi
    done
  done
done

for dir in "${EVIDENCE_DIRS[@]}"; do
  [ -d "$dir" ] || continue
  while IFS= read -r f; do
    if git check-ignore -q -- "$f"; then
      printf 'FAIL: untracked evidence file is gitignored (silent loss): %s\n' "$f" >&2
      fails=$((fails + 1))
    fi
  done < <(git ls-files --others -- "$dir")
done

if [ "$fails" -gt 0 ]; then
  cat >&2 <<EOF2

$fails evidence-gitignore violation(s).
Evidence artifacts must be committable. Fix by narrowing .gitignore or adding
a scoped recursive exception, e.g.:  !<evidence-dir>/**/*.log
Then re-run: bash scripts/check-evidence-ignored.sh
EOF2
  exit 1
fi
printf 'OK: evidence dirs are not gitignore-swallowed (%s dir(s) audited)\n' "${#EVIDENCE_DIRS[@]}"
