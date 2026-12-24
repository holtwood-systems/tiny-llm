#!/usr/bin/env python3
"""Summarize eager CUPTI attribution and paired production wall artifacts.

Expected files in this directory:
  attrib-paged-b{4,8}-{base,fused}.csv.gz
  paged-batch-wall-b{4,8}.jsonl
  optionally paged-batch-wall-b4-extra.jsonl

The script prints medians per step; it does not extrapolate beyond the fixed
synthetic prompt448 paged batch workload used by the harnesses.
"""
import csv
import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def category(name: str) -> str:
    if "rmsnorm_dualwrite_kernelEPK6" in name:
        return "attn_rmsnorm_dualwrite"
    if "rmsnorm_kernelEPK6" in name:
        return "attn_rmsnorm_standard"
    if "smallm_fused_laneinput_permuted" in name:
        return "qkv_laneinput"
    if "smallm_fused_permuted" in name:
        return "qkv_standard"
    if "add_rmsnorm_inplace_dualwrite" in name:
        return "ffn_rmsnorm_dualwrite"
    if "gateup_silu_laneinput" in name:
        return "gateup_laneinput"
    if "laneinput_permuted_residual" in name:
        return "down_laneinput_residual"
    if "smallm_laneinput_permuted_kernel" in name:
        return "oproj_laneinput"
    if "attention_decode" in name:
        return "attention"
    if "fp16_matmul" in name:
        return "lmhead"
    return "other"


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def load_attrib(path: Path):
    with open_text(path) as fh:
        rows = list(csv.DictReader(fh))
    by_step = defaultdict(list)
    for row in rows:
        by_step[int(row["step"])].append(row)
    steps = []
    for step, step_rows in sorted(by_step.items()):
        dur = Counter()
        count = Counter()
        for row in step_rows:
            key = category(row["kernel"])
            dur[key] += int(row["dur_ns"]) / 1000.0
            count[key] += 1
        steps.append(
            {
                "kernels": len(step_rows),
                "dur": dur,
                "count": count,
                "total": sum(int(row["dur_ns"]) for row in step_rows) / 1000.0,
            }
        )
    return steps


def med(values):
    return statistics.median(values) if values else 0.0


def summarize_attrib(data_dir: Path, batch: int):
    base = load_attrib(data_dir / f"attrib-paged-b{batch}-base.csv.gz")
    fused = load_attrib(data_dir / f"attrib-paged-b{batch}-fused.csv.gz")
    keys = [
        "attn_rmsnorm_standard",
        "attn_rmsnorm_dualwrite",
        "qkv_standard",
        "qkv_laneinput",
        "attention",
        "oproj_laneinput",
        "ffn_rmsnorm_dualwrite",
        "gateup_laneinput",
        "down_laneinput_residual",
        "lmhead",
        "other",
    ]
    print(f"B={batch} eager CUPTI attribution (us/step, median over steps)")
    for key in keys:
        b = med([step["dur"][key] for step in base])
        f = med([step["dur"][key] for step in fused])
        print(f"  {key:28s} {b:9.3f} -> {f:9.3f}   delta {f - b:+8.3f}")
    bb = med([step["dur"]["qkv_standard"] for step in base])
    ff = med([step["dur"]["qkv_laneinput"] for step in fused])
    if bb and ff:
        print(f"  QKV laneinput speedup proxy: {bb / ff:.3f}x (kernel-only medians)")
    rb = med([step["dur"]["attn_rmsnorm_standard"] for step in base])
    rf = med([step["dur"]["attn_rmsnorm_dualwrite"] for step in fused])
    if rb and rf:
        print(f"  attention RMSNorm dual-write cost: {rf - rb:+.3f} us/step (kernel-only medians)")
    bt = med([step["total"] for step in base])
    ft = med([step["total"] for step in fused])
    print(f"  {'total_kernel_duration':28s} {bt:9.3f} -> {ft:9.3f}   delta {ft - bt:+8.3f}"
          f" ({(ft / bt - 1.0) * 100:+.2f}%)")
    print(
        "  kernels/step "
        f"{sorted({step['kernels'] for step in base})} -> {sorted({step['kernels'] for step in fused})}; "
        f"qkv count {sorted({step['count']['qkv_standard'] for step in base})} -> "
        f"{sorted({step['count']['qkv_laneinput'] for step in fused})}; "
        f"attention rmsnorm count {sorted({step['count']['attn_rmsnorm_standard'] for step in base})} -> "
        f"{sorted({step['count']['attn_rmsnorm_dualwrite'] for step in fused})}"
    )
    print(f"  base step totals:   {[round(step['total'], 2) for step in base]}")
    print(f"  fused step totals:  {[round(step['total'], 2) for step in fused]}")
    print()


def summarize_wall(paths, batch: int):
    pairs = []
    checksums = set()
    step_counts = set()
    for path in paths:
        rows = [json.loads(line) for line in path.open()]
        checksums.update(row["final_checksum"] for row in rows)
        step_counts.update(row["step_checksum_unique"] for row in rows)
        for round_idx in sorted({row["round"] for row in rows}):
            b = next(row for row in rows if row["round"] == round_idx and row["variant"] == "base")
            f = next(row for row in rows if row["round"] == round_idx and row["variant"] == "fused")
            bp = b["wall_ms"]["p50"]
            fp = f["wall_ms"]["p50"]
            delta = (fp / bp - 1.0) * 100.0
            pairs.append((f"{path.stem}:{round_idx}", bp, fp, delta, b["round_order"]))
    deltas = [row[3] for row in pairs]
    print(f"B={batch} production CUDA Graph wall (paired p50 ms; negative is faster)")
    for label, bp, fp, delta, order in pairs:
        print(f"  {label}: base={bp:.6f} fused={fp:.6f} delta={delta:+.3f}% ({order})")
    print(
        f"  median delta {statistics.median(deltas):+.3f}%; mean {statistics.mean(deltas):+.3f}%; "
        f"range {min(deltas):+.3f}%..{max(deltas):+.3f}%"
    )
    print(f"  final checksums: {sorted(checksums)}")
    print(f"  step checksum unique counts: {sorted(step_counts)}")
    print()


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    for batch in (8, 4):
        summarize_attrib(data_dir, batch)
    summarize_wall([data_dir / "paged-batch-wall-b8.jsonl"], 8)
    b4_paths = [data_dir / "paged-batch-wall-b4.jsonl"]
    extra = data_dir / "paged-batch-wall-b4-extra.jsonl"
    if extra.exists():
        b4_paths.append(extra)
    summarize_wall(b4_paths, 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
