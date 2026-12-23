#!/usr/bin/env python3
"""Summarize contiguous-KV FFI CUPTI attribution CSVs."""
import csv
import gzip
import collections
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
summary = {}
for path in sorted(ROOT.glob("contig_*.csv.gz")):
    rows = list(csv.DictReader(gzip.open(path, "rt")))
    bystep = collections.defaultdict(list)
    for row in rows:
        bystep[int(row["step"])].append(row)
    totals = []
    epilogues = []
    counts = []
    for _step, step_rows in sorted(bystep.items()):
        counts.append(len(step_rows))
        totals.append(sum(int(row["dur_ns"]) for row in step_rows) / 1000.0)
        epilogues.append(
            sum(
                int(row["dur_ns"])
                for row in step_rows
                if any(
                    key in row["kernel"]
                    for key in (
                        "add_bias_qkv",
                        "apply_rope_inplace",
                        "append_kv_at",
                        "qkv_bias_rope_append",
                    )
                )
            )
            / 1000.0
        )
    key = path.name.removeprefix("contig_").removesuffix(".csv.gz")
    summary[key] = {
        "total": statistics.median(totals),
        "epilogue": statistics.median(epilogues),
        "counts": sorted(set(counts)),
    }

for key, item in sorted(summary.items()):
    print(
        f"{key}: median_total_kernel_us={item['total']:.3f} "
        f"median_epilogue_kernel_us={item['epilogue']:.3f} kernels={item['counts']}"
    )
for round_idx in (0, 1):
    base = summary[f"base_r{round_idx}"]
    fused = summary[f"fused_r{round_idx}"]
    total_delta = base["total"] - fused["total"]
    epi_delta = base["epilogue"] - fused["epilogue"]
    print(
        f"round{round_idx}: total_delta_us={total_delta:.3f} "
        f"fused_total_delta_pct={(fused['total'] / base['total'] - 1) * 100:.3f} "
        f"epilogue_delta_us={epi_delta:.3f} epilogue_ratio={base['epilogue'] / fused['epilogue']:.3f}"
    )
