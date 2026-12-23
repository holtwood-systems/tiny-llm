#!/usr/bin/env python3
"""Summarize FFN residual FFI CUPTI attribution CSVs.

The callback CSV rows are in execution order within each step. In the baseline
that order makes the two w8a16_matmul_m1_permuted occurrences per layer
unambiguous: attention output projection first, FFN down projection second.
"""
import csv
import gzip
import collections
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    rows = list(csv.DictReader(gzip.open(path, "rt")))
    bystep = collections.defaultdict(list)
    for row in rows:
        bystep[int(row["step"])].append(row)
    return bystep


def summarize(variant, round_idx):
    bystep = load(ROOT / f"contig_{variant}_r{round_idx}.csv.gz")
    result = {}
    for step, rows in sorted(bystep.items()):
        total = sum(int(row["dur_ns"]) for row in rows) / 1000.0
        m1 = []
        residual = []
        add = []
        for row in rows:
            name = row["kernel"]
            dur = int(row["dur_ns"]) / 1000.0
            if "w8a16_matmul_m1_permuted_kernel" in name:
                m1.append(dur)
            if "permuted_residual_kernel" in name:
                residual.append(dur)
            if "add_inplace_kernel" in name:
                add.append(dur)
        if variant == "base":
            if len(m1) != 48 or len(add) != 24 or residual:
                raise ValueError(f"unexpected base kernel mix in step {step}")
            result[step] = {
                "total": total,
                "kernels": len(rows),
                "attention_m1": sum(m1[0::2]),
                "down_m1": sum(m1[1::2]),
                "add": sum(add),
            }
        else:
            if len(m1) != 24 or len(residual) != 24 or add:
                raise ValueError(f"unexpected fused kernel mix in step {step}")
            result[step] = {
                "total": total,
                "kernels": len(rows),
                "attention_m1": sum(m1),
                "residual": sum(residual),
            }
    return result


def med(values):
    return statistics.median(values)


summaries = {}
for variant in ("base", "fused"):
    for round_idx in (0, 1):
        s = summarize(variant, round_idx)
        summaries[(variant, round_idx)] = s
        kernels = sorted({v["kernels"] for v in s.values()})
        print(f"{variant}_r{round_idx}: kernels_per_step={kernels} "
              f"median_total_kernel_us={med(v['total'] for v in s.values()):.3f} "
              f"median_attention_m1_us={med(v['attention_m1'] for v in s.values()):.3f}")

for round_idx in (0, 1):
    base = summaries[("base", round_idx)]
    fused = summaries[("fused", round_idx)]
    base_chain = med(v["down_m1"] + v["add"] for v in base.values())
    base_down = med(v["down_m1"] for v in base.values())
    base_add = med(v["add"] for v in base.values())
    fused_resid = med(v["residual"] for v in fused.values())
    delta = fused_resid - base_chain
    total_delta = med(v["total"] for v in fused.values()) - med(v["total"] for v in base.values())
    print(
        f"round{round_idx}: base_down_m1_us={base_down:.3f} base_add_us={base_add:.3f} "
        f"base_down_plus_add_us={base_chain:.3f} fused_residual_us={fused_resid:.3f} "
        f"segment_delta_us={delta:.3f} segment_ratio={base_chain / fused_resid:.3f} "
        f"total_kernel_delta_us={total_delta:.3f}"
    )
