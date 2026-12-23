#!/usr/bin/env python3
"""Summarize the archived attention weight-reuse measurements."""
import csv
import collections
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def summarize_decode():
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    for variant in ("base", "conditional"):
        for r in range(5):
            with open(ROOT / f"graph_{variant}_r{r}.csv") as fh:
                for row in csv.DictReader(fh):
                    key = (int(row["visible_len"]), int(row["variant"]))
                    data[key][variant].append(float(row["median_us_per_layer"]))
    print("visible variant base_med conditional_med ratio paired_delta_range_pct")
    for key in sorted(data):
        base = statistics.median(data[key]["base"])
        new = statistics.median(data[key]["conditional"])
        deltas = [
            (n / b - 1.0) * 100.0
            for n, b in zip(data[key]["conditional"], data[key]["base"])
        ]
        print(
            f"{key[0]} {key[1]} {base:.6f} {new:.6f} {base/new:.3f} "
            f"{min(deltas):+.2f}..{max(deltas):+.2f}"
        )


def summarize_prefill():
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    for variant, prefix in (("base", "prefill_base"), ("reuse", "prefill_reuse")):
        for r in range(5):
            with open(ROOT / f"{prefix}_r{r}.csv") as fh:
                for row in csv.DictReader(fh):
                    data[int(row["seq_len"])][variant].append(float(row["median_ms"]))
    print("seq base_med_ms reuse_med_ms ratio paired_delta_range_pct")
    for seq in sorted(data):
        base = statistics.median(data[seq]["base"])
        new = statistics.median(data[seq]["reuse"])
        deltas = [
            (n / b - 1.0) * 100.0 for n, b in zip(data[seq]["reuse"], data[seq]["base"])
        ]
        print(
            f"{seq} {base:.6f} {new:.6f} {base/new:.3f} "
            f"{min(deltas):+.2f}..{max(deltas):+.2f}"
        )


if __name__ == "__main__":
    summarize_decode()
    print()
    summarize_prefill()
