#!/usr/bin/env python3
"""Summarize split-KV fused-combine evidence from the raw artifacts in this directory."""
import collections
import csv
import gzip
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def med(xs):
    return statistics.median(list(xs))


def summarize_graph():
    print("[cuda-graph-attention-microbench]")
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    hashes = collections.defaultdict(lambda: collections.defaultdict(set))
    for variant in ("base", "fused"):
        for r in range(5):
            with open(ROOT / f"graph_{variant}_r{r}.csv") as fh:
                for row in csv.DictReader(fh):
                    visible = int(row["visible_len"])
                    data[visible][variant].append(float(row["median_us_per_layer"]))
                    hashes[visible][variant].add(row["post_fnv"])
    print("visible base_us fused_us ratio delta_us hash_equal paired_delta_range_pct")
    for visible in sorted(data):
        base = med(data[visible]["base"])
        fused = med(data[visible]["fused"])
        deltas = [
            (n / b - 1.0) * 100.0
            for n, b in zip(data[visible]["fused"], data[visible]["base"])
        ]
        print(
            f"{visible} {base:.6f} {fused:.6f} {base/fused:.3f} {base-fused:.6f} "
            f"{hashes[visible]['base'] == hashes[visible]['fused']} "
            f"{min(deltas):+.2f}..{max(deltas):+.2f}"
        )


def attn_kind(name):
    if "attention_decode_splitkv_kernel" in name:
        return "partial_or_fused"
    if "attention_splitkv_combine_kernel" in name:
        return "combine"
    if "attention_decode_kernel" in name:
        return "single"
    return None


def summarize_attrib_variant(variant, round_idx):
    rows_by_step = collections.defaultdict(list)
    with gzip.open(ROOT / f"attrib_{variant}_r{round_idx}.csv.gz", "rt") as fh:
        for row in csv.DictReader(fh):
            rows_by_step[int(row["step"])].append(row)
    result = []
    for step, rows in sorted(rows_by_step.items()):
        cats = collections.defaultdict(float)
        for row in rows:
            kind = attn_kind(row["kernel"])
            if kind:
                cats[kind] += int(row["dur_ns"]) / 1000.0
        result.append(
            {
                "kernels": len(rows),
                "total_us": sum(int(row["dur_ns"]) for row in rows) / 1000.0,
                "attention_us": sum(cats.values()),
                "partial_or_fused_us": cats["partial_or_fused"],
                "combine_us": cats["combine"],
            }
        )
    return result


def summarize_attrib():
    print("\n[ffi-eager-cupti-attribution]")
    for r in (0, 1):
        summary = {}
        for variant in ("base", "fused"):
            rows = summarize_attrib_variant(variant, r)
            summary[variant] = {
                "kernels": sorted({x["kernels"] for x in rows}),
                "total": med(x["total_us"] for x in rows),
                "attention": med(x["attention_us"] for x in rows),
                "partial": med(x["partial_or_fused_us"] for x in rows),
                "combine": med(x["combine_us"] for x in rows),
            }
            text = (ROOT / f"attrib_{variant}_r{r}.out").read_text()
            checksum = re.search(r"final_checksum,(\d+)", text).group(1)
            walls = [float(x) for x in re.findall(r"^\d+,([0-9.]+),", text, re.M)]
            summary[variant]["checksum"] = checksum
            summary[variant]["wall"] = med(walls)
            print(
                f"r{r} {variant}: kernels/step={summary[variant]['kernels']} "
                f"total={summary[variant]['total']:.3f}us attention={summary[variant]['attention']:.3f}us "
                f"partial_or_fused={summary[variant]['partial']:.3f}us "
                f"combine={summary[variant]['combine']:.3f}us checksum={checksum} "
                f"eager_wall_median={summary[variant]['wall']:.3f}ms"
            )
        total_delta = (summary["fused"]["total"] / summary["base"]["total"] - 1.0) * 100.0
        attn_delta = (
            summary["fused"]["attention"] / summary["base"]["attention"] - 1.0
        ) * 100.0
        print(
            f"r{r}: attention ratio={summary['base']['attention']/summary['fused']['attention']:.3f}x "
            f"attention_delta={attn_delta:+.2f}% total_kernel_delta={total_delta:+.2f}% "
            f"checksum_equal={summary['base']['checksum'] == summary['fused']['checksum']}"
        )


def summarize_tinybench():
    print("\n[production-tinybench-paired]")
    for name in ("short", "long"):
        rows = [json.loads(line) for line in open(ROOT / f"tinybench-{name}.jsonl")]
        rounds = sorted({x["round"] for x in rows})
        deltas = []
        print(f"{name}: prompt_tokens={sorted({x['benchmark']['prompt_tokens'] for x in rows})}")
        for r in rounds:
            base = next(x for x in rows if x["round"] == r and x["variant"] == "base")
            fused = next(x for x in rows if x["round"] == r and x["variant"] == "fused")
            bp = base["tpot_ms"]["p50"]
            fp = fused["tpot_ms"]["p50"]
            delta = (fp / bp - 1.0) * 100.0
            deltas.append(delta)
            print(f"  round{r}: base_p50={bp:.6f}ms fused_p50={fp:.6f}ms delta={delta:+.2f}%")
        print(
            f"  median_p50_delta={med(deltas):+.2f}% "
            f"range={min(deltas):+.2f}%..{max(deltas):+.2f}%"
        )


if __name__ == "__main__":
    summarize_graph()
    summarize_attrib()
    summarize_tinybench()
