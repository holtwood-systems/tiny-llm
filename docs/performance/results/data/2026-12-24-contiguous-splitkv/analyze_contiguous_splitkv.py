#!/usr/bin/env python3
"""Summarize continuous-KV split-KV correctness/performance evidence.

Inputs are the raw artifacts in this directory. The script intentionally
separates three evidence layers:
  1. CUDA Graph attention-shape microbenchmark;
  2. FFI eager CUPTI kernel attribution;
  3. production tiny_llm_bench paired TPOT.
"""
import csv
import gzip
import json
import re
import statistics
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def med(xs):
    return statistics.median(list(xs))


def load_kernel_rows(name):
    rows = list(csv.DictReader(gzip.open(ROOT / name, "rt")))
    bystep = collections.defaultdict(list)
    for row in rows:
        bystep[int(row["step"])].append(row)
    return bystep


def attn_kind(name):
    if "attention_decode_splitkv_kernel" in name:
        return "partial"
    if "attention_splitkv_combine_kernel" in name:
        return "combine"
    if "attention_decode_kernel" in name:
        return "single"
    return None


def summarize_ffi(variant, round_idx):
    bystep = load_kernel_rows(f"contig_{variant}_r{round_idx}.csv.gz")
    out = {}
    for step, rows in sorted(bystep.items()):
        cats = collections.defaultdict(float)
        for row in rows:
            kind = attn_kind(row["kernel"])
            if kind:
                cats[kind] += int(row["dur_ns"]) / 1000.0
        out[step] = {
            "kernels": len(rows),
            "total_us": sum(int(row["dur_ns"]) for row in rows) / 1000.0,
            "attention_us": sum(cats.values()),
            **cats,
        }
    return out


def analyze_ffi():
    print("[ffi-cupti-attribution]")
    summaries = {}
    for variant in ("single", "split8"):
        for r in (0, 1):
            s = summarize_ffi(variant, r)
            summaries[(variant, r)] = s
            print(
                f"{variant}_r{r}: kernels_per_step={sorted({x['kernels'] for x in s.values()})} "
                f"median_total_kernel_us={med(x['total_us'] for x in s.values()):.3f} "
                f"median_attention_kernel_us={med(x['attention_us'] for x in s.values()):.3f}"
            )
            if variant == "split8":
                print(
                    f"  split8_breakdown_us: partial={med(x['partial'] for x in s.values()):.3f} "
                    f"combine={med(x['combine'] for x in s.values()):.3f}"
                )
    for r in (0, 1):
        a = med(x["attention_us"] for x in summaries[("single", r)].values())
        b = med(x["attention_us"] for x in summaries[("split8", r)].values())
        ta = med(x["total_us"] for x in summaries[("single", r)].values())
        tb = med(x["total_us"] for x in summaries[("split8", r)].values())
        print(
            f"round{r}: attention {a:.3f}->{b:.3f} us/step ratio={a/b:.3f}x; "
            f"total_kernel {ta:.3f}->{tb:.3f} us/step delta={(tb-ta):.3f} "
            f"({(tb/ta-1)*100:+.2f}%)"
        )

    checksums = {}
    walls = {}
    for variant in ("single", "split8"):
        checksums[variant] = []
        walls[variant] = []
        for r in (0, 1):
            text = (ROOT / f"attrib_{variant}_r{r}.out").read_text()
            m = re.search(r"final_checksum,(\d+)", text)
            checksums[variant].append(m.group(1) if m else "missing")
            step_walls = [float(x) for x in re.findall(r"^\d+,([0-9.]+),\d+,", text, re.M)]
            walls[variant].append(med(step_walls))
    print(f"final_checksums: single={checksums['single']} split8={checksums['split8']}")
    print(
        "eager_wall_median_ms (CUPTI tracing active, diagnostic only): "
        + "; ".join(
            f"{v}_r{r}={walls[v][r]:.3f}" for v in ("single", "split8") for r in (0, 1)
        )
    )


def analyze_graph_microbench():
    print("\n[cuda-graph-attention-microbench]")
    rows = list(csv.DictReader(open(ROOT / "contig_attention_graph_layers.csv")))
    byvisible = collections.defaultdict(dict)
    for row in rows:
        byvisible[int(row["visible_len"])][int(row["variant"])] = row
    print("visible,single_us,split4_us,split8_us,split16_us,ratio8,ratio16,max_bad_bits8")
    for visible in sorted(byvisible):
        x = byvisible[visible]
        single = float(x[0]["median_us_per_layer"])
        vals = {sp: float(x[sp]["median_us_per_layer"]) for sp in (4, 8, 16)}
        print(
            f"{visible},{single:.3f},{vals[4]:.3f},{vals[8]:.3f},{vals[16]:.3f},"
            f"{single/vals[8]:.3f},{single/vals[16]:.3f},{x[8]['bad_bits']}"
        )


def analyze_tinybench_file(name):
    rows = [json.loads(line) for line in open(ROOT / name)]
    rounds = sorted({x["round"] for x in rows})
    deltas = []
    lines = []
    for r in rounds:
        base = next(x for x in rows if x["round"] == r and x["variant"] == "base")
        fused = next(x for x in rows if x["round"] == r and x["variant"] == "fused")
        bp = base["tpot_ms"]["p50"]
        fp = fused["tpot_ms"]["p50"]
        d = (fp / bp - 1.0) * 100.0
        deltas.append(d)
        lines.append(
            f"round{r}: base_p50={bp:.6f}ms split8_p50={fp:.6f}ms delta={d:+.2f}% "
            f"base_mean={base['tpot_ms']['mean']:.6f} split8_mean={fused['tpot_ms']['mean']:.6f}"
        )
    prompt_tokens = sorted({x["benchmark"]["prompt_tokens"] for x in rows})
    return prompt_tokens, lines, deltas


def analyze_tinybench():
    print("\n[production-tinybench-paired]")
    for label, name in (("short", "tinybench-short.jsonl"), ("long", "tinybench-long.jsonl")):
        prompt_tokens, lines, deltas = analyze_tinybench_file(name)
        print(f"{label}: prompt_tokens={prompt_tokens} max_tokens=64 rounds={len(deltas)}")
        for line in lines:
            print("  " + line)
        print(
            f"  median_p50_delta={med(deltas):+.2f}% range={min(deltas):+.2f}%..{max(deltas):+.2f}%"
        )

    for workload in ("short", "long"):
        sweep = ROOT / f"tinybench-split-sweep-{workload}.jsonl"
        if sweep.exists():
            rows = [json.loads(line) for line in open(sweep)]
            print(f"{workload} split sweep (same split8 binary, env override):")
            for sp in (1, 4, 8, 16):
                xs = [x for x in rows if x["split"] == sp]
                if xs:
                    print(
                        f"  split{sp}: p50={[round(x['tpot_ms']['p50'], 6) for x in xs]} "
                        f"mean_of_means={statistics.mean(x['tpot_ms']['mean'] for x in xs):.6f}"
                    )


def main():
    analyze_graph_microbench()
    analyze_ffi()
    analyze_tinybench()


if __name__ == "__main__":
    main()
