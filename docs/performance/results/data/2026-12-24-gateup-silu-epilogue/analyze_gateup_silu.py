#!/usr/bin/env python3
"""Summarize gate/up+SiLU epilogue evidence archived in this directory."""
import csv
import gzip
import json
import re
import statistics
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def med(values):
    return statistics.median(list(values))


def kernel_category(name):
    if "gateup_silu_permuted" in name:
        return "gateup_silu"
    if "silu_mul_inplace" in name:
        return "silu"
    if "fused_permuted_kernelILi1ELi2" in name or "fused_permuted_kernelILi8ELi2" in name:
        return "gateup_proj"
    if "attention_decode" in name:
        return "attention"
    if "permuted_residual" in name:
        return "down_residual"
    if "fused_permuted_kernelILi1ELi3" in name or "fused_permuted_kernelILi8ELi3" in name:
        return "qkv"
    if "fp16_matmul" in name:
        return "lmhead"
    if "w8a16_matmul_m1_permuted" in name or "w8a16_matmul_smallm_permuted" in name:
        return "oproj"
    return "other"


def load_attrib(prefix):
    rows = list(csv.DictReader(gzip.open(ROOT / f"{prefix}.csv.gz", "rt")))
    bystep = collections.defaultdict(list)
    for row in rows:
        bystep[int(row["step"])].append(row)
    out = []
    for step, rr in sorted(bystep.items()):
        cat = collections.Counter()
        cnt = collections.Counter()
        for row in rr:
            key = kernel_category(row["kernel"])
            cat[key] += int(row["dur_ns"]) / 1000.0
            cnt[key] += 1
        out.append({
            "kernels": len(rr),
            "cat": cat,
            "cnt": cnt,
            "total": sum(int(row["dur_ns"]) for row in rr) / 1000.0,
        })
    return out


def checksums(path):
    text = (ROOT / path).read_text()
    final = re.search(r"^final_checksum,(\d+)", text, re.M)
    stepchk = re.findall(r"^\d+,[0-9.]+,\d+,(\d+),", text, re.M)
    walls = [float(x) for x in re.findall(r"^\d+,([0-9.]+),\d+,\d+,", text, re.M)]
    return final.group(1) if final else None, len(set(stepchk)), med(walls) if walls else None


def summarize_attrib_pair(base, fused):
    b = load_attrib(base)
    f = load_attrib(fused)
    chain = med(x["cat"]["gateup_proj"] + x["cat"]["silu"] for x in b)
    fu = med(x["cat"]["gateup_silu"] for x in f)
    bt = med(x["total"] for x in b)
    ft = med(x["total"] for x in f)
    return {
        "base": b,
        "fused": f,
        "chain": chain,
        "fused_time": fu,
        "ratio": chain / fu,
        "delta": fu - chain,
        "base_total": bt,
        "fused_total": ft,
        "total_delta_pct": (ft / bt - 1) * 100,
        "total_delta_us": ft - bt,
    }


def print_attrib_summary(label, base, fused, checksum_base=None, checksum_fused=None):
    s = summarize_attrib_pair(base, fused)
    b = s["base"]
    f = s["fused"]
    print(f"[{label}]")
    print(
        f"kernels base/fused={sorted({x['kernels'] for x in b})}/{sorted({x['kernels'] for x in f})} "
        f"chain={s['chain']:.3f}us fused={s['fused_time']:.3f}us "
        f"ratio={s['ratio']:.3f}x delta={s['delta']:.3f}us"
    )
    print(
        f"total base/fused={s['base_total']:.3f}/{s['fused_total']:.3f}us "
        f"delta={s['total_delta_us']:.3f}us ({s['total_delta_pct']:.2f}%)"
    )
    print(
        "counts base gateup_proj/silu="
        f"{sorted({x['cnt']['gateup_proj'] for x in b})}/{sorted({x['cnt']['silu'] for x in b})}; "
        "fused gateup_silu="
        f"{sorted({x['cnt']['gateup_silu'] for x in f})}"
    )
    for key in ("attention", "down_residual", "oproj", "qkv", "lmhead"):
        print(
            f"{key}: base={med(x['cat'][key] for x in b):.3f}us "
            f"fused={med(x['cat'][key] for x in f):.3f}us"
        )
    if checksum_base is not None and checksum_fused is not None:
        print(
            f"checksums base/fused={checksums(checksum_base)[0]}/"
            f"{checksums(checksum_fused)[0]}"
        )
    print()
    return s


def summarize_b1():
    print("[ffi-cupti-b1-contiguous]")
    rounds = []
    for r in (0, 1):
        s = summarize_attrib_pair(f"attrib_final_base_r{r}", f"attrib_final_fused_r{r}")
        rounds.append(s)
        print(
            f"round{r}: kernels={sorted({x['kernels'] for x in s['base']})} -> "
            f"{sorted({x['kernels'] for x in s['fused']})}; chain={s['chain']:.3f}us "
            f"fused={s['fused_time']:.3f}us ratio={s['ratio']:.3f}x "
            f"delta={s['delta']:.3f}us total_delta={s['total_delta_pct']:.2f}%"
        )
    for variant in ("base", "fused"):
        vals = [checksums(f"attrib_final_{variant}_r{r}.out") for r in (0, 1)]
        print(
            f"{variant}: final_checksums={[x[0] for x in vals]} "
            f"step_checksum_unique={[x[1] for x in vals]}"
        )
    print(
        "rounds median: chain="
        f"{med(s['chain'] for s in rounds):.3f}us fused={med(s['fused_time'] for s in rounds):.3f}us "
        f"total_delta={med(s['total_delta_pct'] for s in rounds):.2f}%\n"
    )


def summarize_paged_b8():
    print_attrib_summary(
        "ffi-cupti-b8-paged-eager",
        "attrib_paged_b8_base_r0",
        "attrib_paged_b8_fused_r0",
        "attrib_paged_b8_base_r0.out",
        "attrib_paged_b8_fused_r0.out",
    )


def summarize_paged_wall():
    path = ROOT / "paged-batch-wall.jsonl"
    if not path.exists():
        return
    print("[ffi-paged-b8-production-graph-wall]")
    rows = [json.loads(line) for line in open(path)]
    deltas = []
    for r in sorted({x["round"] for x in rows}):
        b = next(x for x in rows if x["round"] == r and x["variant"] == "base")
        f = next(x for x in rows if x["round"] == r and x["variant"] == "fused")
        bw = b["wall_ms"]["p50"]
        fw = f["wall_ms"]["p50"]
        d = (fw / bw - 1) * 100
        deltas.append(d)
        print(f" round{r}: base={bw:.5f}ms fused={fw:.5f}ms delta={d:.2f}%")
    print(f" median_delta={med(deltas):.2f}% range={min(deltas):.2f}..{max(deltas):.2f}%")
    print(
        " checksums="
        f"{sorted({x['final_checksum'] for x in rows})} "
        f"batch={sorted({x['batch_size'] for x in rows})} steps={sorted({x['steps'] for x in rows})}\n"
    )


def summarize_graph():
    print("[cuda-graph-segment-production-shape-m1]")
    rows = list(csv.DictReader(open(ROOT / "graph_segment_dual.csv")))
    data = [(float(r["chain_ms"]), float(r["fused_ms"])) for r in rows if r["round"] != "median"]
    cm = med(x[0] for x in data)
    fm = med(x[1] for x in data)
    print(f"24-layer chain={cm:.5f}ms fused={fm:.5f}ms ratio={cm / fm:.3f}x saving={(cm - fm) * 1000:.2f}us\n")


def summarize_variants():
    print("[prototype-variant-selection]")
    first = list(csv.reader(open(ROOT / "graph_variants.csv")))
    numeric = [r for r in first[1:] if r[0] != "medians"]
    cols = list(zip(*[[float(x) for x in r[1:]] for r in numeric]))
    print(
        "m1 initial: chain={:.5f}ms paired4={:.5f}ms dual={:.5f}ms pair1={:.5f}ms".format(
            *(med(c) for c in cols)
        )
    )
    for m in (1, 2, 4, 8):
        lines = (ROOT / f"graph_variants_m{m}.csv").read_text().strip().splitlines()
        numeric = [ln.split(",") for ln in lines[1:] if not ln.startswith(f"M{m} medians")]
        cols = list(zip(*[[float(x) for x in r[1:]] for r in numeric]))
        print("m{}: chain={:.5f}ms paired4={:.5f}ms dual={:.5f}ms".format(m, *(med(c) for c in cols)))
    print()


def summarize_tinybench():
    print("[production-tinybench-paired]")
    for name in ("short", "long"):
        rows = [json.loads(line) for line in open(ROOT / f"tinybench-{name}.jsonl")]
        print(f"{name}: prompt_tokens={sorted({x['benchmark']['prompt_tokens'] for x in rows})}")
        deltas = []
        for r in sorted({x["round"] for x in rows}):
            b = next(x for x in rows if x["round"] == r and x["variant"] == "base")["tpot_ms"]["p50"]
            f = next(x for x in rows if x["round"] == r and x["variant"] == "fused")["tpot_ms"]["p50"]
            d = (f / b - 1) * 100
            deltas.append(d)
            print(f" round{r}: base={b:.5f}ms fused={f:.5f}ms delta={d:.2f}%")
        print(f" median_delta={med(deltas):.2f}% range={min(deltas):.2f}..{max(deltas):.2f}%")
    print()


def main():
    summarize_b1()
    summarize_paged_b8()
    summarize_paged_wall()
    summarize_graph()
    summarize_variants()
    summarize_tinybench()


if __name__ == "__main__":
    main()
