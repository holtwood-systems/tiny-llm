#!/usr/bin/env python3
"""Summarize down-input lane-permutation evidence archived in this directory."""
import collections
import csv
import gzip
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def med(values):
    return statistics.median(list(values))


def prototype_medians(path):
    out = {}
    bad = {}
    for row in csv.reader(open(ROOT / path)):
        if not row:
            continue
        if row[0] == "median" and row[1] in ("chain", "combo"):
            # median,chain,VARIANT,SHAPE,M=?,chain_ms,...,per_kernel_us,...
            out[(row[3], row[4], row[2])] = float(row[8])
        elif row[0] == "verify":
            # verify,VARIANT,SHAPE,M=?,bad_bits,N,max_abs_diff,D
            bad[(row[2], row[3], row[1])] = (int(row[5]), float(row[7]))
    return out, bad


def summarize_prototypes():
    print("[prototype-cold-weight-cuda-graph]")
    main, bad = prototype_medians("inputperm-pack-result.csv")
    m1, bad1 = prototype_medians("inputperm-pack-m1-result.csv")
    main.update({k: v for k, v in m1.items() if k[1] == "M=1"})
    bad.update({k: v for k, v in bad1.items() if k[1] == "M=1"})
    for shape, m in [("down", "M=1"), ("down", "M=2"), ("down", "M=4"), ("down", "M=8"),
                     ("oproj", "M=8"), ("oproj+down", "M=8")]:
        v6 = main.get((shape, m, "v6_permvec4"))
        v9 = main.get((shape, m, "v9_permvec4_inputp"))
        v10 = main.get((shape, m, "v10_pack_plus_inputp"))
        if v6 is not None and v9 is not None and v10 is not None:
            print(f"{shape} {m}: v6={v6:.3f}us v9={v9:.3f}us v10_pack={v10:.3f}us")
    v9bad = sorted({v[0] for k, v in bad.items() if k[2] == "v9_permvec4_inputp"})
    print(f"v9 bad_bits set={v9bad}\n")


def kernel_category(name):
    if "laneinput_permuted_residual" in name:
        return "down_laneinput_residual"
    if "pack_input_lane_permuted" in name:
        return "down_input_pack"
    if "permuted_residual" in name:
        return "down_residual"
    if "gateup_silu_permuted" in name:
        return "gateup_silu"
    if "attention_decode" in name:
        return "attention"
    if "smallm_fused_permuted_kernel" in name:
        return "qkv"
    if "fp16_matmul" in name:
        return "lmhead"
    if "w8a16_matmul_m1_permuted" in name or "w8a16_matmul_smallm_permuted_kernel" in name:
        return "oproj"
    return "other"


def load_attrib(prefix):
    rows = list(csv.DictReader(gzip.open(ROOT / f"{prefix}.csv.gz", "rt")))
    bystep = collections.defaultdict(list)
    for row in rows:
        bystep[int(row["step"])].append(row)
    out = []
    for _step, rr in sorted(bystep.items()):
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


def checksum(path):
    text = (ROOT / path).read_text()
    final = re.search(r"^final_checksum,(\d+)", text, re.M)
    return final.group(1) if final else None


def summarize_attrib_batch(batch):
    print(f"[ffi-cupti-b{batch}-paged-eager]")
    b = load_attrib(f"attrib-paged-b{batch}-base")
    f = load_attrib(f"attrib-paged-b{batch}-fused")
    bd = med(x["cat"]["down_residual"] for x in b)
    fd = med(x["cat"]["down_laneinput_residual"] + x["cat"]["down_input_pack"] for x in f)
    bt = med(x["total"] for x in b)
    ft = med(x["total"] for x in f)
    print(f"kernels={sorted({x['kernels'] for x in b})}->{sorted({x['kernels'] for x in f})}")
    print(
        f"down_chain={bd:.3f}us laneinput_plus_pack={fd:.3f}us "
        f"ratio={bd / fd:.3f}x saving={bd - fd:.3f}us"
    )
    print(f"total={bt:.3f}->{ft:.3f}us delta={(ft / bt - 1) * 100:.2f}%")
    for key in ("attention", "gateup_silu", "oproj", "qkv", "lmhead", "other"):
        print(
            f"{key}: {med(x['cat'][key] for x in b):.3f}us -> "
            f"{med(x['cat'][key] for x in f):.3f}us"
        )
    print(
        "counts pack/laneinput="
        f"{sorted({x['cnt']['down_input_pack'] for x in f})}/"
        f"{sorted({x['cnt']['down_laneinput_residual'] for x in f})}"
    )
    print(
        f"checksums={checksum(f'attrib-paged-b{batch}-base.out')}/"
        f"{checksum(f'attrib-paged-b{batch}-fused.out')}\n"
    )


def summarize_wall_file(path, label):
    rows = [json.loads(line) for line in open(path)]
    print(f"[{label}]")
    deltas = []
    for r in sorted({x["round"] for x in rows}):
        b = next(x for x in rows if x["round"] == r and x["variant"] == "base")["wall_ms"]["p50"]
        f = next(x for x in rows if x["round"] == r and x["variant"] == "fused")["wall_ms"]["p50"]
        d = (f / b - 1) * 100
        deltas.append(d)
        print(f" round{r}: base={b:.6f}ms fused={f:.6f}ms delta={d:.2f}%")
    print(f" median_delta={med(deltas):.2f}% range={min(deltas):.2f}..{max(deltas):.2f}%")
    print(
        f" checksums={sorted({x['final_checksum'] for x in rows})} "
        f"batch={sorted({x['batch_size'] for x in rows})}\n"
    )


def summarize_walls():
    summarize_wall_file(ROOT / "paged-batch-wall.jsonl", "ffi-paged-b8-production-graph-wall")
    for batch in (2, 4):
        path = ROOT / f"paged-batch-wall-b{batch}.jsonl"
        if path.exists():
            summarize_wall_file(path, f"ffi-paged-b{batch}-production-graph-wall")


def summarize_tinybench():
    print("[production-tinybench-b1-paired]")
    for name in ("short", "long"):
        path = ROOT / f"tinybench-{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in open(path)]
        deltas = []
        for r in sorted({x["round"] for x in rows}):
            b = next(x for x in rows if x["round"] == r and x["variant"] == "base")["tpot_ms"]["p50"]
            f = next(x for x in rows if x["round"] == r and x["variant"] == "fused")["tpot_ms"]["p50"]
            d = (f / b - 1) * 100
            deltas.append(d)
            print(f" {name} round{r}: base={b:.6f}ms fused={f:.6f}ms delta={d:.2f}%")
        print(
            f" {name}: median_delta={med(deltas):.2f}% "
            f"prompt_tokens={sorted({x['benchmark']['prompt_tokens'] for x in rows})}"
        )
    print()


def main():
    summarize_prototypes()
    for batch in (2, 4, 8):
        summarize_attrib_batch(batch)
    summarize_walls()
    summarize_tinybench()


if __name__ == "__main__":
    main()
