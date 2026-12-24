#!/usr/bin/env python3
"""Paired paged batch-decode wall runner for lane-permuted input evidence.

Alternates base/fused process order by round to reduce slow clock/thermal drift bias.
Each child process uses FFI strategy 1 paged KV with the default CUDA Graph decode path.
Writes one JSON object per process to the output JSONL.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


def run_one(binary: str, model: str, batch_size: int, steps: int, prompt_len: int):
    cmd = [binary, model, str(batch_size), str(steps), str(prompt_len)]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {cmd}\nstderr={proc.stderr[-2000:]}")
    walls = []
    step_checksums = []
    final_checksum = None
    for line in proc.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) == 3 and parts[0].isdigit():
            walls.append(float(parts[1]))
            step_checksums.append(parts[2])
        elif len(parts) == 2 and parts[0] == "final_checksum":
            final_checksum = parts[1]
    if len(walls) != steps or final_checksum is None:
        raise RuntimeError(
            f"expected {steps} step rows and final checksum, got {len(walls)}/{final_checksum}: "
            f"{proc.stdout[-1000:]}"
        )
    return {
        "batch_size": batch_size,
        "steps": steps,
        "wall_ms": {
            "min": min(walls),
            "p50": statistics.median(walls),
            "mean": statistics.mean(walls),
            "max": max(walls),
        },
        "step_checksum_unique": len(set(step_checksums)),
        "final_checksum": final_checksum,
        "process_wall_s": elapsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--fused", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--prompt-len", type=int, default=448)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for round_idx in range(args.rounds):
            order = ["base", "fused"] if round_idx % 2 == 0 else ["fused", "base"]
            for variant in order:
                binary = args.base if variant == "base" else args.fused
                rec = run_one(binary, args.model, args.batch_size, args.steps, args.prompt_len)
                rec["round"] = round_idx
                rec["variant"] = variant
                rec["round_order"] = ",".join(order)
                rec["model"] = args.model
                rec["prompt_len"] = args.prompt_len
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
