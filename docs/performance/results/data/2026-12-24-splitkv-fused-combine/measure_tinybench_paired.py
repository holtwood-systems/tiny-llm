#!/usr/bin/env python3
"""Paired tiny_llm_bench runner for contiguous-KV epilogue fusion evidence.

Alternates base/fused process order by round to reduce slow clock/thermal drift bias.
Writes one JSON object per process to the output JSONL, adding round/variant/order fields.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_one(binary: str, model: str, prompt: str, max_tokens: int, warmup: int, iters: int):
    cmd = [
        binary,
        model,
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--json",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {cmd}\nstderr={proc.stderr[-2000:]}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"expected one JSON line, got {len(lines)}: {proc.stdout[-1000:]}")
    rec = json.loads(lines[0])
    rec["process_wall_s"] = elapsed
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--fused", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--prompt", default="你好")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for round_idx in range(args.rounds):
            order = ["base", "fused"] if round_idx % 2 == 0 else ["fused", "base"]
            for variant in order:
                binary = args.base if variant == "base" else args.fused
                rec = run_one(binary, args.model, args.prompt, args.max_tokens, args.warmup, args.iters)
                rec["round"] = round_idx
                rec["variant"] = variant
                rec["round_order"] = ",".join(order)
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
