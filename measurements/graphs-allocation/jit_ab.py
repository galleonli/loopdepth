"""Isolate SM120 expert JIT changes with identical graphs and unsplit KV storage."""
import argparse
import json
import os
import struct
from pathlib import Path

import pyarrow.parquet as pq

from bench import HERE, assignments, collect, service, waves, windows


def compare(a, b, mode):
    filename = f"{mode}-c1.parquet"
    left = pq.read_table(a / filename).to_pylist()
    right = pq.read_table(b / filename).to_pylist()
    key = lambda row: (row["dataset"], row["window"], row["pos"])
    mismatches = dict.fromkeys(("input_id", "top1", "top2", "logp1", "logp2"), 0)
    first = {}
    differing_rows = 0
    for x, y in zip(sorted(left, key=key), sorted(right, key=key), strict=True):
        assert key(x) == key(y) and x["depth"] == y["depth"] == 2
        changed = []
        for field in mismatches:
            if field.startswith("logp"):
                same = struct.pack("!d", x[field]) == struct.pack("!d", y[field])
            else:
                same = x[field] == y[field]
            if not same:
                changed.append(field)
                mismatches[field] += 1
        if changed:
            differing_rows += 1
            first.setdefault(f"{x['dataset']}/{x['window']}", dict(pos=x["pos"], fields=changed))
    assert len(left) == 8 * (256 if mode == "prompt" else 64)
    return dict(rows=len(left), differing_rows=differing_rows,
                column_mismatches=mismatches, first_differing_row=first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_only", type=Path, help="Unsplit overlay at 4b05c95052")
    parser.add_argument("graph_jit", type=Path, help="Unsplit overlay at b8b6c4e467")
    args = parser.parse_args()
    overlays = (("graph-only", "4b05c95052", args.graph_only.resolve()),
                ("graph-jit", "b8b6c4e467", args.graph_jit.resolve()))
    ids = windows()
    keys = list(assignments(ids))[:8]
    depths = dict.fromkeys(keys, 2)
    out = HERE / "jit-ab"
    measurements = {}
    for label, commit, overlay in overlays:
        gemm = overlay / "vllm/models/inkling2/nvidia/ops/moe_sm120.py"
        if ('do_not_specialize=["MAX_CTAS"]' in gemm.read_text()) != (label == "graph-jit"):
            raise ValueError(f"Unexpected expert kernel in {overlay}")
        os.environ["LOOPDEPTH_OVERLAY"] = str(overlay)
        run_dir = out / label
        with service(run_dir, 3, 8000, patched=True):
            waves(run_dir, ids, 8000, 2, label, True, counts=(32, 8))
            for mode in ("prompt", "decode"):
                collect(run_dir, keys, ids, depths, None, 1, mode)
        trials = {}
        for concurrency in (8, 32):
            trials[concurrency] = []
            for repeat in range(1, 4):
                path = run_dir / f"{label}-d2-c{concurrency}-r{repeat}.json"
                row = json.loads(path.read_text())
                trials[concurrency].append({k: row[k] for k in
                                            ("output_tok_s", "ttft_p95_s", "tpot_p50_s")})
        measurements[label] = dict(commit=commit, throughput=trials)
    summary = dict(windows=keys, request_depth=2, max_depth=3, variants=measurements)
    for mode in ("prompt", "decode"):
        summary[mode] = compare(out / "graph-only", out / "graph-jit", mode)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
