"""Generate the stage tables directly from per-position, per-request, and per-step records."""

import csv
import json
import statistics
import struct
from collections import Counter
import sys
from pathlib import Path
from math import ceil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_io import read

ROOT = Path(__file__).resolve().parents[2] / "records" / "stage7b"

TABLE_DIR = Path(__file__).resolve().parents[2] / "tables" / "stage7b"
table_number = 1


def table(header, rows, output=None):
    global table_number
    table_number += 1
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    paths = [TABLE_DIR / f"table-{table_number:02}.csv"]
    if output is not None:
        paths.append(output)
    for path in paths:
        with path.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


def quant(vals, p=0.5):
    if not vals:
        return "—"
    vals.sort()
    i = (len(vals) - 1) * p
    lo = int(i)
    hi = ceil(i)
    return round(vals[lo] + (i - lo) * (vals[hi] - vals[lo]), 3)


def written(p):
    return list(sorted((x for x in p.iterdir() if x.is_dir() and x.name[:2].isdigit())))


def step_times(path):
    rows = sorted(read(path), key=lambda x: int(x["end_ns"]))
    times = []
    prev = 0
    for x in rows:
        start, end = (int(x["start_ns"]), int(x["end_ns"]))
        ms = (end - max(start, prev)) / 1000000.0
        assert ms >= 0
        times.append((x, ms))
        prev = end
    return times


def matrix(items, cols, out):
    values = []
    for i, a in enumerate(items):
        row = []
        for b in items:
            if a is None or b is None:
                row.append("—")
                continue
            if a.keys() != b.keys():
                raise ValueError("Different paired positions")
            row.append(sum((a[k] != b[k] for k in a)))
        values.append([cols[i], *row])
    table(["launch", *cols], values, out)


def part1(p):
    paths = written(p)
    assert len(paths) == 11
    labels = [x.name[:2] for x in paths]
    cols = [[], []]
    comp = []
    for path in paths:
        s = json.loads((path / "status.json").read_text())
        pp = []
        if not s["error"]:
            for n, phase in enumerate(("prompt", "decode")):
                rows = read(path / "serial" / f"{phase}-c1.csv")
                assert len(rows) == (2048 if n == 0 else 512)
                vals = {
                    (r["dataset"], int(r["window"]), int(r["pos"])): struct.pack(
                        ">dd", float(r["logp1"]), float(r["logp2"])
                    )
                    if n == 0
                    else int(r["generated_token"])
                    for r in rows
                }
                cols[n].append(vals)
            pp = [
                ms
                for x, ms in step_times(path / "serial/prompt-steps.csv")
                if int(x["prefill_tokens"]) == 256 and int(x["step_requests"]) == 1
            ]
            assert len(pp) == 8
        else:
            for col in cols:
                col.append(None)
        artifact_sizes = s["collected_bytes"]
        compile_off = s["compilation_disabled"]
        dirs = s["directories"]
        comp.append(
            [
                path.name[:2],
                s["name"],
                s["overlay"] or "stock",
                s["batch_invariant"],
                ", ".join(dirs) or ("none, mode NONE" if compile_off else "—"),
                s["compile_seconds"]
                if s["compile_seconds"] is not None
                else 0
                if compile_off
                else "—",
                sum(artifact_sizes) if artifact_sizes else 0 if compile_off else "—",
                s["artifact_bytes"],
                len(pp),
                quant(pp),
            ]
        )
    matrix(cols[0], labels, p / "prompt-matrix.csv")
    matrix(cols[1], labels, p / "decode-matrix.csv")
    table(
        [
            "index",
            "launch",
            "engine directory",
            "batch-invariant mode",
            "compile cache subdirectory",
            "compile s",
            "compiled bytes",
            "cache file bytes",
            "prefill steps",
            "prefill P50 ms",
        ],
        comp,
        p / "compile.csv",
    )


def part2(p):
    main = []
    hist = []
    long = []
    for path in written(p):
        req = read(path / "measure/requests.csv")
        assert len(req) == 480
        summary = read(path / "measure/summary.csv")[0]
        times = step_times(path / "measure/steps.csv")
        pure = [
            ms
            for x, ms in times
            if int(x["prefill_tokens"]) == 0 and int(x["decode_requests"]) == 32
        ]
        pf = [ms for x, ms in times if int(x["prefill_tokens"]) > 0]
        small = [
            ms
            for x, ms in times
            if 0 < int(x["prefill_tokens"]) <= 256
            and int(x["step_requests"]) == 1
            and (int(x["decode_requests"]) == 0)
        ]
        lats = []
        for depth in range(1, 6):
            group = [
                r
                for r in req
                if int(r["assigned_depth"]) == depth and r["ok"] == "True"
            ]
            ttft = [float(r["ttft_s"]) * 1000 for r in group]
            gaps = []
            for row in group:
                offsets = json.loads(row["token_offsets_s"])
                gaps.extend(((b - a) * 1000 for a, b in zip(offsets, offsets[1:])))
            vals = [quant(ttft), quant(ttft, 0.95), quant(gaps), quant(gaps, 0.95)]
            long.append([path.name, depth, len(group), *vals])
            lats.append(" / ".join(map(str, vals)))
        main.append(
            [
                path.name,
                summary["completed"],
                summary["errors"],
                round(float(summary["output_tps"]), 2),
                quant(pure),
                len(pf),
                round(sum(pf) / sum((ms for _, ms in times)) * 100, 3),
                len(small),
                quant(small),
                *lats,
            ]
        )
        if path.name.endswith("merged"):
            counts = Counter(
                (
                    sum((int(x[f"decode_d{i}"]) > 0 for i in range(1, 6)))
                    for x, _ in times
                    if int(x["prefill_tokens"]) == 0 and int(x["decode_requests"]) > 0
                )
            )
            hist.append(
                [path.name, *[counts[i] for i in range(1, 6)], sum(counts.values())]
            )
    assert len(main) == 6
    table(
        [
            "launch",
            "completed",
            "errors",
            "output tok/s",
            "pure decode P50 ms at 32 requests",
            "steps with prefill",
            "time in prefill steps %",
            "small prefill steps",
            "small prefill P50 ms",
            *[f"label {i} latency ms" for i in range(1, 6)],
        ],
        main,
        p / "azure-runs.csv",
    )
    with (p / "latency-by-depth.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "run",
                "label",
                "completed",
                "ttft_p50_ms",
                "ttft_p95_ms",
                "itl_p50_ms",
                "itl_p95_ms",
            ]
        )
        w.writerows(long)
    table(
        ["merged launch", "1 depth", "2 depths", "3 depths", "4 depths", "5 depths", "total pure decode steps"],
        hist,
        p / "merged-steps.csv",
    )


def part3(p):
    grouped = {"stock": [], "clean": []}
    out = []
    for path in written(p):
        which = path.name.split("-", 1)[1]
        rates = []
        dur = []
        for n in range(1, 4):
            s = read(path / f"r{n}/summary.csv")[0]
            assert int(s["completed"]) == 512 and int(s["errors"]) == 0
            rates.append(float(s["output_tps"]))
            dur.extend(
                (
                    ms
                    for x, ms in step_times(path / f"r{n}/steps.csv")
                    if int(x["prefill_tokens"]) == 0 and int(x["decode_requests"]) == 32
                )
            )
        grouped[which].extend(rates)
        out.append([path.name, *[round(x, 2) for x in rates], len(dur), quant(dur)])
    assert all((len(v) == 9 for v in grouped.values()))
    table(
        ["launch", "run 1 output tok/s", "run 2", "run 3", "selected pure decode steps", "pure decode P50 ms"],
        out,
        p / "qwen-runs.csv",
    )
    m = {k: statistics.median(v) for k, v in grouped.items()}
    table(
        ["stock median of nine runs tok/s", "this branch median of nine runs tok/s", "this branch / stock"],
        [
            [
                round(m["stock"], 2),
                round(m["clean"], 2),
                round(m["clean"] / m["stock"], 6),
            ]
        ],
        p / "ratio.csv",
    )


if __name__ == "__main__":
    part1(ROOT / "part1")
    part2(ROOT / "part2")
    part3(ROOT / "part3")
