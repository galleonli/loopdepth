"""Build stage 8 tables from the saved CSV, benchmark JSON and kernel profiles."""

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_io import read

ROOT = Path(__file__).resolve().parents[2] / "records" / "stage8"

TABLE_DIR = Path(__file__).resolve().parents[2] / "tables" / "stage8"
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


def load(p):
    return json.loads(p.read_text())


def quant(a, p=0.5):
    if not a:
        return "—"
    a = sorted(a)
    x = (len(a) - 1) * p
    lo = int(x)
    return round(a[lo] + (a[min(lo + 1, len(a) - 1)] - a[lo]) * (x - lo), 3)


def lats(rows):
    tt = [float(r["ttft_s"]) * 1000 for r in rows]
    g = []
    for r in rows:
        offsets = json.loads(r["token_offsets_s"])
        g.extend(((b - a) * 1000 for a, b in zip(offsets, offsets[1:])))
    return [quant(tt), quant(tt, 0.95), quant(g), quant(g, 0.95)]


def runs(root):
    return [p for p in sorted(root.glob("[0-9][0-9]-*")) if (p / "complete").exists()]


def overlap(path):
    prev = 0
    for r in sorted(read(path), key=lambda r: int(r["end_ns"])):
        start, end = (int(r["start_ns"]), int(r["end_ns"]))
        yield (r, (end - max(start, prev)) / 1000000.0)
        prev = end


def part1(p):
    rows = []
    labels = []
    probes = []
    long = []
    for out in runs(p):
        req = read(out / "measure/requests.csv")
        assert len(req) == 480
        ok = [r for r in req if r["ok"] == "True"]
        summary = read(out / "measure/summary.csv")[0]
        ready = load(out / "service/ready.json")
        steps = list(overlap(out / "measure/steps.csv"))
        pure = [
            (r, t)
            for r, t in steps
            if int(r["prefill_tokens"]) == 0 and int(r["decode_requests"]) > 0
        ]
        pct = sum((t for r, t in steps if int(r["prefill_tokens"]) > 0)) / sum(
            (t for _, t in steps)
        )
        rows.append(
            [
                out.name,
                round(ready["launch_to_ready_s"], 3),
                ready["ready_gpu_mib"],
                len(ok),
                len(req) - len(ok),
                round(float(summary["output_tps"]), 2),
                *lats(ok),
                round(float(summary["kv_peak"]) * 100, 3),
                len(pure),
                sum((r["cuda_graph"] == "True" for r, _ in pure)),
                quant([int(r["decode_requests"]) for r, _ in pure]),
                quant([t for _, t in pure]),
                round(100 * pct, 3),
            ]
        )
        groups = []
        for depth in range(1, 6):
            subset = [r for r in ok if int(r["assigned_depth"]) == depth]
            v = lats(subset)
            long.append([out.name, depth, len(subset), *v])
            groups.append(" / ".join(map(str, v)))
        labels.append([out.name, *groups])
        for s in sorted(
            out.glob("probes/*/summary.csv"),
            key=lambda s: tuple(map(int, s.parent.name[1:].split("-d"))),
        ):
            a = read(s)[0]

            def arrival(which, index):
                if a[which + "_in_transition"] != "True":
                    return a[which + "_mib"]
                req = read(s.parent / "request.csv")[0]
                t = round(json.loads(req["token_arrival_s"])[index] * 1000000000.0)
                events = read(s.parent / "allocator.csv")
                for i, e in enumerate(events):
                    b, end = (int(e["begin_ns"]), int(e["end_ns"]))
                    if b <= t < end:
                        scale = int(a["block_bytes"]) / 2**20
                        previous = int(events[i - 1]["used_blocks"]) * scale
                        after = int(e["used_blocks"]) * scale
                        return f"{previous:g} → {after:g} ({(end - b) / 1000:g} µs)"
                raise ValueError(f"Missing allocator event at {t}")

            probes.append(
                [
                    out.name,
                    a["input_length"],
                    a["depth"],
                    a["block_bytes"],
                    a["peak_mib"],
                    arrival("first", 0),
                    arrival("last", -1),
                    int(a["sampled_peak_blocks"]) * int(a["block_bytes"]) / 2**20,
                ]
            )
    assert len(rows) == 14 and len(probes) == 36
    table(
        [
            "launch",
            "ready s",
            "GPU memory MiB",
            "completed",
            "errors",
            "output tok/s",
            "first token P50 ms",
            "first token P95 ms",
            "inter-token P50 ms",
            "inter-token P95 ms",
            "KV peak %",
            "pure decode steps",
            "of which graph steps",
            "requests P50",
            "step time P50 ms",
            "time in prefill steps %",
        ],
        rows,
        p / "ablation.csv",
    )
    table(["launch", *[f"pass label {i}" for i in range(1, 6)]], labels, p / "labels.csv")
    with (p / "latencies-long.csv").open("w", newline="") as f:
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
    attempts = []
    for attempt in sorted((p / "attempts").glob("03-c1*")):
        ready = load(attempt / "service/ready.json")
        summary = attempt / "measure/summary.csv"
        if summary.exists():
            rec = read(summary)[0]
            attempts.append(
                [
                    attempt.name,
                    round(ready["launch_to_ready_s"], 3),
                    ready["ready_gpu_mib"],
                    rec["success"],
                    rec["errors"],
                    round(float(rec["output_tps"]), 2),
                    "1a finished, stopped while reading the physical block size",
                ]
            )
        else:
            attempts.append(
                [
                    attempt.name,
                    round(ready["launch_to_ready_s"], 3),
                    ready["ready_gpu_mib"],
                    0,
                    0,
                    "—",
                    "stopped before the first inference request, while the client read the block size",
                ]
            )
    table(
        [
            "extra launches",
            "ready s",
            "GPU memory MiB",
            "completed requests",
            "request errors",
            "output tok/s",
            "stop position",
        ],
        attempts,
        p / "attempts.csv",
    )
    table(
        [
            "launch",
            "input tokens",
            "label",
            "bytes per block",
            "peak MiB",
            "first token MiB",
            "last token MiB",
            "peak MiB, 0.1 s samples",
        ],
        probes,
        p / "probe-usage.csv",
    )


def part2(p):
    rows = []
    for out in runs(p):
        req = read(out / "measure/requests.csv")
        ok = [r for r in req if r["ok"] == "True"]
        first = [r for r in ok if r["turn"] == "1"]
        second = [r for r in ok if r["turn"] == "2"]
        groups = []
        for same in (True, False):
            subset = [
                r for r in second if (r["source_depth"] == r["target_depth"]) == same
            ]
            hits = [int(r["cached_tokens"]) for r in subset]
            l = [float(r["ttft_s"]) * 1000 for r in subset]
            groups.extend(
                [
                    len(subset),
                    sum((x > 0 for x in hits)),
                    sum(hits),
                    quant(l),
                    quant(l, 0.95),
                ]
            )
        rows.append(
            [
                out.name,
                len(read(out / "warm/attempts.csv")),
                len(ok),
                len(req) - len(ok),
                quant([float(r["ttft_s"]) * 1000 for r in first]),
                *groups,
            ]
        )
    assert len(rows) == 8
    table(
        [
            "launch",
            "warm-up runs",
            "completed requests",
            "failed requests",
            "first-turn first-token P50 ms",
            *[
                f"{name} {col}"
                for name in ("same label", "different label")
                for col in (
                    "requests",
                    "requests with hits",
                    "hit tokens",
                    "first token P50 ms",
                    "P95 ms",
                )
            ],
        ],
        rows,
        p / "dialogue.csv",
    )


def part3(p):
    rows = []
    allkernels = {}
    for d in (2, 5):
        out = p / f"d{d}"
        if not (out / "output.json").exists():
            continue
        for r in load(out / "output.json"):
            name = r["case"]
            lat = r["ranks"][0]["latency_us"]
            samples = lat["samples_us"]
            k = load(out / "profiles" / f"{name}.rank0.kernels.json")
            grouped = [
                statistics.median(samples[i : i + 20])
                for i in range(0, len(samples), 20)
            ]
            rows.append(
                [
                    d,
                    name,
                    round(r["median_us"], 3),
                    min(samples),
                    max(samples),
                    round(min(grouped), 3),
                    round(max(grouped), 3),
                    k["span_us"],
                    k["busy_us"],
                    k["pre_forward_us"],
                    sum((x["calls"] for x in k["kernels"])),
                ]
            )
            allkernels[d, name] = {x["name"]: x for x in k["kernels"]}
    table(
        [
            "passes",
            "batch",
            "median_us",
            "min single µs",
            "max single µs",
            "min group median µs",
            "max group median µs",
            "span_us",
            "busy_us",
            "pre_forward_us",
            "calls",
        ],
        rows,
        p / "forward.csv",
    )
    for n in (1, 3, 8, 32):
        name = f"n{n}"
        if (2, name) not in allkernels or (5, name) not in allkernels:
            continue
        a, b = (allkernels[2, name], allkernels[5, name])
        diff = []
        for key in sorted(a.keys() | b.keys()):
            x = a.get(key, {})
            y = b.get(key, {})
            us = x.get("us", 0)
            vs = y.get("us", 0)
            c = x.get("calls", 0)
            e = y.get("calls", 0)
            diff.append([key, us, c, vs, e, round(vs - us, 2), e - c])
        diff.sort(key=lambda r: -r[5])
        totals = [
            "all groups",
            *[round(sum((r[i] for r in diff)), 2) for i in range(1, 7)],
        ]
        table(
            [
                "kernel group",
                "µs at 2 passes",
                "calls at 2 passes",
                "µs at 5 passes",
                "calls at 5 passes",
                "difference µs",
                "calls difference",
            ],
            [*diff[:20], totals],
            p / f"{name}-top20.csv",
        )


if __name__ == "__main__":
    part1(ROOT / "part1")
    part2(ROOT / "part2")
    part3(ROOT / "part3")
