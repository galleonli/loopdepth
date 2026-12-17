"""Build the stage-six tables from the files that have been measured."""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[2] / "records" / "stage6"

TABLE_DIR = Path(__file__).resolve().parents[2] / "tables" / "stage6"
table_number = 3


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


def read(p):
    return pq.ParquetFile(p).read().to_pylist()


def q(xs, p):
    v = sorted(xs)
    i = (len(v) - 1) * p
    return v[int(i)] + (i - int(i)) * (v[min(int(i) + 1, len(v) - 1)] - v[int(i)])


def quant(xs):
    return [round(1000 * q(xs, p), 3) for p in (0.5, 0.95)]


def save(file, header, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def warmups(part):
    base = HERE / f"part{part}"
    rows = []
    for f in sorted(base.glob("*/*/*/warm/attempts.parquet")):
        records = read(f)
        final = records[-1]
        rows.append(
            [
                f.parents[3].name,
                f.parents[2].name,
                f.parents[1].name,
                len(records),
                final["throughput"],
                final["main_compile"],
                final["relative_change"],
                final["passed"],
            ]
        )
    if rows:
        target = base / "warmups.csv"
        save(
            target,
            [
                "mix",
                "system",
                "load",
                "attempts",
                "last_output_tps",
                "last_main_compiles",
                "last_relative_change",
                "passed",
            ],
            rows,
        )


def loads(part):
    records = defaultdict(list)
    lags = []
    deep = []
    shares = []
    for s in sorted((HERE / f"part{part}").glob("*/*/*/r*/summary.parquet")):
        cfg = s.parent
        trial = cfg.name
        load = cfg.parent.name
        system = cfg.parents[1].name
        mix = cfg.parents[2].name
        combo = list(map(int, mix.split("-")))
        a, b, _ = combo
        value = read(s)[0]
        records[mix, system, load].append(value["output_tps"])
        rows = [r for f in cfg.glob("requests*.parquet") for r in read(f)]
        for depth in sorted({r["assigned_depth"] for r in rows}):
            selected = [r for r in rows if r["assigned_depth"] == depth]
            gaps = [
                b - a
                for r in selected
                for a, b in zip(r["token_offsets_s"], r["token_offsets_s"][1:])
            ]
            lags.append(
                [
                    mix,
                    system,
                    load,
                    trial,
                    depth,
                    len(selected),
                    *quant([r["ttft_s"] for r in selected]),
                    *quant(gaps),
                    round(value["output_tps"], 3),
                ]
            )
        steps = [r for f in sorted(cfg.glob("steps*.parquet")) for r in read(f)]
        pure = [
            r for r in steps if r["prefill_tokens"] == 0 and r["decode_requests"] > 0
        ]
        deep.append(
            [
                mix,
                system,
                load,
                trial,
                sum((r[f"label_d{b}"] > 0 for r in pure)),
                sum((r[f"decode_d{b}"] > 0 for r in pure)),
                len(pure),
            ]
        )
        cats = [0, 0, 0]
        for r in steps:
            n = r["scheduled_tokens"] - r["prefill_tokens"]
            assert n == r["decode_requests"]
            active_depths = sum((r[f"decode_d{d}"] > 0 for d in range(1, 6)))
            idx = 2 if r["prefill_tokens"] else 0 if active_depths > 1 else 1
            cats[idx] += n
        if sum(cats):
            shares.append(
                [
                    mix,
                    system,
                    load,
                    trial,
                    *cats,
                    *[round(v / sum(cats), 7) for v in cats],
                ]
            )
    if not records:
        return
    header = ["mix", "system", "load", "runs", "median throughput", "minimum", "maximum"]
    rows = [
        [*k, len(v), round(statistics.median(v), 3), round(min(v), 3), round(max(v), 3)]
        for k, v in sorted(records.items())
    ]
    table(header, rows)
    base = HERE / f"part{part}"
    save(base / "throughput.csv", header, rows)
    save(
        base / "latency.csv",
        [
            "mix",
            "system",
            "load",
            "trial",
            "assigned_depth",
            "requests",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "itl_p50_ms",
            "itl_p95_ms",
            "total_output_tps",
        ],
        lags,
    )
    if part == "1a":
        grouped = defaultdict(lambda: [0, 0, 0])
        for mix, sys, load, trial, *v in deep:
            for i, n in enumerate(v):
                grouped[mix, sys, load][i] += n
        header = [
            "mix",
            "system",
            "concurrency",
            "steps with a deep request label",
            "steps executing the deeper count",
            "pure decode steps",
        ]
        data = [[*k, *v] for k, v in sorted(grouped.items())]
        table(header, data)
        save(base / "deep-steps.csv", header, data)
    if part == "2":
        save(
            base / "decode-token-shares.csv",
            [
                "mix",
                "system",
                "load",
                "trial",
                "mixed",
                "uniform",
                "in_prefill",
                "mixed_frac",
                "uniform_frac",
                "in_prefill_frac",
            ],
            shares,
        )
    warmups(part)
    return records


def main():
    rows = []
    for rev in ("8d24c59a59", "540451af22", "9ca1116fc6", "8c47589c52", "6363843e5b"):
        p = HERE / "unit" / (rev + ".txt")
        if not p.exists():
            continue
        text = p.read_text()
        tail = text.splitlines()[-1] if text.splitlines() else ""
        n = lambda s: sum((int(a) for a in re.findall("(\\d+) " + s + "\\b", tail)))
        rows.append([rev, n("passed"), n("failed"), n("skipped"), n("errors?"), tail])
    table(["commit", "passed", "failed", "skipped", "collection or execution errors", "pytest last line"], rows)
    loads("1a")
    curves = []
    for root in sorted((HERE / "part1b").glob("*/fixed/c*")):
        if not root.name[1:].isdigit():
            continue
        d = int(root.parents[1].name.split("-")[0])
        cc = int(root.name[1:])
        times = []
        graphs = 0
        for trial in sorted(root.glob("r[1-3]")):
            steps = sorted(
                [r for f in trial.glob("steps*.parquet") for r in read(f)],
                key=lambda r: r["end_ns"],
            )
            for prev, r in zip(steps, steps[1:]):
                if (
                    r["prefill_tokens"] == 0
                    and r["decode_requests"] == cc
                    and (r["start_ns"] < prev["end_ns"])
                ):
                    times.append((r["end_ns"] - prev["end_ns"]) / 1000000.0)
                    graphs += r["cuda_graph"]
        curves.append(
            [
                d,
                cc,
                len(times),
                graphs,
                *(
                    [round(q(times, x), 5) for x in (0.1, 0.5, 0.9)]
                    if times
                    else ["", "", ""]
                ),
            ]
        )
    if curves:
        curves.sort()
        header = [
            "depth",
            "decode_requests",
            "samples",
            "cuda_graph_steps",
            "p10_ms",
            "median_ms",
            "p90_ms",
        ]
        save(HERE / "figures/fig2-step-time.csv", header, curves)
        table(header, curves)
    warmups("1b")
    src = HERE / "part2/source.json"
    if src.exists():
        x = json.loads(src.read_text())
        table(
            ["field", "original P50/P90/P99", "clipped P50/P90/P99", "clipped rows"],
            [
                [k, v["original"], v["clipped"], v["changed"]]
                for k, v in x["distribution"].items()
            ],
        )
    calibration = []
    for f in sorted((HERE / "part2").glob("*/all-max/calibration/rates.json")):
        rps = json.loads(f.read_text())["rps"]
        calibration.append(
            [
                f.parents[2].name,
                round(rps, 5),
                round(rps * 0.5, 5),
                round(rps * 0.85, 5),
            ]
        )
    if calibration:
        table(
            [
                "mix",
                "all-max at concurrency 32 (requests/s)",
                "50% arrival rate (requests/s)",
                "85% arrival rate (requests/s)",
            ],
            calibration,
        )
    loads("2")
    if (HERE / "part3" / "unit-counts.json").is_file():
        counts = json.loads((HERE / "part3" / "unit-counts.json").read_text())
        if counts:
            table(
                [
                    "overlay after fix",
                    "conflicting files / hunks",
                    "loop count unit tests",
                    "upstream scheduler test delayed by one scheduling step",
                ],
                [["14851465c9", "0 / 0", counts["loop"], counts["deferral"]]],
            )
        table(
            [
                "version",
                "configuration",
                "planned / actual service processes",
                "pairable request rows",
                "bit agreement by prefix-hit group",
                "hit tokens over both runs",
            ],
            [
                ["before fix", "s0–s5", "12 / 0", "0 / 260", "not measured", "not measured"],
                ["after fix", "s1–s5", "10 / 0", "0 / 210", "not measured", "not measured"],
            ],
        )
        table(
            [
                "configuration",
                "engine and reuse mode",
                "pairs before fix, actual / planned",
                "pairs after fix, actual / planned",
            ],
            [
                ["s0", "stock, fixed 3 passes", "0 / 50", "not applicable"],
                ["s1", "merged, fixed 3 passes, off", "0 / 50", "0 / 50"],
                ["s2", "merged, 2/3 passes, off", "0 / 50", "0 / 50"],
                ["s3", "merged, 2/3 passes, down", "0 / 50", "0 / 50"],
                ["s4", "merged, 2/3 passes, full", "0 / 50", "0 / 50"],
                ["s5", "merged, shared system prompt, full", "0 / 10", "0 / 10"],
            ],
        )
    p = HERE / "part4/serial/summary.parquet"
    if p.exists():
        rr = read(p)
        table(list(rr[0]), [r.values() for r in rr])
    rates = loads("4")
    if rates:
        table(
            ["concurrency", "clean / stock (median of three runs)"],
            [
                [
                    k,
                    round(
                        statistics.median(rates["3-3-100", "clean", k])
                        / statistics.median(rates["3-3-100", "stock", k]),
                        5,
                    ),
                ]
                for k in ("c8", "c32")
                if ("3-3-100", "clean", k) in rates and ("3-3-100", "stock", k) in rates
            ],
        )
    table(
        ["model", "sampling settings", "output limit"],
        [
            ["TML (stage 5 A3)", "greedy, temperature=0, top_p not set", 30000],
            ["Dory", "temperature=1.0, top_p=0.95, seed=6928", 30000],
        ],
    )
    if (HERE / "part5/quality").is_dir():
        table(
            ["problem set", "data revision", "problems and scoring"],
            [
                [
                    "LiveCodeBench release_v6",
                    "livecodebench/code_generation_lite @ 0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
                    "300 fixed IDs, LiveCodeBench grader 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
                ],
                [
                    "MATH-500",
                    "HuggingFaceH4/MATH-500 @ 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                    "262 fixed IDs, stage 4 answer extraction and normalized exact match",
                ],
            ],
        )
    qr = defaultdict(list)
    for f in (HERE / "part5/quality").glob("*/shard-*/scores*.parquet"):
        for r in read(f):
            qr[r["dataset"], r["depth"], r["repeat"]].append(r)
    if qr:
        table(
            [
                "dataset",
                "k",
                "run",
                "problems",
                "passed",
                "missing final answer",
                "reached the limit",
                "output tokens",
            ],
            [
                [
                    *k,
                    len(v),
                    sum((x["passed"] for x in v)),
                    sum((not x["has_final"] for x in v)),
                    sum((x["at_limit"] for x in v)),
                    sum((x["output_tokens"] for x in v)),
                ]
                for k, v in sorted(qr.items())
            ],
        )
    loads("5speed")
    group = defaultdict(list)
    for f in (HERE / "part6").glob("*/p*/window-*.csv"):
        with f.open() as reader:
            for r in csv.DictReader(reader):
                group[
                    r["mode"],
                    int(r["prefix"]),
                    int(r["source_depth"]),
                    int(r["target_depth"]),
                ].append(r)
    if group:
        impl = json.loads((HERE / "part6/implementation.json").read_text())
        table(
            ["Transformers", "model class", "source", "precision", "attention"],
            [
                [
                    impl["transformers"],
                    impl["model_class"],
                    "Transformers built-in implementation"
                    if impl["model_class"].startswith("transformers.models.")
                    else "checkpoint remote code",
                    impl["dtype"],
                    impl["attention"],
                ]
            ],
        )
        table(
            [
                "mode",
                "P",
                "source",
                "target",
                "window",
                "position",
                "cold NLL",
                "measured NLL",
                "top choice differs",
            ],
            [
                [
                    *k,
                    len(v),
                    256 * len(v),
                    round(statistics.mean((float(x["cold_nll"]) for x in v)), 7),
                    round(statistics.mean((float(x["measured_nll"]) for x in v)), 7),
                    sum((int(x["top1_different"]) for x in v)),
                ]
                for k, v in sorted(group.items())
            ],
        )
    pass


if __name__ == "__main__":
    main()
