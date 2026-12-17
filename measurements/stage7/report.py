"""Build stage 7 tables from trial records and per-test JUnit outcomes."""

import csv
import json
import math
import statistics
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_io import read

ROOT = Path(__file__).resolve().parents[2] / "records" / "stage7"

TABLE_DIR = Path(__file__).resolve().parents[2] / "tables" / "stage7"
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


def csv_out(p, heads, rows):
    with p.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(heads)
        w.writerows(rows)


def q(values, p):
    if not values:
        return "—"
    v = sorted(values)
    i = (len(v) - 1) * p
    lo = int(i)
    hi = math.ceil(i)
    return round(v[lo] + (i - lo) * (v[hi] - v[lo]), 3)


def row_latency(rows):
    ttft = [float(r["ttft_s"]) * 1000 for r in rows if r.get("ttft_s")]
    gaps = []
    for r in rows:
        off = json.loads(r["token_offsets_s"])
        gaps.extend((1000 * (b - a) for a, b in zip(off, off[1:])))
    return [q(ttft, 0.5), q(ttft, 0.95), q(gaps, 0.5), q(gaps, 0.95)]


def unit():
    p = ROOT / "part1"
    data = {}
    totals = []
    for name in ("stock", "clean"):
        cases = {}
        for row in read(p / f"{name}.csv"):
            key, outcome = (row["test"], row["outcome"])
            if key in cases and outcome == "error":
                cases[key] += "+error"
            else:
                cases[key] = outcome
        counts = Counter(cases.values())
        data[name] = cases
        totals.append(
            [
                name,
                *[
                    sum((n for key, n in counts.items() if k in key.split("+")))
                    for k in ("passed", "failure", "skipped", "error")
                ],
            ]
        )
    table(["engine", "passed", "failed", "skipped", "errors"], totals)
    diff = [
        [k, data["stock"].get(k, "not included"), data["clean"].get(k, "not included")]
        for k in sorted(data["stock"].keys() | data["clean"].keys())
        if data["stock"].get(k) != data["clean"].get(k)
    ]
    csv_out(p / "different.csv", ["test", "stock", "clean"], diff)
    table(["tests with different outcomes", "stock", "this branch"], diff or [["none", "—", "—"]])


def capacity():
    p = ROOT / "part2"
    rows = []
    lats = []
    for system in ("all-min", "all-max", "merged"):
        for rep in (1, 2):
            path = p / "azure" / system / f"r{rep}"
            s = read(path / "summary.csv")[0]
            req = read(path / "requests.csv")
            m = read(path / "metrics.csv")
            assert len(req) == 480
            during = [int(float(v["running"])) for v in m if v["phase"] == "during"]
            rows.append(
                [
                    system,
                    rep,
                    s["success"],
                    s["errors"],
                    int(float(s["preempt_after"]) - float(s["preempt_before"])),
                    round(float(s["output_tps"]), 2),
                    *[
                        round(float(s[k]) * 100, 3)
                        for k in ("kv_before", "kv_after", "kv_peak")
                    ],
                    q(during, 0.5),
                ]
            )
            for d in (2, 5):
                selected = [
                    x
                    for x in req
                    if x["ok"] == "True" and int(x["assigned_depth"]) == d
                ]
                lats.append([system, rep, d, len(selected), *row_latency(selected)])
    table(
        [
            "system",
            "run",
            "completed requests",
            "failed requests",
            "preemption increase",
            "output token/s",
            "KV % before",
            "KV % after",
            "KV peak %",
            "running requests P50",
        ],
        rows,
    )
    table(
        [
            "system",
            "run",
            "pass label",
            "completed requests",
            "first token P50 ms",
            "first token P95 ms",
            "inter-token P50 ms",
            "inter-token P95 ms",
        ],
        lats,
    )
    session = []
    dialogue_latency = []
    for size in (8, 32):
        for rep in (1, 2):
            path = p / "dialogue" / f"pool{size}/r{rep}"
            req = read(path / "requests.csv")
            s = read(path / "summary.csv")[0]
            m = read(path / "metrics.csv")
            second = [r for r in req if int(r["turn"]) == 2 and r["ok"] == "True"]
            hit = [r for r in second if int(r["cached_tokens"]) > 0]
            for turn in (1, 2):
                for depth in (2, 3):
                    group = [
                        r
                        for r in req
                        if int(r["turn"]) == turn
                        and int(r["assigned_depth"]) == depth
                        and (r["ok"] == "True")
                    ]
                    dialogue_latency.append(
                        [
                            size,
                            rep,
                            turn,
                            depth,
                            len(group),
                            *row_latency(group),
                            s["output_tps"],
                            s["kv_peak"],
                            q(
                                [
                                    float(v["running"])
                                    for v in m
                                    if v["phase"] == "during"
                                ],
                                0.5,
                            ),
                        ]
                    )
            session.append(
                [
                    size,
                    rep,
                    s["success"],
                    s["errors"],
                    len(second),
                    int(float(s["preempt_after"]) - float(s["preempt_before"])),
                    len(hit),
                    sum((int(r["cached_tokens"]) for r in hit)),
                    *[
                        sum((int(r["hit_source_depth"]) == d for r in hit))
                        for d in (2, 3)
                    ],
                    q([float(r["ttft_s"]) * 1000 for r in second], 0.5),
                    *[round(float(s[k]) * 100, 3) for k in ("kv_before", "kv_after")],
                ]
            )
    csv_out(
        p / "dialogue/latency.csv",
        [
            "pool_gib",
            "repeat",
            "turn",
            "depth",
            "completed",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "itl_p50_ms",
            "itl_p95_ms",
            "wave_output_tps",
            "wave_peak_kv_fraction",
            "wave_running_p50",
        ],
        dialogue_latency,
    )
    table(
        [
            "pool GiB",
            "run",
            "completed requests",
            "failed requests",
            "completed sessions",
            "preemption increase",
            "second-turn requests with hits",
            "hit tokens",
            "source 2-pass requests",
            "source 3-pass requests",
            "second-turn first-token P50 ms",
            "KV % before",
            "KV % after",
        ],
        session,
    )


def mixed():
    p = ROOT / "part3"
    speed = []
    hist = []
    latency = []
    for mix in ("123", "12345"):
        merged = "merged" + str(len(mix))
        for sys in [f"fixed{d}" for d in range(1, 6)] + [merged]:
            for c in (8, 32):
                base = p / sys / mix / f"c{c}"
                rates = []
                bins = Counter()
                for rep in (1, 2, 3):
                    src = base / f"r{rep}"
                    rates.append(float(read(src / "summary.csv")[0]["output_tps"]))
                    requests = read(src / "requests.csv")
                    assert len(requests) == 256
                    for d in range(1, len(mix) + 1):
                        group = [r for r in requests if int(r["assigned_depth"]) == d]
                        latency.append(
                            [sys, mix, c, rep, d, len(group), *row_latency(group)]
                        )
                    if sys == merged:
                        for s in read(src / "steps.csv"):
                            if (
                                int(s["prefill_tokens"]) == 0
                                and int(s["decode_requests"]) > 0
                            ):
                                bins[
                                    sum(
                                        (
                                            int(s[f"decode_d{d}"]) > 0
                                            for d in range(1, 6)
                                        )
                                    )
                                ] += 1
                speed.append(
                    [
                        sys,
                        mix,
                        c,
                        *[
                            round(v, 2)
                            for v in (statistics.median(rates), min(rates), max(rates))
                        ],
                    ]
                )
                if sys == merged:
                    hist.append(
                        [mix, c, *[bins[i] for i in range(1, 6)], sum(bins.values())]
                    )
    table(["system", "pass mix", "concurrency", "median throughput", "minimum", "maximum"], speed)
    table(
        ["pass mix", "concurrency", "1 depth", "2 depths", "3 depths", "4 depths", "5 depths", "total pure decode steps"],
        hist,
    )
    csv_out(
        p / "latency.csv",
        [
            "system",
            "mix",
            "concurrency",
            "rep",
            "label",
            "requests",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "itl_p50_ms",
            "itl_p95_ms",
        ],
        latency,
    )


def regression():
    p = ROOT / "part4"
    pairs = []
    perf = []
    for model in ("qwen", "dory"):
        for ph in ("prompt", "decode"):
            rows = read(p / model / f"{ph}-comparison.csv")
            pairs.append(
                [
                    model,
                    ph,
                    len(rows),
                    *[
                        sum((v[c] == "True" for v in rows))
                        for c in ("different_ids", "different_logp_bits")
                    ],
                    sum((v["different_generated"] != "" for v in rows)),
                    sum((v["different_generated"] == "True" for v in rows)),
                ]
            )
        for c in (8, 32):
            rates = [
                [
                    float(
                        read(p / model / v / f"c{c}" / f"r{r}/summary.csv")[0][
                            "output_tps"
                        ]
                    )
                    for r in (1, 2, 3)
                ]
                for v in ("stock", "clean")
            ]
            a, b = map(statistics.median, rates)
            perf.append(
                [
                    model,
                    c,
                    *[round(t, 2) for t in rates[0]],
                    *[round(t, 2) for t in rates[1]],
                    round(b / a, 4),
                ]
            )
    table(
        [
            "model",
            "stage",
            "position",
            "top-two IDs differ",
            "top-two logprob bits differ",
            "generated tokens compared",
            "generated tokens differ",
        ],
        pairs,
    )
    table(
        [
            "model",
            "concurrency",
            "stock run 1",
            "stock run 2",
            "stock run 3",
            "this branch run 1",
            "this branch run 2",
            "this branch run 3",
            "median throughput ratio",
        ],
        perf,
    )


if __name__ == "__main__":
    unit()
    capacity()
    mixed()
    regression()
