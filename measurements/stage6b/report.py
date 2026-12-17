"""Build measurement tables from completed records, including paired denominators."""

import csv
import json
import statistics
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_io import read

ROOT = Path(__file__).resolve().parents[2] / "records" / "stage6b"

TABLE_DIR = Path(__file__).resolve().parents[2] / "tables" / "stage6b"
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


def write(p, rows):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def mean(x):
    return round(statistics.mean(x), 6)


def main():
    rows = []
    for cfg, count in [("s1", 50), ("s2", 50), ("s3", 50), ("s4", 50), ("s5", 10)]:
        out = ROOT / "part1" / cfg
        if not all(((out / f"r{r}" / "complete").exists() for r in (1, 2))):
            continue
        pair = [
            {(r["question"], r["copy"]): r for r in read(out / f"r{i}/requests.csv")}
            for i in (1, 2)
        ]
        a, b = pair
        assert a.keys() == b.keys() and len(a) == count
        counts = [[0, 0], [0, 0]]
        both = 0
        for k in a:
            hit = int(a[k]["cached_tokens"]) > 0
            both += hit != (int(b[k]["cached_tokens"]) > 0)
            cols = (
                "token_ids_sha256",
                "logprob_bits_sha256",
                "top1_tokens_sha256",
                "top1_bits_sha256",
            )
            same = all((a[k][col] == b[k][col] for col in cols))
            counts[hit][0] += same
            counts[hit][1] += 1
        rows.append(
            [
                "14851465c9",
                cfg,
                *[f"{v[0]}/{v[1]}" for v in counts],
                both,
                *[sum((int(r["cached_tokens"]) for r in p.values())) for p in pair],
                *[
                    sum((int(r["admission_step"]) == 1 for r in p.values()))
                    for p in pair
                ],
            ]
        )
    table(
        [
            "engine",
            "configuration",
            "miss and identical / miss",
            "hit and identical / hit",
            "hit group changes",
            "first-run hit tokens",
            "second-run hit tokens",
            "first-run first-step requests",
            "second-run first-step requests",
        ],
        rows,
    )
    table2 = []
    for d in (2, 3, 5):
        for share in (0, 1):
            out = ROOT / "part2a" / f"d{d}-share{share}"
            if not (out / "complete").exists():
                continue
            alloc = json.loads((out / "occupancy.json").read_text())
            for c in (8, 32):
                vals = [
                    float(read(out / f"c{c}/r{i}/summary.csv")[0]["output_tps"])
                    for i in (1, 2, 3)
                ]
                warm = read(out / f"c{c}/warm/attempts.csv")
                stride = alloc["bytes_per_block"]
                assert 0 <= 32 * 1024**3 - alloc["cache_pool_bytes"] < stride
                assert alloc["cache_pool_bytes"] == stride * alloc["pool_blocks"]
                assert (
                    alloc["measured_bytes"] == stride * alloc["block_ids"]["distinct"]
                )
                free = alloc["pool_blocks"] - 1
                initial = out / "service/pool-at-start.json"
                if initial.exists():
                    assert json.loads(initial.read_text())["free"] == free
                table2.append(
                    [
                        d,
                        share,
                        c,
                        alloc["measured_bytes"],
                        alloc["pool_blocks"],
                        free,
                        alloc["bytes_per_block"],
                        len(warm),
                        *[
                            round(v, 2)
                            for v in (statistics.median(vals), min(vals), max(vals))
                        ],
                    ]
                )
    table(
        [
            "passes",
            "shared cache",
            "concurrency",
            "bytes held at 1000 tokens",
            "total blocks in pool",
            "allocatable blocks",
            "bytes per block",
            "warm-up runs",
            "median throughput",
            "minimum",
            "maximum",
        ],
        table2,
    )
    qualities = []
    for ds, n in (("lcb", 300), ("math", 262)):
        for rep in (1, 2):
            out = ROOT / "part2b" / f"{ds}-r{rep}"
            if not (out / "complete").exists():
                continue
            values = [
                v for f in sorted(out.glob("from-*/scores.parquet")) for v in read(f)
            ]
            assert len(set((v["problem"] for v in values))) == len(values) == n
            qualities.append(
                [
                    ds,
                    3,
                    rep,
                    n,
                    sum((v["passed"] == "True" for v in values)),
                    sum((v["has_final"] == "False" for v in values)),
                    sum((v["at_limit"] == "True" for v in values)),
                    sum((int(v["output_tokens"]) for v in values)),
                ]
            )
    table(
        [
            "problem set",
            "passes",
            "run",
            "problems",
            "passed",
            "missing final answer",
            "hit the limit",
            "total output tokens",
        ],
        qualities,
    )
    rows = []
    for d in (2, 3, 5):
        for p, n in [(1792, 60), (7936, 30)]:
            ref = ROOT / "part2c" / f"d{d}-share0" / f"p{p}-hit0"
            if not (ref / "complete").exists():
                continue
            ids = {
                (int(r["window"]), int(r["pos"])): int(r["top1"])
                for r in read(ref / "positions.csv")
            }
            assert len(ids) == n * 256
            for share in (0, 1):
                for hit in (0, 1):
                    out = ROOT / "part2c" / f"d{d}-share{share}" / f"p{p}-hit{hit}"
                    if not (out / "complete").exists():
                        continue
                    win = defaultdict(list)
                    for r in read(out / "positions.csv"):
                        win[int(r["window"])].append(r)
                    assert len(win) == n and all((len(v) == 256 for v in win.values()))
                    window_rows = []
                    for i, rs in sorted(win.items()):
                        window_rows.append(
                            dict(
                                window=i,
                                prefix=p,
                                depth=d,
                                share=share,
                                primed=hit,
                                positions=256,
                                nll=statistics.mean(
                                    (-float(r["true_logp"]) for r in rs)
                                ),
                                top1_different=sum(
                                    (
                                        int(r["top1"]) != ids[i, int(r["pos"])]
                                        for r in rs
                                    )
                                ),
                            )
                        )
                    write(out / "windows.csv", window_rows)
                    rows.append(
                        [
                            p,
                            d,
                            share,
                            hit,
                            8192,
                            mean((r["nll"] for r in window_rows)),
                            sum((r["top1_different"] for r in window_rows)),
                            n,
                            256 * n,
                        ]
                    )
    table(
        [
            "prefix tokens",
            "passes",
            "shared cache",
            "prefix hits",
            "token budget per step",
            "mean NLL (nat/token)",
            "top choice differs",
            "windows",
            "positions",
        ],
        rows,
    )
    rows = []
    for p, n in [(1792, 60), (7936, 30)]:
        vals = [
            r
            for f in sorted((ROOT / "part3" / f"p{p}").glob("window-*.parquet"))
            for r in read(f)
        ]
        if not vals:
            continue
        for d in (1, 2, 4):
            group = [r for r in vals if int(r["target_depth"]) == d]
            assert len(group) == n and len({r["window"] for r in group}) == n
            rows.append(
                [
                    p,
                    f"{d}→{d}",
                    mean((float(r["cold_nll"]) for r in group)),
                    mean((float(r["measured_nll"]) for r in group)),
                    sum((int(r["top1_different"]) for r in group)),
                    n,
                    256 * n,
                ]
            )
    table(
        [
            "prefix tokens",
            "source → target",
            "per_loop cold NLL",
            "last_loop reuse NLL",
            "top choice differs",
            "windows",
            "positions",
        ],
        rows,
    )
    pass


if __name__ == "__main__":
    main()
