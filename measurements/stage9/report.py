"""Build the stage 9 comparison from the eight recorded service runs."""

import csv
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASES = {"old": "e83c9daa25", "new": "ae5ded6f5d"}


def summarize(run):
    measure = run / "measure"
    summary, = pq.read_table(measure / "summary.parquet").to_pylist()
    requests = pq.read_table(measure / "requests.parquet", columns=["ok"]).to_pylist()
    completed = sum(row["ok"] for row in requests)
    errors = len(requests) - completed
    assert (completed, errors) == (summary["success"], summary["errors"])

    steps = pq.read_table(measure / "steps.parquet").sort_by("start_ns")
    durations = []
    previous_end = 0
    for step in steps.to_pylist():
        start, end = step["start_ns"], step["end_ns"]
        if step["prefill_tokens"] == 0 and step["decode_requests"] == 32:
            durations.append(end - max(start, previous_end))
        previous_end = end

    _, base, system = run.name.split("-")
    return [
        run.name,
        BASES[base],
        system,
        completed,
        errors,
        f"{summary['output_tps']:.3f}",
        f"{median(durations) / 1e6:.2f}",
        f"{summary['main_thread_compile_ns'] / 1e9:.3f}",
    ]


if __name__ == "__main__":
    runs = sorted((ROOT / "records/stage9/part1").iterdir())
    output = ROOT / "tables/stage9/table-01.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "run", "base", "system", "completed", "errors", "output_tokens_per_s",
            "pure_decode_32_median_ms", "main_thread_compile_s",
        ])
        writer.writerows(summarize(run) for run in runs)
