"""Stage 3 mixed-depth and shared-prefix serving workloads on the GPU host."""
import argparse
import csv
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from common import HERE, fetch, service, stream_request, windows, write_records

N = 120  # Divisible by 10, 3 and 2.
SEED = 20261126


def prefix_inputs(ids):
    stream = [t for key, row in sorted(ids.items(), key=lambda x: (x[0][0] != "wiki", x[0]))
              for t in row]
    prefix = stream[:1500]
    suffixes = []
    seen = set()
    for i in range(1500, len(stream) - 255):
        if stream[i] not in seen:
            seen.add(stream[i])
            suffixes.append(stream[i:i + 256])
            if len(suffixes) == 3 * N:
                return prefix, suffixes
    raise ValueError("Need 360 distinct suffix-initial tokens")


def inputs(ids, counts, rep, suffix=None):
    rng = random.Random(SEED + rep)
    depths = [d for d, count in counts for _ in range(count)]
    keys = rng.sample(sorted(ids), len(depths))
    rng.shuffle(depths)
    if suffix is not None:
        prefix, tails = suffix
        start = (rep - 1) * N
        return [(d, prefix + tails[start+i], f"suffix/{start+i}")
                for i, d in enumerate(depths)]
    return [(d, ids[key], f"{key[0]}/{key[1]}") for key, d in zip(keys, depths)]


def arrivals(rate, rep, count):
    rng = random.Random(SEED + 700 + rep)
    times = [0.0]
    for _ in range(count - 1):
        times.append(times[-1] + rng.expovariate(rate))
    return times


def percentiles(values):
    data = sorted(values)
    return median(data), data[math.ceil(.95 * len(data)) - 1]


def pool_peak(services, begin_ns, end_ns):
    events = []
    pool_bytes = 0
    current = {}
    for port, path in services.items():
        with (path/"pool-events.csv").open() as file:
            changes = list(csv.DictReader(file))
        stride = json.loads((path/"memory.json").read_text())["bytes_per_block"]
        pool_bytes += int(changes[0]["capacity_blocks"]) * stride
        current[port] = 0
        for row in changes:
            when = int(row["wall_ns"])
            allocated = int(row["occupied_blocks"]) * stride
            if when <= begin_ns:
                current[port] = allocated
            elif when <= end_ns:
                events.append((when, port, allocated))
    peak = sum(current.values())
    for _, port, allocated in sorted(events):
        current[port] = allocated
        peak = max(peak, sum(current.values()))
    return peak, pool_bytes


def trial(out, name, rep, system, jobs, *, rate=None, services=None):
    dual = system == "dual"
    count = len(jobs)
    concurrency = min(32, count)
    offsets = arrivals(rate, rep, count) if rate else []
    begin_ns = time.time_ns()
    begin = time.perf_counter()

    def run(i):
        depth, prompt, source = jobs[i]
        port = 8000 + depth if dual else 8000
        row = stream_request(port, prompt, 64, depth=None if dual else depth)
        row.update(system=system, scenario=name, repeat=rep, index=i, port=port,
                   depth=depth, source=source, concurrency=None if rate else concurrency,
                   arrival_rate_rps=rate, arrival_seed=SEED+700+rep if rate else None,
                   scheduled_arrival_s=(begin_ns/1e9 + offsets[i]) if rate else None,
                   token_arrival_s=[row["wall_start"]+t for t in row["token_offsets_s"]])
        if services and row["cached_tokens"] is None:
            raise ValueError("Shared-prefix result is missing cached_tokens")
        return row

    # Arrival submission is independent of completion for Poisson trials.
    with ThreadPoolExecutor(max_workers=count if rate else concurrency) as pool:
        futures = []
        for i in range(len(jobs)):
            if rate:
                delay = begin + offsets[i] - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            futures.append(pool.submit(run, i))
        rows = [future.result() for future in futures]
    elapsed = time.perf_counter() - begin
    end_ns = time.time_ns()
    path = out/f"{name}-r{rep}"
    write_records(path/"requests", rows)
    peak, capacity = pool_peak(services, begin_ns, end_ns) if services else (None, None)
    summary = []
    for depth in [0, *sorted({j[0] for j in jobs})]:
        selected = [row for row in rows if not depth or row["depth"] == depth]
        times = [r["ttft_s"] for r in selected]
        intervals = [b-a for row in selected for a,b in zip(
            row["token_offsets_s"], row["token_offsets_s"][1:])]
        p50, p95 = percentiles(times)
        i50, i95 = percentiles(intervals)
        summary.append(dict(system=system, scenario=name, repeat=rep, depth=depth,
                            requests=len(selected), duration_s=elapsed,
                            output_tok_s=sum(r["output_tokens"] for r in selected)/elapsed,
                            ttft_p50_s=p50, ttft_p95_s=p95,
                            interval_p50_s=i50, interval_p95_s=i95,
                            interval_count=len(intervals),
                            cached_tokens=sum(r["cached_tokens"] for r in selected) if services else None,
                            requests_with_cache_hit=sum(r["cached_tokens"] > 0 for r in selected) if services else None,
                            peak_occupied_kv_bytes=peak if not depth else None,
                            allocatable_kv_bytes=capacity if not depth else None,
                            begin_ns=begin_ns, end_ns=end_ns, offered_rps=rate,
                            scheduled_rps=(count-1)/offsets[-1] if rate else None,
                            max_submission_lag_s=max(r["wall_start"]-r["scheduled_arrival_s"]
                                                     for r in rows) if rate else None))
    write_records(path/"summary", summary)
    return summary


def clear_cache(port):
    for attempt in range(20):
        with fetch(port, "reset_prefix_cache", {}) as response:
            if json.load(response)["success"]:
                return
        time.sleep(.05)
    raise RuntimeError(f"Port {port} still holds KV blocks after prior requests")


def run_system(kind, system, ids, smoke):
    root = HERE/"smoke-workload" if smoke else HERE
    base = root / ("workloads" if kind == "mixed" else "shared-prefix")
    out = base / system
    out.mkdir(parents=True, exist_ok=True)
    prefix = kind == "prefix"
    dual = system == "dual"
    count = 8 if smoke else N
    repeats = (1,) if smoke else (1,2,3)
    mix = [(2,count//2), (3,count//2)]
    calibration = base / "calibration.json"
    if not prefix and dual and not calibration.exists():
        raise FileNotFoundError("Run mixed single first to fix both Poisson arrival rates.")
    services = {}
    all_rows = []
    with ExitStack() as stack:
        for depth, port in ([(2,8002),(3,8003)] if dual else [(3,8000)]):
            directory = out/f"port-{port}"
            directory.mkdir(exist_ok=True)
            extra = ["--scheduler-cls","pool_probe.PoolProbe"] if prefix else []
            mode = system if system in ("down","full") else "off"
            env = {"STAGE3_POOL_LOG": str((directory/"pool-events.csv").resolve())}
            if system == "old-off":
                env["LOOPDEPTH_OVERLAY"] = os.environ["STAGE2B_OVERLAY"]
            with patch.dict(os.environ, env):
                stack.enter_context(service(directory, depth, port, patched=not dual,
                                            mode=mode, prefix=prefix, fraction=.47 if dual else .9,
                                            extra=extra))
            services[port] = directory
        if prefix:
            suffix = prefix_inputs(ids)
            for rep in repeats:
                for port in services:
                    clear_cache(port)
                # Only depth 2 has seen this prefix when the measured wave starts.
                prime = stream_request(8002 if dual else 8000, suffix[0], 1,
                                       depth=None if dual else 2)
                if prime["cached_tokens"] != 0:
                    raise RuntimeError(f"Expected a cold priming request, got {prime['cached_tokens']}")
                prime.update(config=system, depth=2, concurrency=1, repeat=rep, role="prime")
                write_records(out/f"prime-r{rep}", [prime])
                all_rows.extend(trial(out,"prefix1500",rep,system,inputs(ids,mix,rep,suffix),
                                      services=services))
        else:
            if not dual:
                pilots = trial(out,"calibration",0,system,inputs(ids,mix,0))
                capacity = count / pilots[0]["duration_s"]
                calibration.write_text(json.dumps(dict(pilot_requests=count, concurrency=min(32,count), requests_per_s=capacity,
                    half=capacity*.5, near=capacity*.93, seed=SEED,
                    method="Patched single-service closed-loop, 50:50 depth mix, 256+64."), indent=2))
            rates = json.loads(calibration.read_text())
            cases = [("d2-10pct", [(2,12),(3,108)]),("d2-50pct",mix),
                     ("d2-90pct",[(2,108),(3,12)])]
            if not dual:
                cases.append(("d123-thirds",[(1,40),(2,40),(3,40)]))
            if smoke:
                cases = [("d2-50pct", mix)]
            for name, counts in cases:
                for rep in repeats:
                    all_rows.extend(trial(out,name,rep,system,inputs(ids,counts,rep)))
            for level in (("near",) if smoke else ("half","near")):
                for rep in repeats:
                    all_rows.extend(trial(out,f"poisson-{level}",rep,system,inputs(ids,mix,rep),
                                          rate=rates[level]))
    if prefix:
        for directory in services.values():
            events = arrow_csv.read_csv(directory/"pool-events.csv")
            pq.write_table(events, directory/"pool-events.parquet", compression="zstd")
    write_records(out/"summary", all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("mixed","prefix"))
    parser.add_argument("system",nargs="+",choices=("single","off","down","full","dual","old-off"))
    parser.add_argument("--smoke",action="store_true",
                        help="Run 8 requests at C8 for one repeat under smoke-workload/.")
    args = parser.parse_args()
    allowed = {"single","dual"} if args.kind=="mixed" else {"off","down","full","dual","old-off"}
    if not set(args.system) <= allowed:
        parser.error(f"{args.kind} accepts {sorted(allowed)}")
    ids = windows()
    for system in args.system:
        run_system(args.kind, system, ids, args.smoke)


if __name__ == "__main__":
    main()
