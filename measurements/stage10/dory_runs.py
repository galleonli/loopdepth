"""Run the fixed Dory output comparisons, occupancy probes and bounded-pool waves."""
import csv
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from inputs import ROOT, get_windows, jobs, positions, write_records
from dory_service import serve
from capacity import measured, scrape, send
from common import stream_request


def wait_empty():
    start = time.monotonic()
    while time.monotonic()-start < 90:
        point = scrape()
        if point["kv_fraction"] == point["running"] == point["waiting"] == 0: return point
        time.sleep(.1)
    raise RuntimeError(f"Cache did not drain: {point}")


def parity():
    dataset = jobs("dory", 4)
    for system in ("fixed1", "fixed2", "fixed3", "fixed4", "fixed2b", "d1", "d2"):
        out = ROOT/"part3a"/system
        if (out/"complete").exists(): continue
        fixed = system.startswith("fixed")
        selected = [j for j in dataset if not fixed or j[3] == int(system[5])]
        with serve(out/"service", system, invariant=True):
            for mode in ("serial", "simultaneous"):
                barrier = Barrier(len(selected)) if mode == "simultaneous" else None
                def one(job):
                    i, ds, window, n, prompt = job
                    extra = dict(logprobs=5, request_id=f"s6d{n}-{mode}-{i}")
                    if not fixed: extra["vllm_xargs"] = {"loops": n}
                    if barrier: barrier.wait(timeout=60)
                    row = stream_request(8000, prompt, 64, extra=extra)
                    probs = [{int(k.removeprefix("token_id:")): v for k,v in s.items()}
                             for s in row.pop("scores")]
                    meta = dict(index=i, dataset=ds, window=window, loops=n, system=system, mode=mode)
                    return dict(**row, **meta), positions(meta, row["token_ids"], probs)
                with ThreadPoolExecutor(max_workers=len(selected) if barrier else 1) as threads:
                    rows = list(threads.map(one, selected))
                write_records(out/mode/"requests", [r for r,_ in rows])
                write_records(out/mode/"positions", [p for _,seq in rows for p in seq])
        (out/"complete").touch()


def probe(out, service, ids, stride):
    combined = sum((ids[key] for key in sorted(ids)[:32]), [])
    events_path = service/"allocator.jsonl"
    for length in (1000, 4000, 8000):
        for n in (1, 2, 4):
            path = out/f"n{length}-d{n}"
            before = wait_empty()
            cursor = events_path.stat().st_size if events_path.exists() else 0
            rid = f"s6d{n}-s8probe-{length}"
            samples = [dict(phase="before", **before)]
            stop = threading.Event()
            errors = []
            def sample():
                while not stop.wait(.1):
                    try: samples.append(dict(phase="during", **scrape()))
                    except Exception as e: errors.append(str(e))
            thread = threading.Thread(target=sample)
            thread.start()
            try:
                row = stream_request(8000, combined[:length], 64,
                        extra={"request_id": rid, "vllm_xargs": {"loops": n}})
            finally:
                stop.set()
                thread.join()
            samples.append(dict(phase="after", **wait_empty()))
            assert not errors, errors
            with events_path.open() as stream:
                stream.seek(cursor)
                events = [json.loads(line) for line in stream]
            assert all(rid in e["request_id"] for e in events)
            assert events[0]["used_blocks"] == events[-1]["used_blocks"] == 0
            final_ns = events[-1]["end_ns"]
            cutoff = final_ns - 20_000_000
            previous = [e for e in events if e["end_ns"] <= cutoff]
            assert previous
            used = previous[-1]["used_blocks"]
            peak = max(e["used_blocks"] for e in events)
            write_records(path/"request", [dict(loops=n, **row)])
            write_records(path/"allocator", events)
            write_records(path/"samples", samples)
            write_records(path/"summary", [dict(input_length=length, loops=n, block_bytes=stride,
                    peak_bytes=peak*stride, output_bytes=used*stride, final_release_ns=final_ns, cutoff_ns=cutoff,
                    in_call=any(e["begin_ns"] <= cutoff < e["end_ns"] for e in events))])


def workloads(part):
    ids = get_windows("dory")
    keys = sorted(ids)
    order = ["d1", "d2", "d2", "d1"]
    if part == "3b": order.append("d2")
    pool = 32 * 2**30
    if part == "3c":
        source = ROOT/"part3b/01-d1/probes/n4000-d1/summary.csv"
        with source.open() as f: pool = int(next(csv.DictReader(f))["peak_bytes"])*4
        assert pool > 0
    for i, system in enumerate(order, 1):
        out = ROOT/f"part{part}"/f"{i:02d}-{system}"
        if (out/"complete").exists(): continue
        svc = out/"service"
        with serve(svc, system, pool=pool, sync=(i==5)) as stride:
            names = ("A", "B") if part == "3c" else ("M",)
            for name in names:
                wait_empty()
                count = 128 if name == "M" and i != 5 else 64
                length = 1000 if name == "M" else 4000
                labels = [1]*count if name == "A" else random.Random(12291).choices(
                            [1,2,3,4], weights=[4,1,1,1], k=count)
                def one(index):
                    n = labels[index]
                    ds, window = keys[index]
                    base = ids[ds, window]
                    prompt = (base*((length+255)//256))[:length]
                    return send(prompt, 128, None, n, dict(index=index, system=system, dataset=ds,
                        window=window, assigned_depth=n, input_length=length, output_length=128,
                        seed=12291, concurrency=32), {"vllm_xargs": {"loops":n}})
                def wave():
                    start = time.time_ns()
                    with ThreadPoolExecutor(32) as threads: rows = list(threads.map(one, range(count)))
                    return rows, start, time.time_ns()
                measured(out/name, svc, wave)
                wait_empty()
            if part == "3b" and i <= 2: probe(out/"probes", svc, ids, stride)
        (out/"complete").touch()


if __name__ == "__main__":
    if sys.argv[1] == "3a": parity()
    else: workloads(sys.argv[1])
