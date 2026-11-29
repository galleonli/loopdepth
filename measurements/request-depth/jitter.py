"""Reproduce the original C32 load and record admission, scheduling and client timings."""
import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from serving import HERE, fetch, service, windows
from timing import load_test, prompts


def sample(out, port, stop):
    fields = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
              "request_queue_time_seconds_sum", "request_prefill_time_seconds_sum")
    with (out / "samples.jsonl").open("w") as file:
        while not stop.is_set():
            row = {"time": time.time()}
            try:
                with fetch(port, "metrics", timeout=1) as response:
                    row["metrics"] = [s for s in response.read().decode().splitlines()
                                      if s.startswith(tuple("vllm:"+f for f in fields))]
            except OSError as exc:
                row["metrics_error"] = str(exc)
            proc = Path("/proc/net/netstat")
            if proc.exists():
                lines = [line.split()[1:] for line in proc.read_text().splitlines()
                         if line.startswith("TcpExt:")]
                row["tcp"] = {k: v for k, v in zip(*lines[:2])
                              if k in ("ListenOverflows", "ListenDrops", "TCPTimeouts")}
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True)
            row["gpu_util_clock_power"] = gpu.stdout.strip()
            print(json.dumps(row), file=file, flush=True)
            stop.wait(.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE/"jitter")
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--eager", action="store_true")
    p.add_argument("--stacks", action="store_true", help="Sample server stacks in a separate diagnostic run")
    a = p.parse_args()
    ids = prompts(windows(), 128, 256)
    for d in a.depths:
        out = a.out / f"p{d}-{'eager' if a.eager else 'native'}"
        options = ["--enforce-eager"] if a.eager else []
        if a.stacks:
            trace_dir = out / "stacks"
            trace_dir.mkdir(parents=True, exist_ok=True)
            os.environ["LOOPDEPTH_STACKS"] = str(trace_dir.resolve())
            options.append("--enable-per-request-metrics")
        with service(out, d, 8010, extra=options):
            stop = threading.Event()
            monitor = threading.Thread(target=sample, args=(out, 8010, stop))
            monitor.start()
            try:
                import sys
                from serving import ROOT
                sys.path.insert(0, str(ROOT))
                from stage1_speed import bench
                for rep in (1, 2):
                    bench(out, 8010, f"original-client-{rep}", ids, 64, 32)
                jobs = [(i, 8010, None, prompt) for i, prompt in enumerate(ids)]
                for rep in (1, 2, 3):
                    load_test(out, f"repeat{rep}", jobs, 32, 64)
            finally:
                stop.set()
                monitor.join()


if __name__ == "__main__":
    main()
