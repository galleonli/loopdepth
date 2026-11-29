"""Run Stage 4 two-turn sessions under the Stage 5 throughput warm-up gate."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "serving-quality"
sys.path.insert(0, str(PREVIOUS))
import part2
from services import jit_events, write_records


def warmup(out, services, run):
    out.mkdir(parents=True, exist_ok=True)
    attempts = []
    previous = None
    while True:
        attempt = len(attempts) + 1
        begin = time.time_ns()
        rows = run(attempt)
        end = time.time_ns()
        tokens = sum(r["output_tokens"] for r in rows)
        throughput = tokens * 1e9 / (end - begin)
        change = abs(throughput / previous - 1) if previous else None
        compiles = len(jit_events(services, begin, end))
        passed = compiles == 0 and change is not None and change <= .05
        attempts.append(dict(attempt=attempt, output_tokens=tokens,
                             throughput=throughput, relative_change=change,
                             main_compile=compiles, passed=passed, begin_ns=begin, end_ns=end))
        write_records(out / f"r{attempt}-requests", rows)
        write_records(out / "attempts", attempts)
        if passed:
            return True
        previous = throughput


if __name__ == "__main__":
    part2.HERE = HERE / "a1"
    part2.warmup = warmup
    for mode in ("off", "full"):
        part2.run(mode)
