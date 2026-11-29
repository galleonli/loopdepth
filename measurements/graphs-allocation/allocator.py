"""Measure the scheduler's physical block ownership for identical 1000-token prompts."""
import argparse
import json
import os

from serving import HERE, fetch, service, windows
import sys
sys.path.append(str(HERE.parent / "request-depth"))
from timing import prompts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=int, choices=[3, 5], required=True)
    args = parser.parse_args()
    out = HERE / "allocation" / f"max{args.cap}"
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "blocks.jsonl"
    if trace.exists():
        raise FileExistsError(trace)
    os.environ["LOOPDEPTH_ALLOC_LOG"] = str(trace)
    depths = [2, 3] if args.cap == 3 else [3]
    prompt = prompts(windows(), 1, 1000)[0]
    with service(out, args.cap, 8000, patched=True,
                 extra=["--scheduler-cls", "allocation_probe.AllocationProbe"]):
        for depth in depths:
            body = dict(model="tml", prompt=prompt, max_tokens=1, temperature=0,
                        add_special_tokens=False, vllm_xargs={"loop_depth": depth})
            with fetch(8000, "v1/completions", body) as reply:
                assert json.load(reply)["usage"]["prompt_tokens"] == 1000
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    stride = json.loads((out / "memory.json").read_text())["bytes_per_block"]
    occupancy = {}
    for depth in depths:
        matches = [r for r in rows if r["depth"] == depth and r["num_computed_tokens"] >= 1000]
        assert len({r["request_id"] for r in matches}) == 1
        row = max(matches, key=lambda r: r["distinct_blocks"])
        occupancy[depth] = dict(blocks=row["distinct_blocks"], stride=stride,
                                physical_bytes=row["distinct_blocks"]*stride,
                                group_counts=list(map(len, row["group_ids"])))
    (out / "occupancy.json").write_text(json.dumps(occupancy, indent=2))

if __name__ == "__main__":
    main()
