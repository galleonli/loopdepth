"""Match client TTFT intervals to wall-clock samples of the engine's main thread."""
import json
from collections import Counter
from pathlib import Path


def summary(directory):
    samples = [json.loads(line) for line in next((directory/"stacks").glob("worker-*.jsonl")).read_text().splitlines()]
    rows = []
    for path in sorted(directory.glob("repeat*.json")):
        wave = json.loads(path.read_text())
        req = max(wave["requests"], key=lambda r: r["ttft_s"])
        first, last = req["wall_start"], req["wall_start"] + req["ttft_s"]
        observed = [s for s in samples if first <= s["time"] <= last]
        kernels = Counter()
        for s in observed:
            stack = s["stack"]
            if any(f.endswith("triton/runtime/jit.py") and name == "_do_compile" for f, _, name in stack):
                owner = next((f"{Path(f).name}:{name}:{line}" for f,line,name in reversed(stack)
                              if "/vllm/models/inkling2/" in f), "other")
                kernels[owner] += 1
        rows.append(dict(depth=directory.name, wave=path.stem, request_index=req["index"],
                         throughput=wave["output_tok_s"], ttft_s=req["ttft_s"],
                         headers_s=req["headers_s"], samples=len(observed),
                         compiler_samples=sum(kernels.values()), origin=kernels))
    return rows


if __name__ == "__main__":
    root = Path(__file__).resolve().parent/"jitter-profile"
    print(json.dumps([row for directory in sorted(root.glob("p*-native"))
                      for row in summary(directory)], indent=2))
