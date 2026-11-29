"""Measure client-visible latency using streamed token IDs."""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from serving import fetch


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(values) * fraction) - 1]


def load_test(out, name, jobs, concurrency, output_tokens):
    """One closed-loop client per lane. Each lane stays on its assigned service."""
    def lane(batch):
        rows = []
        for index, port, depth, prompt in batch:
            body = dict(model="tml", prompt=prompt, max_tokens=output_tokens,
                        temperature=0, ignore_eos=True, add_special_tokens=False,
                        stream=True, return_token_ids=True, stream_options={"include_usage": True})
            if depth is not None:
                body["vllm_xargs"] = {"loop_depth": depth}
            start = time.perf_counter()
            wall = time.time()
            times = []
            usage = None
            server_metrics = None
            with fetch(port, "v1/completions", body) as stream:
                connected = time.perf_counter()
                for line in stream:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    packet = json.loads(line[6:])
                    if packet.get("metrics"):
                        server_metrics = packet["metrics"]
                    if packet.get("usage"):
                        usage = packet["usage"]
                    for choice in packet["choices"]:
                        times.extend([time.perf_counter()] * len(choice.get("token_ids") or []))
            assert len(times) == output_tokens and usage["prompt_tokens"] == len(prompt)
            rows.append(dict(index=index, depth=depth, port=port, wall_start=wall,
                             server_metrics=server_metrics, headers_s=connected-start, ttft_s=times[0]-start,
                             tpot_s=(times[-1]-times[0])/(output_tokens-1) if output_tokens>1 else None,
                             token_offsets_s=[t-start for t in times]))
        return rows

    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        per_lane = list(pool.map(lane, [jobs[i::concurrency] for i in range(concurrency)]))
    elapsed = time.perf_counter()-begin
    rows = sorted((r for lane_rows in per_lane for r in lane_rows), key=lambda r: r["index"])
    ttft = [r["ttft_s"] for r in rows]
    data = dict(requests=rows, concurrency=concurrency, duration_s=elapsed,
                ttft_p50_s=median(ttft), ttft_p95_s=percentile(ttft, .95),
                tpot_p50_s=median(r["tpot_s"] for r in rows) if output_tokens>1 else None,
                output_tok_s=output_tokens*len(rows)/elapsed)
    (out / f"{name}.json").write_text(json.dumps(data))
    return data


def prompts(windows, count, length):
    wiki = [token for (dataset, _), ids in windows.items() if dataset == "wiki" for token in ids]
    return [wiki[start:start+length] for i in range(count)
            for start in [(i*257) % (len(wiki)-length+1)]]
