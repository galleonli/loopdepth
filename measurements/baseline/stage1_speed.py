"""Run the fixed-depth serving measurements on an idle Blackwell GPU."""
import argparse
import copy
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from pathlib import Path

import torch

REVISION = "91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d"
MODEL = "thinkingmachines/TML-d24-varloop-research"


class CacheProfile:
    """Read the running worker's allocation plan without changing model or cache state."""

    def loopdepth_profile(self):
        runner = self.model_runner
        plan = runner.kv_cache_config
        model = runner.get_model()
        depths = {m.config.num_loop_passes for m in model.modules()
                  if type(m).__name__ == "Inkling2LoopModel"}
        config = copy.copy(self.vllm_config)
        config.model_config = copy.copy(config.model_config)
        config.model_config.max_model_len = 1000
        blocks = sum(g.max_allocated_blocks_per_request(config)
                     for g in plan.kv_cache_groups if not g.host_resident)
        stride = runner.extensible_kv_cache.bytes_per_block
        pool = plan.num_blocks * stride
        return dict(depths=sorted(depths), weights_bytes=int(runner.model_memory_usage),
                    cache_pool_bytes=pool, pool_blocks=plan.num_blocks,
                    bytes_per_block=stride, blocks_per_1000=blocks, bytes_per_1000=blocks*stride)


@contextmanager
def server(out, depth, port, fraction):
    log = out / f"server-p{depth}-{port}.log"
    cmd = ["vllm", "serve", MODEL, "--revision", REVISION, "--port", str(port),
           "--host", "127.0.0.1", "--worker-extension-cls", "stage1_speed.CacheProfile",
           "--served-model-name", "tml", "--hf-overrides", json.dumps({"text_config": {"loop_num_passes": depth}}),
           "--no-enable-prefix-caching", "--max-model-len", "4096", "--max-num-seqs", "32",
           "--gpu-memory-utilization", str(fraction)]
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                try:
                    with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=3) as resp:
                        if resp.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(2)
            if proc.poll() is not None:
                raise RuntimeError(f"Service exited with {proc.returncode}. See {log}.")
            req = urllib.request.Request(f"http://127.0.0.1:{port}/collective_rpc",
                                         data=b'{"method":"loopdepth_profile"}',
                                         headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req, timeout=30) as response:
                reply = json.load(response)
            profile = reply["results"][0] if isinstance(reply, dict) else reply[0]
            (out/f"memory-p{depth}-{port}.json").write_text(json.dumps(profile, indent=2))
            if profile["depths"] != [depth]:
                raise RuntimeError(f"Expected {depth} active passes, worker reported {profile['depths']}")
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()


def bench(out, port, name, prompts, generated, concurrency):
    def request(prompt):
        body = dict(model="tml", prompt=prompt, max_tokens=generated, temperature=0,
                    ignore_eos=True, stream=True, return_token_ids=True,
                    add_special_tokens=False, stream_options={"include_usage":True})
        req = urllib.request.Request(f"http://localhost:{port}/v1/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
        start, times, usage = time.perf_counter(), [], None
        with urllib.request.urlopen(req, timeout=600) as stream:
            for line in stream:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                packet = json.loads(line[6:])
                if packet.get("usage"):
                    usage = packet["usage"]
                for choice in packet["choices"]:
                    times.extend([time.perf_counter()] * len(choice.get("token_ids") or []))
        assert len(times) == generated and usage["prompt_tokens"] == len(prompt)
        return {"ttft_s":times[0]-start, "tpot_s":(times[-1]-times[0])/(generated-1) if generated>1 else None}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(request, prompts))
    elapsed = time.perf_counter()-started
    (out/(name+".json")).write_text(json.dumps(dict(requests=rows, duration_s=elapsed,
                     output_tokens_per_s=len(prompts)*generated/elapsed),indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=int, choices=(1, 2, 3, 5))
    p.add_argument("--dual-only", action="store_true")
    p.add_argument("--check-c32", type=int, choices=(1, 2, 3, 5))
    a = p.parse_args()
    if torch.cuda.get_device_capability()[0] not in (10, 12):
        raise RuntimeError("This measurement requires Blackwell.")
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")]))
    data = pq.read_table(a.out.parent/"noise.parquet", columns=["dataset","window","pos","input_id"]).to_pylist()
    wiki = [r["input_id"] for r in sorted(data, key=lambda r:(r["window"],r["pos"])) if r["dataset"]=="wiki"]
    def prompts(count, length):
        return [wiki[p:p+length] for i in range(count) for p in [(i*257)%(len(wiki)-length+1)]]
    if a.check_c32:
        with server(a.out, a.check_c32, 8010, .90):
            # Repeat the full high-concurrency load to quantify the first-run effect.
            for rep in (1, 2):
                bench(a.out, 8010, f"p{a.check_c32}-repeat{rep}-c32", prompts(128, 256), 64, 32)
        return
    for depth in ([] if a.dual_only else [a.depth] if a.depth else [1, 2, 3, 5]):
        with server(a.out, depth, 8000, .90):
            bench(a.out, 8000, f"p{depth}-warmup", prompts(8, 2000), 1, 1)
            bench(a.out, 8000, f"p{depth}-prefill", prompts(32, 2000), 1, 1)
            for concurrency in (1, 8, 32):
                bench(a.out, 8000, f"p{depth}-warmup-c{concurrency}", prompts(concurrency, 256),
                      8, concurrency)
                bench(a.out, 8000, f"p{depth}-decode-c{concurrency}", prompts(max(8, 4*concurrency), 256),
                      64, concurrency)
    if a.depth:
        return
    try:
        with server(a.out, 2, 8001, .47), server(a.out, 3, 8002, .47):
            dual = {"started": True, "memory_fraction_per_service": .47}
    except RuntimeError as e:
        dual = {"started": False, "error": str(e), "memory_fraction_per_service": .47}
    (a.out/"dual.json").write_text(json.dumps(dual, indent=2))


if __name__ == "__main__":
    main()
