"""Stage 3 service startup, fixed token windows, measurements and tabular output."""
import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "baseline"
sys.path.append(str(HERE.parent / "graphs-allocation"))
from serving import MODEL, REVISION, fetch, identity, windows


@contextmanager
def service(out, depth, port, *, patched=False, mode="off", prefix=False, extra=(), fraction=.9):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    paths = [str(HERE), str(ROOT)]
    if patched:
        overlay = Path(env["LOOPDEPTH_OVERLAY"]).resolve()
        if not (overlay / "vllm/config/model.py").is_file():
            raise ValueError(f"Missing patched vllm in {overlay}")
        paths.insert(0, str(overlay))
    elif mode != "off":
        raise ValueError("Cross-depth reuse requires the patched service")
    env.update(PYTHONPATH=os.pathsep.join(paths), VLLM_SERVER_DEV_MODE="1",
               NVIDIA_TF32_OVERRIDE="0", HF_HUB_OFFLINE="1")
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL,
           "--revision", REVISION, "--served-model-name", "tml", "--host", "127.0.0.1",
           "--port", str(port), "--worker-extension-cls", "stage1_speed.CacheProfile",
           "--max-model-len", "4096", "--max-num-seqs", "32", "--enable-prompt-tokens-details",
           "--gpu-memory-utilization", str(fraction),
           "--enable-prefix-caching" if prefix else "--no-enable-prefix-caching"]
    if patched:
        cmd += ["--max-loop-passes", str(depth)]
        if mode != "off":
            cmd += ["--loop-prefix-reuse", mode]
    else:
        cmd += ["--hf-overrides", json.dumps({"text_config": {"loop_num_passes": depth}})]
    cmd += list(extra)
    meta = identity()
    inspect = "import torch,transformers,vllm;print(vllm.__file__,vllm.__version__,torch.__version__,transformers.__version__,sep='\\n')"
    meta["libraries"] = subprocess.check_output([sys.executable,"-c",inspect],env=env,text=True)
    if patched and str(overlay) not in meta["libraries"]:
        raise RuntimeError(f"Unexpected engine origin: {meta['libraries']}")
    meta.update(command=cmd, revision=REVISION, mode=mode, prefix=prefix)
    (out/"service.json").write_text(json.dumps(meta,indent=2))
    with (out/"server.log").open("w") as log:
        start = time.monotonic()
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            while proc.poll() is None and time.monotonic() - start < 1800:
                try:
                    with fetch(port,"health",timeout=2):
                        break
                except (urllib.error.URLError,TimeoutError):
                    time.sleep(2)
            else:
                raise RuntimeError(f"Startup failed; see {out/'server.log'}")
            (out/"ready.json").write_text(json.dumps({"seconds":time.monotonic()-start}))
            with fetch(port,"collective_rpc",{"method":"loopdepth_profile"}) as response:
                raw = json.load(response)
            mem = raw["results"][0] if isinstance(raw,dict) else raw[0]
            if mem["depths"] != [depth]:
                raise ValueError(f"Runtime depth mismatch: {mem}")
            (out/"memory.json").write_text(json.dumps(mem,indent=2))
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()


def stream_request(port, token_ids, output_tokens, *, depth=None, extra=None):
    body = dict(model="tml",prompt=token_ids,max_tokens=output_tokens,temperature=0,
                ignore_eos=True,add_special_tokens=False,stream=True,return_token_ids=True,
                return_tokens_as_token_ids=True,stream_options={"include_usage":True})
    if depth is not None:
        body["vllm_xargs"] = {"loop_depth":depth}
    body.update(extra or {})
    ids, offsets, ranks = [], [], []
    usage = request_id = None
    wall = time.time()
    start = time.perf_counter()
    with fetch(port,"v1/completions",body) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]":
                continue
            now = time.perf_counter()-start
            packet = json.loads(line[6:])
            if "error" in packet:
                raise RuntimeError(f"Service returned an SSE error: {packet['error']}")
            request_id = packet["id"]
            if packet.get("usage"):
                usage = packet["usage"]
            for choice in packet["choices"]:
                chunk = choice.get("token_ids") or []
                ids.extend(chunk)
                offsets.extend([now]*len(chunk))
                scores = choice.get("logprobs")
                if scores:
                    ranks.extend(scores["top_logprobs"])
    elapsed = time.perf_counter()-start
    valid_length = len(ids)==output_tokens if body["ignore_eos"] else len(ids)<=output_tokens
    if not valid_length or not usage or usage["completion_tokens"]!=len(ids) or usage["prompt_tokens"]!=len(token_ids):
        raise ValueError(f"Incomplete streamed response {request_id}: {len(ids)} tokens, {usage}")
    result = dict(request_id=request_id,input_tokens=len(token_ids),output_tokens=len(ids),
                  token_ids=ids,wall_start=wall,ttft_s=offsets[0] if offsets else None,latency_s=elapsed,
                  tpot_s=(offsets[-1]-offsets[0])/(len(ids)-1) if len(ids)>1 else None,
                  token_offsets_s=offsets,token_arrival_s=[wall+t for t in offsets],
                  first_token_time=wall+offsets[0] if offsets else None,
                  cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    if ranks:
        result["scores"] = ranks
    return result


def write_records(path, rows):
    """Write the same records to Parquet and CSV, using matched shards under 50 MB."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    table = pa.Table.from_pylist(rows)
    if not table.num_rows:
        raise ValueError(f"No records for {path}")
    chunk_size = 50_000
    idx = part = 0
    while idx < len(rows):
        size = min(chunk_size,len(rows)-idx)
        shard = table.slice(idx,size)
        stream = io.StringIO(newline="")
        csv_out = csv.DictWriter(stream,fieldnames=table.column_names,lineterminator="\n")
        csv_out.writeheader()
        for row in shard.to_pylist():
            csv_out.writerow({k:json.dumps(v,separators=(",",":")) if isinstance(v,(dict,list)) else v
                              for k,v in row.items()})
        text = stream.getvalue().encode()
        buffer = pa.BufferOutputStream()
        pq.write_table(shard,buffer,compression="zstd")
        parquet = buffer.getvalue()
        if max(len(text),len(parquet))>=50_000_000:
            if size==1:
                raise ValueError(f"Single record is larger than 50 MB: {path}")
            chunk_size = size//2
            continue
        suffix = "" if size==len(rows) else f"-{part:03d}"
        (path.parent/f"{path.name}{suffix}.parquet").write_bytes(parquet)
        (path.parent/f"{path.name}{suffix}.csv").write_bytes(text)
        idx += size
        part += 1
