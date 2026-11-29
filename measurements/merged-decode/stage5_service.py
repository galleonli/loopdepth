"""Launch every service from the pinned overlay and apply the common warm-up gate."""
import csv
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "baseline"
PREV = HERE.parent/"prefix-cache"
sys.path.append(str(PREV))
PRIOR = HERE.parent/'serving-quality'
sys.path.append(str(PRIOR))
from common import MODEL, REVISION, fetch, identity, stream_request, windows, write_records
from workload import percentiles, pool_peak, clear_cache

@contextmanager
def service(out, depth, port, *, mixed, mode="off", prefix=False, fraction=.9, context=4096, probe=None, batching="sliced", record_blocks=False, worker_probe="worker_probe.WorkerProbe"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    overlay = Path(env["LOOPDEPTH_OVERLAY"]).resolve()
    paths = [str(overlay), str(HERE), str(PREV), str(PRIOR), str(ROOT)]
    env.update(STAGE5_RECORD_BLOCKS=str(int(record_blocks)), STAGE4_SERVICE=str(out.resolve()), STAGE4_DEPTH=str(depth),
               STAGE3_POOL_LOG=str((out/"pool-events.csv").resolve()))
    env.update(PYTHONPATH=os.pathsep.join(paths), VLLM_SERVER_DEV_MODE="1",
               NVIDIA_TF32_OVERRIDE="0", HF_HUB_OFFLINE="1")
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL,
           "--revision", REVISION, "--served-model-name", "tml", "--host", "127.0.0.1",
           "--port", str(port), "--worker-extension-cls", worker_probe,
           "--max-model-len", str(context), "--max-num-seqs", "32", "--enable-prompt-tokens-details",
           "--gpu-memory-utilization", str(fraction),
           "--enable-prefix-caching" if prefix else "--no-enable-prefix-caching"]
    if mixed:
        cmd += ["--max-loop-passes", str(depth)]
        if mode != "off":
            cmd += ["--loop-prefix-reuse", mode]
    else:
        cmd += ["--hf-overrides", json.dumps({"text_config": {"loop_num_passes": depth}})]
    if batching == "merged":
        cmd += ["--loop-batching", "merged"]
    if probe:
        cmd += ["--scheduler-cls", probe]
    meta = identity()
    inspect = "import torch,transformers,vllm;print(vllm.__file__,vllm.__version__,torch.__version__,transformers.__version__,sep='\\n')"
    meta["libraries"] = subprocess.check_output([sys.executable,"-c",inspect],env=env,text=True)
    if str(overlay) not in meta["libraries"]:
        raise RuntimeError(f"Unexpected engine origin: {meta['libraries']}")
    meta.update(command=cmd, revision=REVISION, mode=mode, prefix=prefix, mixed=mixed)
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
