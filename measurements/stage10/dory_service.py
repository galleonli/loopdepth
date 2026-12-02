"""Serve Dory using the pinned wheel or one of the two Python overlays."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
from contextlib import contextmanager
from pathlib import Path

from inputs import MODELS, ROOT, S6, S7, S7B, S8, S9
from service import S3, S4, S5, fetch


def rpc(method):
    with fetch(8000, "collective_rpc", {"method": method}) as result:
        reply = json.load(result)
    return (reply["results"] if isinstance(reply, dict) else reply)[0]


@contextmanager
def serve(out, variant, *, invariant=False, pool=None, sync=False):
    out.mkdir(parents=True, exist_ok=True)
    fixed = variant.startswith("fixed")
    loops = int(variant[5]) if fixed else 2
    overlay = Path("/workspace/overlays") / variant
    model, revision = MODELS["dory"]
    overrides = dict(n_recurrent_loops=loops, recurrent_kv_cache_mode="per_loop")
    if not fixed:
        overrides["max_recurrent_loops"] = 4
    paths = [ROOT, S9, S8, S7B, S7, S6, S3, S4, S5, ROOT.parents[1]]
    if not fixed:
        paths.insert(0, overlay)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               STAGE6_SERVICE=str(out), STAGE6_DEPTH=str(loops if fixed else 4),
               VLLM_SERVER_DEV_MODE="1")
    for key in ("VLLM_BATCH_INVARIANT", "VLLM_GPU_SYNC_CHECK"):
        env.pop(key, None)
    if invariant:
        env["VLLM_BATCH_INVARIANT"] = "1"
    if not fixed and not invariant:
        env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    if sync:
        env["VLLM_GPU_SYNC_CHECK"] = "error"
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model,
           "--revision", revision, "--served-model-name", "tml", "--host", "127.0.0.1",
           "--port", "8000", "--hf-overrides", json.dumps(overrides),
           "--reasoning-parser", "nemotron_v3", "--max-model-len", "4096" if invariant else "8600",
           "--max-num-seqs", "64" if invariant else "32", "--gpu-memory-utilization", "0.9",
           "--no-enable-prefix-caching", "--enable-prompt-tokens-details",
           "--worker-extension-cls", "dory_trace.Worker", "--scheduler-cls", "probe_trace.Scheduler"]
    if pool is not None:
        cmd += ["--kv-cache-memory-bytes", str(pool)]
    origin = subprocess.check_output([sys.executable, "-c", "import vllm; print(vllm.__file__)"],
                                     text=True, env=env).strip()
    assert ("site-packages" in origin) if fixed else Path(origin).parent == overlay / "vllm"
    (out/"command.json").write_text(json.dumps(dict(command=cmd, imported_file=origin,
            invariant=invariant, sync=sync, breakable_cudagraph=env.get("VLLM_USE_BREAKABLE_CUDAGRAPH")), indent=2))
    with (out/"server.log").open("a") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            start = time.monotonic()
            while proc.poll() is None and time.monotonic()-start < 1500:
                try:
                    with fetch(8000, "health", timeout=2): break
                except (urllib.error.URLError, TimeoutError): time.sleep(.5)
            else: raise RuntimeError(f"Service failed readiness, process exit {proc.poll()}")
            assert str(rpc("enable_stage6_trace")).lower() == "true"
            cap = int(rpc("usable_pool_bytes"))
            stride = int(rpc("block_stride_bytes"))
            (out/"geometry.json").write_text(json.dumps(dict(usable_pool_bytes=cap, block_bytes=stride,
                    startup_seconds=time.monotonic()-start, groups=rpc("cache_groups")), indent=2))
            yield stride
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
