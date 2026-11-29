"""Shared service startup and fixed stage-1 token windows. Run on the GPU host."""
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "baseline"
MODEL = "thinkingmachines/TML-d24-varloop-research"
REVISION = "91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d"


def windows():
    table = pq.read_table(Path(os.environ["WINDOWS_PARQUET"]),
                          columns=["dataset", "window", "pos", "input_id"])
    by_id = {}
    for row in table.sort_by([("dataset", "ascending"), ("window", "ascending"),
                              ("pos", "ascending")]).to_pylist():
        ids = by_id.setdefault((row["dataset"], row["window"]), [])
        assert row["pos"] == len(ids)
        ids.append(row["input_id"])
    assert len(by_id) == 200 and all(len(v) == 256 for v in by_id.values())
    return by_id


def fetch(port, route, body=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def identity():
    return {"gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                            "--format=csv,noheader"], text=True).strip()}


@contextmanager
def service(out, depth, port, *, patched=False, fraction=.9, extra=()):
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    paths = [str(ROOT), str(HERE), str(HERE.parent / "request-depth")]
    env["LOOPDEPTH_TRACE"] = str((out/"jit.jsonl").resolve())
    if patched:
        overlay = Path(env["LOOPDEPTH_OVERLAY"]).resolve()
        if not (overlay / "vllm/config/model.py").is_file():
            raise ValueError(f"Missing patched vllm package in {overlay}")
        paths.insert(0, str(overlay))
    env.update(PYTHONPATH=os.pathsep.join(paths), VLLM_SERVER_DEV_MODE="1",
               NVIDIA_TF32_OVERRIDE="0", HF_HUB_OFFLINE="1")
    import sys
    # -m uses the service interpreter's wheel together with the chosen overlay.
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL,
           "--revision", REVISION, "--served-model-name", "tml", "--host", "127.0.0.1",
           "--port", str(port), "--worker-extension-cls", "probe.CompileProfile",
           "--max-model-len", "4096", "--max-num-seqs", "32",
           "--gpu-memory-utilization", str(fraction), "--no-enable-prefix-caching"]
    if patched:
        cmd.extend(["--max-loop-passes", str(depth)])
    else:
        cmd.extend(["--hf-overrides", json.dumps({"text_config": {"loop_num_passes": depth}})])
    cmd.extend(extra)
    meta = identity()
    probe = "import torch,transformers,vllm;print(vllm.__file__,vllm.__version__,torch.__version__,transformers.__version__,sep='\\n')"
    meta["libraries"] = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    if patched and str(overlay) not in meta["libraries"]:
        raise RuntimeError(f"Unexpected import location: {meta['libraries']}")
    meta.update(command=cmd, revision=REVISION)
    (out / "service.json").write_text(json.dumps(meta, indent=2))
    with (out / "server.log").open("w") as log:
        started = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with fetch(port, "health", timeout=2):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(2)
            else:
                raise RuntimeError(f"Service startup failed. See {out / 'server.log'}")
            (out/"ready.json").write_text(json.dumps({"seconds": time.monotonic()-started}))
            matches = re.findall(r"Graph capturing finished in ([\d.]+) secs?, took ([\d.]+) GiB",
                                 (out/"server.log").read_text(errors="replace"))
            if matches:
                seconds, gib = map(float, matches[-1])
                (out/"capture.json").write_text(json.dumps(dict(seconds=seconds, graph_gib=gib)))
            with fetch(port, "collective_rpc", {"method": "loopdepth_profile"}) as reply:
                payload = json.load(reply)
                profile = payload["results"][0] if isinstance(payload, dict) else payload[0]
            if profile["depths"] != [depth]:
                raise RuntimeError(f"Unexpected worker depth: {profile}")
            (out / "memory.json").write_text(json.dumps(profile, indent=2))
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
