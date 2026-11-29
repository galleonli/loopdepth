"""Fetch pinned public test data and independent published judging controls on Linux."""
import os
import json
import sys
import urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download
if sys.platform != "linux":
    raise SystemExit("Use the GPU host")
LCB="livecodebench/code_generation_lite"
LCB_REV="0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
MATH="HuggingFaceH4/MATH-500"
MATH_REV="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
REF_REV="6ca212e9c2039373f6e5069d37ffa9db66e23736"
CACHE=Path(os.environ["BENCHMARK_DATA"])
CACHE.mkdir(exist_ok=True)


def fetch():
    for repo,rev,files in [(MATH,MATH_REV,["test.jsonl"]),
                           (LCB,LCB_REV,["test.jsonl",*[f"test{i}.jsonl" for i in range(2,7)]])]:
        for file in files:
            path=hf_hub_download(repo,file,repo_type="dataset",revision=rev)
            dest=CACHE/(("math-" if repo==MATH else "lcb-")+file)
            if not dest.exists(): dest.symlink_to(path)
            print(repo,file,flush=True)


if __name__=="__main__":
    source="https://raw.githubusercontent.com/LiveCodeBench/submissions/"+REF_REV+"/DeepSeek-R1-0528/Scenario.codegeneration_10_0.6_eval_all.json"
    target=CACHE/"published-controls.json"
    if not target.exists():
        temp=target.with_suffix(".part")
        urllib.request.urlretrieve(source,temp)
        temp.replace(target)
    j=json.loads(target.read_text())
    print("published records",len(j),list(j[0]),flush=True)
    fetch()
