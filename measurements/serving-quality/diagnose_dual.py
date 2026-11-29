"""Recheck a >20% dual-service discrepancy with the preceding phase's client lanes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import subprocess
import sys
import time
from part1 import schedule, run_wave, summarize
from services import HERE, warmup, windows, service, stream_request, write_records
sys.path.append(str(HERE.parent/"request-depth"))
from timing import load_test,prompts

OUT=HERE/"part1/2-3-50/dual/diagnostic-lanes"

def run():
    expect=HERE/"part1/2-3-50/dual/closed/expectation.json"
    if not expect.is_file() or abs(json.loads(expect.read_text())["relative"])<=.2:return
    if (OUT/"complete").exists():return
    ids=windows()
    jobs=schedule("2-3-50","closed",1,ids,None)
    ports={2:8002,3:8003}
    with ExitStack() as stack:
        dirs=[]
        for d,port in ports.items():
            path=OUT/f"service-{port}"
            stack.enter_context(service(path,d,port,mixed=False,fraction=.47,probe="probes.StepProbe"))
            dirs.append(path)
        def wave(mode,count):
            if mode=="shared-queue":
                return run_wave("2-3-50","dual",jobs,ids,None)
            if mode=="fixed-lanes":
                bydepth={d:iter([j for j in jobs if j["assigned_depth"]==d]) for d in (2,3)}
                ordered=[next(bydepth[2+i%2]) for i in range(128)]
                def lane(js):
                    rows=[]
                    for job in js:
                        d=job["assigned_depth"]
                        r=stream_request(ports[d],ids[job["dataset"],job["window"]],64)
                        rows.append(dict(**r,**job,port=ports[d],depth=d,config=mode,concurrency=32))
                    return rows
                begin=time.time_ns()
                with ThreadPoolExecutor(max_workers=32) as pool:
                    rows=[r for batch in pool.map(lane,[ordered[i::32] for i in range(32)]) for r in batch]
                return rows,begin,time.time_ns()
            p=prompts(ids,128,256)
            js=[(i,ports[2+i%2],None,prompt) for i,prompt in enumerate(p)]
            begin=time.time_ns()
            result=load_test(OUT/mode,"native-"+count,js,32,64)
            rows=[]
            for r in result["requests"]:
                r.update(config=mode,concurrency=32,depth=r["port"]-8000,output_tokens=64,
                         first_token_time=r["wall_start"]+r["ttft_s"])
                rows.append(r)
            return rows,begin,begin+round(result["duration_s"]*1e9)
        for mode in ("shared-queue","fixed-lanes","prior-client"):
            out=OUT/mode
            out.mkdir(exist_ok=True)
            if not warmup(out/"warm",dirs,lambda n:wave(mode,"warm"+str(n))[0]):
                (out/"skip.txt").write_text("Six warm-up passes failed.")
                continue
            for rep in (1,2):
                with (out/f"device-r{rep}.csv").open("w") as f:
                    mon=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,pstate,power.draw,power.limit,clocks.sm,utilization.gpu,clocks_event_reasons.sw_power_cap","--format=csv","-lms","200"],stdout=f)
                    try:r,s,e=wave(mode,"r"+str(rep))
                    finally:mon.terminate();mon.wait()
                write_records(out/f"r{rep}-requests",r)
                write_records(out/f"r{rep}-summary",summarize(r,s,e))
    (OUT/"complete").touch()

if __name__=="__main__":run()
