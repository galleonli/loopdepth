"""Closed and open workloads on the common Stage 5 build."""
import argparse
import json
import os
import statistics
import pyarrow.parquet as pq
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dialogue import HERE, PREVIOUS, warmup
from stage5_service import fetch, service, stream_request, windows, write_records
from part1 import CASES, schedule, summarize

ROOT=HERE/"c"


def wave(jobs, ids, combo, system, concurrency, rate):
    a,b,_=CASES[combo]
    def send(job):
        d=a if system=="all-min" else b if system=="all-max" else job["assigned_depth"]
        req=stream_request(8000,ids[job["dataset"],job["window"]],64,
                           depth=d if system in ("sliced","merged") else None)
        return {**req,**job,"config":system,"combo":combo,"depth":d,"concurrency":concurrency if not rate else None,
                "arrival_rate_rps":rate}
    start=time.time_ns()
    tick=time.monotonic()
    with ThreadPoolExecutor(max_workers=len(jobs) if rate else concurrency) as pool:
        fs=[]
        for job in jobs:
            if rate:time.sleep(max(0,tick+job["arrival_offset_s"]-time.monotonic()))
            fs.append(pool.submit(send,job))
        rows=[f.result() for f in fs]
    return rows,start,time.time_ns()


def run(combo,system,limit_poisson,regression):
    os.environ["STAGE5_TIMING"]="1"
    ids=windows()
    a,b,_=CASES[combo]
    root=ROOT/combo/system
    svc=root/"service"
    cap=5 if regression and system=="merged" else a if system=="all-min" else b
    with service(svc,cap,8000,mixed=system in ("sliced","merged"),
                 batching="merged" if system=="merged" else "sliced",probe="stage5_probe.DepthTrace"):
        for c,load in ([(8,"closed"),(32,"closed")] if regression else [(32,s) for s in
                         (["closed","poisson85"] if limit_poisson else ["closed","poisson50","poisson85"])]):
            out=root/f"{load}-c{c}"
            if (out/"complete").exists():continue
            rate=None
            if load!="closed":
                base=ROOT/combo/"all-max"/"closed-c32"/"rates.json"
                rate=json.loads(base.read_text())["requests_per_s"]*(.5 if load=="poisson50" else .85)
            def jobs(rep):
                rows=schedule(combo,load,rep,ids,rate)
                if regression:
                    for r in rows:r["assigned_depth"]=b
                return rows
            warmup(out/"warm",[svc],lambda n:wave(jobs(-n),ids,combo,system,c,rate)[0])
            throughputs=[]
            for rep in range(1,4 if not rate else 3):
                plan=ROOT/combo/"arrivals"/f"{load}-c{c}-r{rep}"
                if not plan.with_suffix(".parquet").exists():
                    write_records(plan,jobs(rep))
                arrivals=pq.read_table(plan.with_suffix(".parquet")).to_pylist()
                rr,begin,end=wave(arrivals,ids,combo,system,c,rate)
                with fetch(8000,"collective_rpc",{"method":"flush_stage5_steps"}) as reply:
                    reply.read()
                summary=summarize(rr,begin,end)
                shard=out/f"r{rep}"
                write_records(shard/"requests",rr)
                write_records(shard/"summary",summary)
                with (svc/"steps.jsonl").open() as log:
                    steps=[s for line in log if (s:=json.loads(line)) and begin<=s["start_ns"]<=end]
                if not steps:raise ValueError("No worker steps in trial interval")
                write_records(shard/"steps",steps)
                throughputs.append(summary[0]["total_output_tok_s"])
            if not rate and system=="all-max":
                (out/"rates.json").write_text(json.dumps({"requests_per_s":statistics.median(throughputs)/64}))
            (out/"complete").touch()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--skip-poisson50",action="store_true")
    p.add_argument("--skip-35",action="store_true")
    args=p.parse_args()
    for combo in list(CASES):
        if combo=="3-5-90" and args.skip_35:continue
        for system in ("all-max","all-min","sliced","merged"):
            run(combo,system,args.skip_poisson50,False)
    for d in (2,3,5):
        combo=f"d{d}"
        CASES[combo]=(d,d,1.)
        for system in ("all-max","merged"):
            run(combo,system,False,True)
