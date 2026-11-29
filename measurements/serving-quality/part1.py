"""Four serving layouts with common open-loop arrivals and closed-loop clients."""
import argparse
import csv
import json
import random
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from services import HERE, jit_events, percentiles, service, stream_request, warmup, windows, write_records

CASES = {"2-3-50": (2,3,.5), "2-3-90": (2,3,.9), "2-5-90": (2,5,.9), "3-5-90": (3,5,.9)}
SYSTEMS = ("all-max","all-min","mixed","dual")
ROOT = HERE/"part1"
SEED = 20261127


def schedule(combo, load, rep, ids, rate):
    a,b,frac = CASES[combo]
    n = 128 if load=="closed" else 480
    rng = random.Random(f"{SEED}:{combo}:{load}:{rep}")
    depths = [a]*round(n*frac) + [b]*(n-round(n*frac))
    rng.shuffle(depths)
    keys = sorted(ids)
    delay = 0.
    jobs = []
    for i,d in enumerate(depths):
        if i and rate:
            delay += rng.expovariate(rate)
        ds,window = rng.choice(keys)
        jobs.append(dict(index=i, assigned_depth=d, dataset=ds, window=window,
                         arrival_offset_s=delay if rate else None))
    return jobs


def run_wave(combo, system, jobs, ids, rate):
    lo,hi,_ = CASES[combo]
    def send(job):
        d = job["assigned_depth"]
        actual = lo if system=="all-min" else hi if system=="all-max" else d
        port = 8000+d if system=="dual" else 8000
        row = stream_request(port, ids[job["dataset"],job["window"]],64,
                             depth=actual if system=="mixed" else None)
        return dict(**row, **job, config=system, combo=combo, depth=actual, port=port,
                    concurrency=None if rate else 32, arrival_rate_rps=rate)
    start = time.time_ns()
    clock = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(jobs) if rate else 32) as pool:
        futures = []
        for job in jobs:
            if rate:
                time.sleep(max(0,clock+job["arrival_offset_s"]-time.monotonic()))
            futures.append(pool.submit(send,job))
        rows = [f.result() for f in futures]
    end = time.time_ns()
    return rows,start,end


def summarize(rows,start,end):
    seconds = (end-start)/1e9
    total = sum(r["output_tokens"] for r in rows)/seconds
    records = []
    for d in sorted({r["depth"] for r in rows}):
        group = [r for r in rows if r["depth"]==d]
        gaps = [b-a for r in group for a,b in zip(r["token_offsets_s"],r["token_offsets_s"][1:])]
        t50,t95 = percentiles([r["ttft_s"] for r in group])
        i50,i95 = percentiles(gaps)
        records.append(dict(depth=d, requests=len(group), ttft_p50_ms=1000*t50,
                            ttft_p95_ms=1000*t95, interval_p50_ms=1000*i50,
                            interval_p95_ms=1000*i95, total_output_tok_s=total,
                            start_ns=start,end_ns=end))
    return records


def export_steps(folder, services, start, end):
    for port,directory in services.items():
        with (directory/"steps.csv").open() as f:
            selected = [{k:int(v) if k!="wall_ms" else float(v) for k,v in row.items()}
                        for row in csv.DictReader(f) if start<=int(row["start_ns"])<=end]
        if not selected:
            raise ValueError(f"No engine steps for {directory}")
        write_records(folder/f"steps-{port}",selected)


def measure(combo,system):
    lo,hi,frac = CASES[combo]
    base = ROOT/combo/system
    ids = windows()
    base.mkdir(parents=True,exist_ok=True)
    if (base/"complete").exists():
        return
    with ExitStack() as stack:
        services = {}
        for d,p in ([(lo,8000+lo),(hi,8000+hi)] if system=="dual" else [(lo if system=="all-min" else hi,8000)]):
            directory = base/f"service-{p}"
            stack.enter_context(service(directory,d,p,mixed=system=="mixed",
                                        fraction=.47 if system=="dual" else .9,
                                        probe="probes.StepProbe" if system!="all-min" else None))
            services[p]=directory
        flags=[p/"steps.enabled" for p in services.values() if (p/"steps.csv").exists()]
        for load in ("closed","poisson50","poisson85"):
            out = base/load
            out.mkdir(exist_ok=True)
            if (out/"complete").exists(): continue
            rate = None
            if load!="closed":
                cal = ROOT/combo/"all-max/closed/rates.json"
                if not cal.exists():
                    (out/"skip.txt").write_text("The all-max closed baseline did not clear warm-up.")
                    continue
                rate = json.loads(cal.read_text())["requests_per_s"]*(.5 if load=="poisson50" else .85)
            trace = load=="poisson85" and system!="all-min"
            for flag in flags:
                if trace: flag.touch()
                else: flag.unlink(missing_ok=True)
            def warm(n):
                jobs=schedule(combo,load,-n,ids,rate)
                return run_wave(combo,system,jobs,ids,rate)[0]
            if not warmup(out/"warm",list(services.values()),warm):
                (out/"skip.txt").write_text("Six warm-up passes failed the Triton/TTFT gate.")
                continue
            throughput=[]
            for rep in range(1,4 if load=="closed" else 3):
                jobs=schedule(combo,load,rep,ids,rate)
                schedule_path=ROOT/combo/"arrivals"/f"{load}-{rep}"
                if not schedule_path.with_suffix(".parquet").exists():
                    write_records(schedule_path,jobs)
                rows,start,end=run_wave(combo,system,jobs,ids,rate)
                summaries=summarize(rows,start,end)
                folder=out/f"r{rep}"
                write_records(folder/"requests",rows)
                write_records(folder/"summary",summaries)
                if trace: export_steps(folder,services,start,end)
                throughput.append(summaries[0]["total_output_tok_s"])
            if load=="closed":
                if system=="all-max":
                    (out/"rates.json").write_text(json.dumps(dict(requests_per_s=statistics.median(throughput)/64,
                                                                  output_tok_s=throughput)))
                expected = ({2:1870,3:1400,5:930}[hi if system=="all-max" else lo]
                            if system in ("all-max","all-min") else
                            {"dual":1090,"mixed":1130}[system] if combo=="2-3-50" else None)
                if expected:
                    actual=statistics.median(throughput)
                    check=dict(expected=expected,median=actual,relative=actual/expected-1)
                    if abs(check["relative"])>.2:
                        log=out/"device-during-repeat.csv"
                        with log.open("w") as outlog:
                            mon=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,name,pstate,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu","--format=csv","-lms","200"],stdout=outlog)
                            try:
                                r,s,e=run_wave(combo,system,schedule(combo,load,1,ids,None),ids,None)
                            finally:
                                mon.terminate();mon.wait()
                        write_records(out/"diagnostic-requests",r)
                        check.update(diagnostic_tok_s=summarize(r,s,e)[0]["total_output_tok_s"],
                                     main_compile=len(jit_events(list(services.values()),s,e)),
                                     decision="Repeat on the same device, retain the measured value with the device trace.")
                    (out/"expectation.json").write_text(json.dumps(check,indent=2))
                if combo=="2-3-50" and system=="mixed":
                    for flag in flags: flag.touch()
                    pairs=[]
                    for n in range(3):
                        result={}
                        for mode in (("off","on") if n%2==0 else ("on","off")):
                            for flag in flags:
                                if mode=="on": flag.touch()
                                else: flag.unlink(missing_ok=True)
                            r,s,e=run_wave(combo,system,schedule(combo,load,1,ids,None),ids,None)
                            write_records(out/f"log-overhead-{n+1}-{mode}",r)
                            result[mode]=summarize(r,s,e)[0]["total_output_tok_s"]
                        pairs.append(dict(pair=n+1,**result,delta=result["on"]/result["off"]-1))
                        if n==0 and abs(pairs[0]["delta"])<=.02: break
                    write_records(out/"log-overhead",pairs)
            (out/"complete").touch()
    for directory in services.values():
        csvfile=directory/"steps.csv"
        if csvfile.exists():
            import pyarrow.csv as pc
            import pyarrow.parquet as pq
            pq.write_table(pc.read_csv(csvfile),csvfile.with_suffix(".parquet"),compression="zstd")
    (base/"complete").touch()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--combos",nargs="+",choices=CASES,default=list(CASES))
    p.add_argument("--systems",nargs="+",choices=SYSTEMS,default=SYSTEMS)
    args=p.parse_args()
    for combo in args.combos:
        for system in args.systems:
            print(combo,system,flush=True)
            measure(combo,system)
