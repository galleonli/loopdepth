"""Two-turn sessions with identical token histories up to the depth switch."""
import csv
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from services import (HERE, clear_cache, percentiles, pool_peak, service,
                      stream_request, warmup, windows, write_records)

def session_jobs(ids, length):
    keys = sorted(ids)
    rng = random.Random(20261127+length)
    jobs=[]
    for index in range(40):
        # Use different first windows as well as independent per-session cache namespaces.
        prefix=list(ids[keys[index]])
        while len(prefix)<length+128:
            prefix.extend(ids[rng.choice(keys)])
        jobs.append((index,prefix[:length],prefix[length:length+128]))
    assert len({tuple(tokens) for _,tokens,_ in jobs})==40
    return jobs


def wave(mode, length, j, k, jobs, rep):
    clear_cache(8000)
    def run(job):
        index, prompt, suffix=job
        salt=f"s4-{length}-{j}-{k}-{rep}-{index}"
        first=stream_request(8000,prompt,64,depth=j,extra={"cache_salt":salt})
        second_ids=prompt+first["token_ids"]+suffix
        second=stream_request(8000,second_ids,64,depth=k,extra={"cache_salt":salt})
        base=dict(config=mode,source_depth=j,target_depth=k,session=index,L=length,concurrency=8)
        return [dict(**first,**base,turn=1,depth=j),dict(**second,**base,turn=2,depth=k)]
    t0=time.time_ns()
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=[row for pair in pool.map(run,jobs) for row in pair]
    return rows,t0,time.time_ns()


def run(mode):
    root=HERE/"part2"/mode
    if (root/"complete").exists():return
    ids=windows()
    directory=root/"service"
    with service(directory,3,8000,mixed=True,mode=mode,prefix=True,context=32768,
                 probe="pool_probe.PoolProbe"):
        for length in (2000,8000):
            jobs=session_jobs(ids,length)
            for j,k in ((2,3),(3,2),(3,3)):
                out=root/f"L{length}-j{j}-k{k}"
                out.mkdir(parents=True,exist_ok=True)
                if (out/"complete").exists() or (out/"skip.txt").exists(): continue
                if not warmup(out/"warm",[directory],lambda n:wave(mode,length,j,k,jobs,"warm"+str(n))[0]):
                    (out/"skip.txt").write_text("Six session waves failed the warm-up gate.")
                    continue
                rows,start,end=wave(mode,length,j,k,jobs,"measure")
                write_records(out/"requests",rows)
                peak,capacity=pool_peak({8000:directory},start,end)
                second=[r for r in rows if r["turn"]==2]
                hits=[r["cached_tokens"] for r in second]
                p50,p95=percentiles([r["ttft_s"] for r in second])
                mismatch=sum(n!=0 if j!=k and mode=="off" else n<length+64-64 for n in hits)
                s=dict(mode=mode,L=length,source_depth=j,target_depth=k,sessions=len(second),
                       ttft_p50_ms=1000*p50,ttft_p95_ms=1000*p95,
                       prefix_tokens=length+64,hit_tokens_total=sum(hits),hit_min=min(hits),
                       hit_max=max(hits),peak_kv_bytes=peak,allocatable_bytes=capacity,
                       outside_expected=mismatch,start_ns=start,end_ns=end)
                if mismatch:
                    import subprocess
                    s["gpu"]=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.used,memory.total","--format=csv,noheader"],text=True).strip()
                    s["hit_histogram"]=json.dumps(Counter(hits))
                    single,_,_=wave(mode,length,j,k,jobs[:1],"diagnostic")
                    write_records(out/"diagnostic-isolated-session",single)
                    s["isolated_hit"]=single[-1]["cached_tokens"]
                write_records(out/"summary",[s])
                (out/"complete").touch()
    import pyarrow.csv as pc
    import pyarrow.parquet as pq
    f=directory/"pool-events.csv"
    pq.write_table(pc.read_csv(f),f.with_suffix(".parquet"),compression="zstd")
    (root/"complete").touch()

if __name__=="__main__":
    from logging_cost import run as measure_logging
    measure_logging()
    from diagnose_dual import run as diagnose
    diagnose()
    for mode in ("off","full"):run(mode)
