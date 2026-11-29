"""Read all vocabulary logits for exact worker steps; run on the GPU host."""
import os
import argparse
import json
import time
from pathlib import Path

import torch
from dialogue import HERE, warmup
from stage5_service import fetch, service, windows, write_records

ROOT = HERE/"b-worker"
SCRATCH = Path(os.environ["WORKER_LOGITS_DIR"])


def fixtures(mode, cap, seed):
    src = list(windows().values())
    rows = [src[(8*seed+i)%len(src)] for i in range(12)]
    normal = list(range(8))
    variations = [("uniform",normal,[cap]*8)]
    if mode=="fixed" and cap in (2,3):
        variations.extend([("four",normal[4:],[cap]*4),
                           ("replace",list(range(8,12))+normal[4:],[cap]*8)])
    if mode=="merged":
        variations = [(f"same{d}",normal,[d]*8) for d in (1,2,3,5)]
        variations += [(f"mix{hi}-{lo}",normal,[hi]*4+[lo]*4) for hi,lo in ((5,3),(3,2))]
    return [(f"{mode}-{cap}/{seed}/{name}",[rows[i][:16] for i in indices],
             depths,[rows[i][16] for i in indices]) for name,indices,depths in variations]


def rpc(job, merged):
    name, prompts, depths, teachers = job
    begin = time.time()
    body = {"method":"fixed_batch","args":[json.dumps([name,prompts,depths,teachers,merged])],"timeout":900}
    with fetch(8000,"collective_rpc",body,timeout=900) as reply:
        data = json.load(reply)
    end = time.time()
    return dict(config=name, depths=depths, input_ids=prompts, forced_next_ids=teachers,
                concurrency=len(prompts), wall_start=begin, output_tokens=len(prompts),
                end_time=end, latency_s=end-begin,worker_response=json.dumps(data))


def run(mode, cap):
    root = ROOT/f"{mode}-{cap}"
    with service(root/"service",cap,8000,mixed=mode=="merged",
                 batching="merged" if mode=="merged" else "sliced",worker_probe="worker_probe.WorkerProbe"):
        warmup(root/"warm",[root/"service"],
               lambda n:[rpc(job, mode=="merged") for job in fixtures(mode,cap,0)])
        for seed in range(8):
            write_records(root/f"r{seed}-steps",[rpc(job,mode=="merged") for job in fixtures(mode,cap,seed)])


def compare():
    rows = []
    for seed in range(8):
        cases = [(f"a-d{d}", f"fixed-{d}/{seed}/uniform", f"merged-5/{seed}/same{d}",
                  list(zip(range(8),range(8)))) for d in (1,2,3,5)]
        for hi,lo in ((5,3),(3,2)):
            bases = f"fixed-{lo}/{seed}"
            matched = list(zip(range(4,8),range(4,8)))
            cases.extend([
                (f"b-size-d{lo}", bases+"/uniform", bases+"/four", list(zip(range(4,8),range(4)))),
                (f"b-replace-d{lo}",bases+"/uniform",bases+"/replace",matched),
                (f"c-{hi}-{lo}",bases+"/uniform",f"merged-5/{seed}/mix{hi}-{lo}",matched),
                (f"size-matched-{hi}-{lo}",bases+"/four",f"merged-5/{seed}/mix{hi}-{lo}",
                 list(zip(range(4),range(4,8))))])
        for label, ref, variant, matched in cases:
            for phase in ("prefill","decode"):
                for i,j in matched:
                    a = torch.load(SCRATCH/ref/f"{phase}-{i}.pt",map_location="cpu",weights_only=True)
                    b = torch.load(SCRATCH/variant/f"{phase}-{j}.pt",map_location="cpu",weights_only=True)
                    if a.shape!=b.shape or a.dtype!=b.dtype:
                        raise ValueError("Logit shapes or dtypes differ")
                    errors = torch.where(a==b,0,(a.float()-b.float()).abs())
                    abs_diff, max_token = errors.max(-1)
                    for pos,(x,y) in enumerate(zip(a,b)):
                        token=int(max_token[pos])
                        rows.append(dict(config=label,seed=seed,phase=phase,request=i,position=pos,
                                         ref=ref,variant=variant,dtype=str(x.dtype),vocab=x.numel(),
                                         bit_equal=bool(torch.equal(x.view(torch.uint8),y.view(torch.uint8))),
                                         max_abs=float(abs_diff[pos]),max_error_token=token,
                                         ref_logit_at_max_error=float(x[token]),logit_at_max_error=float(y[token]),
                                         ref_top1=int(x.argmax()),top1=int(y.argmax()),
                                         ref_top1_logit=float(x.max()),top1_logit=float(y.max())))
    write_records(ROOT/"positions",rows)
    failures = []
    comparisons = []
    for phase in ("prefill","decode"):
        for seed in [None,*range(8)]:
            def stats(label):
                group=[r for r in rows if r["config"]==label and r["phase"]==phase
                       and (seed is None or r["seed"]==seed)]
                return len(group),max(r["max_abs"] for r in group),sum(r["top1"]!=r["ref_top1"] for r in group)
            for hi,lo in ((5,3),(3,2)):
                count,error,flips=stats(f"c-{hi}-{lo}")
                nc,ref_error,ref_flips=stats("b-size-d3")
                assert nc==count
                ok=error<=ref_error and flips<=ref_flips
                comparisons.append(dict(phase=phase,seed=seed,depths=f"{hi}/{lo}",positions=count,
                                        max_abs=error,noise_max_abs=ref_error,top1_diff=flips,
                                        noise_top1_diff=ref_flips,within=ok))
                if seed is None and not ok:
                    failures.append((phase,hi,lo))
    write_records(ROOT/"noise-comparisons",comparisons)
    exact=[r for r in rows if r["config"].startswith("a-") or
           (r["config"].startswith("size-matched-") and r["phase"]=="prefill")]
    if any(not r["bit_equal"] for r in exact) or failures:
        raise ValueError(f"Worker comparison gate failed: {failures}")



if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fixed","merged","compare"])
    p.add_argument("--depth",type=int,default=5)
    args=p.parse_args()
    if args.mode=="compare":compare()
    else:run(args.mode,args.depth)
