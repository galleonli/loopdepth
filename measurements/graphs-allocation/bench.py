"""Stage 2b comparisons, reusing the stage 2 clients and the original TML token IDs."""
import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from serving import HERE, fetch, service, windows
sys.path.append(str(HERE.parent / "request-depth"))
from correctness import assignments, check_errors, check_prefix_partition, collect
from performance import run
from timing import load_test, prompts


def waves(out, ids, port, d, label, send_depth, counts=(8,32), repetitions=3):
    for c in counts:
        jobs = [(i,port,d if send_depth else None,p) for i,p in
                enumerate(prompts(ids,4*c,256))]
        # Include the first post-readiness wave, including fresh Triton specializations.
        for rep in range(1,repetitions+1):
            name=f"{label}-d{d}-c{c}-r{rep}"
            start=time.time()
            load_test(out,name,jobs,c,64)
            with (out/"intervals.jsonl").open("a") as log:
                print(json.dumps(dict(name=name,start=start,end=time.time())),file=log)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["baseline","steady","old","startup","smoke","check","correct","perf","dual"])
    p.add_argument("--depths",nargs="+",type=int,default=[1,2,3,5])
    p.add_argument("--cap",type=int,default=3)
    p.add_argument("--name",default="final")
    a=p.parse_args()
    ids=windows(); assigned=assignments(ids); keys=list(assigned)
    cor=HERE/"correctness"; perf=HERE/"performance"
    cor.mkdir(exist_ok=True); perf.mkdir(exist_ok=True)
    (cor/"assignment.json").write_text(json.dumps([dict(dataset=x,window=y,depth=assigned[x,y]) for x,y in keys]))
    if a.phase=="baseline":
        for d in a.depths:
            out=cor/f"original-p{d}"
            with service(out,d,8000):
                waves(out,ids,8000,d,"original",False)
                for c in (1,8):
                    for mode in ("prompt","decode"):
                        collect(out,keys,ids,assigned,d,c,mode)
                if d==3:
                    run(perf,"fixed3",[(8000,None)],ids)
    elif a.phase=="steady":
        for d in a.depths:
            out=HERE/f"native-steady-p{d}"
            with service(out,d,8000):
                waves(out,ids,8000,d,"original",False,repetitions=6)
    elif a.phase=="dual":
        with ExitStack() as stack:
            for d,port in [(2,8001),(3,8002)]:
                stack.enter_context(service(perf/"dual"/f"d{d}",d,port,fraction=.47))
            (perf/"dual/startup.json").write_text(json.dumps({"started":True}))
            run(perf,"dual-mixed",[(8001,None),(8002,None)],ids)
    elif a.phase=="old":
        with service(HERE/f"old-max{a.cap}",a.cap,8000,patched=True):
            pass
    elif a.phase=="startup":
        with service(HERE/f"{a.name}-max{a.cap}",a.cap,8000,patched=True): pass
    elif a.phase=="check":
        out=HERE/f"{a.name}-max{a.cap}"
        with service(out,a.cap,8000,patched=True):
            for d in a.depths: waves(out,ids,8000,d,"patched",True,counts=(32,8))
            coverage = []
            for depth in range(1, a.cap + 1):
                body = dict(model="tml", prompt=ids[keys[0]], temperature=0,
                            add_special_tokens=False, ignore_eos=True, return_token_ids=True,
                            max_tokens=4, vllm_xargs={"loop_depth": depth})
                with fetch(8000, "v1/completions", body) as reply:
                    response = json.load(reply)
                tokens = response["choices"][0]["token_ids"]
                assert len(tokens) == 4
                coverage.append(dict(depth=depth, request=response["id"], tokens=tokens))
            (out / "coverage.json").write_text(json.dumps(coverage, indent=2))
    elif a.phase=="smoke":
        out=HERE/"smoke"
        with service(out,5,8000,patched=True,
                     extra=["--enable-prefix-caching","--enable-prompt-tokens-details"]):
            check_errors()
            check_prefix_partition(out, ids[keys[0]])
            for mode in ("prompt","decode"):
                collect(out,keys[:8],ids,assigned,None,8,mode)
    elif a.phase=="correct":
        out=cor/"mixed-max5"
        with service(out,5,8000,patched=True):
            for mode in ("prompt","decode"):
                collect(out,keys,ids,assigned,None,8,mode)
    elif a.phase=="perf":
        with service(perf/"max3",3,8000,patched=True):
            run(perf,"max3-depth3",[(8000,3)],ids)
            run(perf,"max3-mixed",[(8000,2),(8000,3)],ids)


if __name__=="__main__":
    main()
