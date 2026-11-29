"""Paired prompt/decode rankings, allocator snapshots and prefix regressions."""
import argparse
import json
import os
import random
import struct
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

from dialogue import HERE, warmup
from stage5_service import service, stream_request, windows, write_records
from importlib.util import module_from_spec, spec_from_file_location
_spec = spec_from_file_location('stage3_rankings', HERE.parent/'prefix-cache/part1.py')
_stage3 = module_from_spec(_spec)
_spec.loader.exec_module(_stage3)
prompt_scores, top_generated = _stage3.prompt_scores, _stage3.top_generated
import pyarrow.parquet as pq

DEPTHS=(1,2,3,5)
ROOT=HERE/"b-service"


def rankings(key, ids, d, mode, c, dynamic, config):
    depth = d if dynamic else None
    if mode=="prompt":
        req, ranks = prompt_scores(8000,ids,depth=depth)
        inputs = ids
    else:
        req = stream_request(8000,ids[:128],64,depth=depth,extra={"logprobs":2})
        ranks = [top_generated(scores,token) for scores,token in zip(req.pop("scores"),req["token_ids"],strict=True)]
        inputs = [ids[127],*req["token_ids"][:-1]]
    base = dict(dataset=key[0],window=key[1],config=config,depth=d,concurrency=c,phase=mode)
    rows = [dict(**base,pos=i,input_id=t,top1=a,logp1=x,top2=b,logp2=y,request_id=req["request_id"])
            for i,(t,(a,x,b,y)) in enumerate(zip(inputs,ranks,strict=True))]
    return {**req,**base},rows


def collect(dynamic, d):
    name="merged" if dynamic else f"fixed{d}"
    root=ROOT/name
    pool_ids=windows()
    keys=sorted(pool_ids)
    assigned=keys.copy()
    random.Random(20261126).shuffle(assigned)
    assignment={key:DEPTHS[i%4] for i,key in enumerate(assigned)}
    kwargs = dict(batching="merged" if dynamic else "sliced",mixed=dynamic)
    with service(root/"service",d,8000,**kwargs,record_blocks=dynamic,
                 probe="stage5_probe.DepthTrace" if dynamic else None):
        for phase in ("prompt","decode"):
            for c in (1,8):
                depths=DEPTHS if dynamic and c==1 else (d,)
                for single in depths:
                    selected=keys
                    def issue(key):
                        dep=assignment[key] if dynamic and c==8 else single
                        return rankings(key,pool_ids[key],dep,phase,c,dynamic,name)
                    out=root/f"{phase}-c{c}-d{single}"
                    if (out/"complete").exists():continue
                    with ThreadPoolExecutor(max_workers=c) as executor:
                        warmup(out/"warm",[root/"service"],lambda n:[r for r,_ in executor.map(issue,selected[:8])])
                        data=list(executor.map(issue,selected))
                    write_records(out/"requests",[r for r,_ in data])
                    write_records(out/"positions",[r for _,seq in data for r in seq])
                    (out/"complete").touch()


def prefix(merged):
    root=ROOT/("prefix-merged" if merged else "prefix-base")
    ids=windows()
    with service(root/"service",5,8000,mixed=True,mode="full",prefix=True,
                 batching="merged" if merged else "sliced"):
        for j,k in ((3,3),(2,3),(5,3)):
            out=root/f"j{j}-k{k}"
            if (out/"complete").exists():continue
            def issue(key):
                salt=uuid.uuid4().hex
                tokens=ids[key]
                base=dict(dataset=key[0],window=key[1],source_depth=j,target_depth=k,concurrency=1,
                          config=root.name)
                donor=stream_request(8000,tokens[:128],1,depth=j,extra={"cache_salt":salt})
                target,ranks=prompt_scores(8000,tokens,depth=k,start=128,salt=salt)
                if not target["cached_tokens"]:
                    raise ValueError(f"Expected prefix hit: {(key,j,k)}")
                pos=[dict(**base,depth=k,pos=i,input_id=tokens[i],top1=a,logp1=x,top2=b,logp2=y)
                     for i,(a,x,b,y) in enumerate(ranks,128)]
                return [{**donor,**base,"depth":j,"role":"donor"},{**target,**base,"depth":k,"role":"target"}],pos
            warmup(out/"warm",[root/"service"],lambda n:[r for key in list(ids)[:4] for r in issue(key)[0]])
            packs=[issue(key) for key in ids]
            write_records(out/"requests",[r for rs,_ in packs for r in rs])
            write_records(out/"positions",[r for _,ps in packs for r in ps])
            (out/"complete").touch()


def positions(out):
    files=sorted(out.glob("positions*.parquet"))
    if not files: raise FileNotFoundError(out)
    result={}
    for f in files:
        for row in pq.read_table(f).to_pylist():
            key=row["dataset"],row["window"],row["pos"]
            if key in result:
                raise ValueError(f"Duplicate position {key} in {out}")
            result[key]=row
    return result


def compare():
    from collections import Counter
    summary=Counter()
    def count(label,phase,refs,tests,depth=None):
        if depth is not None:
            tests={key:r for key,r in tests.items() if r["depth"]==depth}
        per_window=256 if phase=="prompt" else 64 if phase=="decode" else 128
        window_count=50 if label in ("g-mixed","g-noise-matched") else 200
        if len(tests)!=per_window*window_count or not tests.keys()<=refs.keys():
            raise ValueError(f"Missing paired positions for {label}, {phase}, {depth}: {len(tests)}")
        if len({key[:2] for key in tests})!=window_count:
            raise ValueError("Unexpected paired window count")
        for key,r in tests.items():
            a=refs[key]
            margin=a["logp1"]-a["logp2"]
            band="0" if margin==0 else "(0,0.125]" if margin<=.125 else "(.125,.375]" if margin<=.375 else ">.375"
            bits=any(struct.pack("!d",r[f])!=struct.pack("!d",a[f]) for f in ("logp1","logp2"))
            ids=r["top1"]!=a["top1"] or r["top2"]!=a["top2"]
            metrics={"positions":1,"top1_diff":int(r["top1"]!=a["top1"]),"top2_ids_diff":int(ids),
                     "logp_bits_diff":int(bits),"input_diff":int(r["input_id"]!=a["input_id"])}
            for metric,value in metrics.items():
                summary[label,phase,r["depth"],band,metric]+=value
    for d in DEPTHS:
        for phase in ("prompt","decode"):
            fixed=ROOT/f"fixed{d}"
            f1=positions(fixed/f"{phase}-c1-d{d}")
            f8=positions(fixed/f"{phase}-c8-d{d}")
            count("e",phase,f1,positions(ROOT/"merged"/f"{phase}-c1-d{d}"))
            count("g-noise",phase,f1,f8)
            mixed=positions(ROOT/"merged"/f"{phase}-c8-d5")
            matched={key:f8[key] for key,row in mixed.items() if row["depth"]==d}
            count("g-noise-matched",phase,f1,matched)
            count("g-mixed",phase,f8,mixed,d)
    for j,k in ((3,3),(2,3),(5,3)):
        pair=f"j{j}-k{k}"
        count("f",pair,positions(ROOT/"prefix-base"/pair),positions(ROOT/"prefix-merged"/pair))
    blocks_file=ROOT/"merged/service/blocks.jsonl"
    with blocks_file.open() as reader:
        blocks=[json.loads(line) for line in reader]
    shallow=[r for r in blocks if r["depth"]==2 and r["min_depth"]>2]
    if not shallow or any(r["block_ids"] for r in shallow):
        raise ValueError("No shallow mixed decode verified, or forbidden blocks allocated")
    write_records(ROOT/"allocation",blocks)
    rows=[dict(test=a,phase=b,depth=d,margin=band,metric=m,value=n)
          for (a,b,d,band,m),n in sorted(summary.items())]
    write_records(ROOT/"summary",rows)
    if any(r["value"] for r in rows if r["test"] in ("e","f") and r["metric"]!="positions"):
        raise ValueError("Serial bitwise gate failed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fixed","merged","prefix-base","prefix-merged","compare"])
    p.add_argument("--depth",type=int,default=5)
    args=p.parse_args()
    if args.mode=="compare":compare()
    elif args.mode.startswith("prefix"):prefix(args.mode=="prefix-merged")
    else:collect(args.mode=="merged",args.depth)
