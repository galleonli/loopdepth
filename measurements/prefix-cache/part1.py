"""Serial token-ranking checks for a fixed-depth or request-depth service."""
import argparse
import json
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from common import HERE, fetch, service, stream_request, windows, write_records

sys.path.append(str(HERE.parent / "request-depth"))
from correctness import top_generated, top_prompt

DEPTHS = (1, 2, 3, 5)


def prompt_scores(port, ids, *, depth=None, start=0, salt=None):
    # The native API passes sampling parameters to the worker. The bounded read
    # scores causal rows start..N-2 and samples the last row in the same forward.
    sp = dict(max_tokens=1,temperature=0,ignore_eos=True,logprobs=2,prompt_logprobs=2)
    if depth is not None:
        sp["extra_args"] = {"loop_depth":depth}
    if start:
        sp.update(prompt_logprob_start=start,skip_reading_prefix_cache=False)
    body = dict(model="tml",token_ids=ids,sampling_params=sp,return_token_ids=True)
    if salt:
        body["cache_salt"] = salt
    wall = time.time()
    begin = time.perf_counter()
    with fetch(port,"inference/v1/generate",body) as reply:
        payload = reply.read()
    elapsed = time.perf_counter() - begin
    res = json.loads(payload)
    choice = res["choices"][0]
    usage = res["usage"]
    if list(res["prompt_token_ids"])!=ids or usage["completion_tokens"]!=1:
        raise ValueError("Native response token counts or prompt IDs differ")
    prompt = res["prompt_logprobs"]
    if len(prompt)!=len(ids) or any(r is not None for r in prompt[:start+1]):
        raise ValueError(f"Unexpected native prompt score coverage at row {start}")
    ranked = [top_prompt(score) for score in prompt[start+1:]]
    sample = choice["token_ids"][0]
    generated = choice["logprobs"]["content"][0]["top_logprobs"]
    values = {str(x["token_id"]):x["logprob"] for x in generated}
    ranked.append(top_generated(values,sample))
    request = dict(request_id=res["request_id"],wall_start=wall,first_token_time=wall+elapsed,
                   ttft_s=elapsed,latency_s=elapsed,tpot_s=None,token_offsets_s=[elapsed],token_arrival_s=[wall+elapsed],
                   input_tokens=len(ids),output_tokens=1,token_ids=[sample],
                   cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return request, ranked


def collect(folder, keys, inputs, depths, patched, repeats, port):
    for d in depths:
        directory = folder/f"d{d}"
        directory.mkdir(parents=True,exist_ok=True)
        rows = {(m,i):[] for m in ("prompt","decode") for i in range(1,repeats+1)}
        requests = []
        config = folder.name
        for dataset,window in keys:
            tokens = inputs[dataset,window]
            for mode in ("prompt","decode"):
                for rep in range(1,repeats+1):
                    request_depth = d if patched else None
                    if mode=="prompt":
                        info, ranked = prompt_scores(port,tokens,depth=request_depth)
                        consumed = tokens
                    else:
                        info = stream_request(port,tokens[:128],64,depth=request_depth,extra={"logprobs":2})
                        ranked = [top_generated(scores,t) for scores,t in zip(info.pop("scores"),info["token_ids"],strict=True)]
                        consumed = [tokens[127],*info["token_ids"][:-1]]
                    base = dict(config=config,depth=d,concurrency=1,dataset=dataset,window=window,
                                mode=mode,rep=rep,request_id=info["request_id"])
                    requests.append({**base,**info})
                    for pos,((t1,v1,t2,v2),token) in enumerate(zip(ranked,consumed,strict=True)):
                        rows[mode,rep].append(dict(**base,pos=pos,input_id=token,top1=t1,logp1=v1,top2=t2,logp2=v2))
        for (mode,rep), group in rows.items():
            write_records(directory/f"{mode}-r{rep}",group)
        write_records(directory/"requests",requests)


def read_rows(folder, name):
    files = sorted(folder.glob(f"{name}*.parquet"))
    if not files:
        raise FileNotFoundError(folder/name)
    rows = [row for f in files for row in pq.read_table(f).to_pylist()]
    keys = [(r["dataset"],r["window"],r["pos"]) for r in rows]
    if len(set(keys))!=len(keys):
        raise ValueError(f"Duplicate positions in {folder/name}")
    return dict(zip(keys,rows))


def compare_rankings(reference, other):
    if reference.keys()!=other.keys():
        raise ValueError("Comparison position keys differ")
    counts = Counter(dict(positions=0,id_mismatch=0,logp_bit_mismatch=0,top1_mismatch=0,
                          top2_mismatch=0,logp1_bit_mismatch=0,logp2_bit_mismatch=0,
                          any_mismatch=0,input_id_mismatch=0))
    for key,a in reference.items():
        b = other[key]
        id1, id2 = (a[k]!=b[k] for k in ("top1","top2"))
        lp1, lp2 = (struct.pack("!d",a[k])!=struct.pack("!d",b[k]) for k in ("logp1","logp2"))
        counts.update(positions=1,id_mismatch=int(id1 or id2),logp_bit_mismatch=int(lp1 or lp2),
                      top1_mismatch=int(id1),top2_mismatch=int(id2),logp1_bit_mismatch=int(lp1),
                      logp2_bit_mismatch=int(lp2),any_mismatch=int(id1 or id2 or lp1 or lp2),
                      input_id_mismatch=int(a["input_id"]!=b["input_id"]))
    return dict(counts)


def summarize(base):
    summaries = []
    for d in DEPTHS:
        fixed = base/f"original-d{d}"/f"d{d}"
        for mode in ("prompt","decode"):
            if not list(fixed.glob(f"{mode}-r1*.parquet")):
                continue
            ref = read_rows(fixed,f"{mode}-r1")
            for label,folder,name in [("original-rerun",fixed,f"{mode}-r2"),
                                     *((f"cap{cap}",base/f"patched-max{cap}"/f"d{d}",f"{mode}-r1")
                                       for cap in (3,5) if d<=cap)]:
                if list(folder.glob(f"{name}*.parquet")):
                    if label!="original-rerun":
                        a,b = (json.loads((x.parent/"service.json").read_text()) for x in (fixed,folder))
                        if any(a[k]!=b[k] for k in ("gpu","revision")):
                            raise ValueError("Unpaired hardware or model revision")
                    summaries.append(dict(depth=d,mode=mode,comparison=label,
                                          **compare_rankings(ref,read_rows(folder,name))))
    if not summaries:
        raise ValueError("No completed comparisons")
    write_records(base/"summary",summaries)
    print(json.dumps(summaries))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["original","patched","compare"])
    p.add_argument("--depths",nargs="+",type=int,choices=DEPTHS)
    p.add_argument("--cap",type=int,choices=(3,5),default=5)
    p.add_argument("--limit",type=int,choices=(8,200),default=200)
    p.add_argument("--port",type=int,default=8000)
    a = p.parse_args()
    base = HERE/("part1" if a.limit==200 else "part1-smoke")
    if a.phase=="compare":
        summarize(base)
        return
    ids = windows()
    keys = list(ids)
    if a.limit==8:
        keys = [key for dataset in sorted({k[0] for k in ids}) for key in [k for k in ids if k[0]==dataset][:4]]
    if a.phase=="original":
        for d in a.depths or DEPTHS:
            out = base/f"original-d{d}"
            with service(out,d,a.port):
                collect(out,keys,ids,[d],False,2,a.port)
    else:
        ds = a.depths or [d for d in DEPTHS if d<=a.cap]
        if max(ds)>a.cap:
            p.error("Request depth exceeds the service cap")
        out = base/f"patched-max{a.cap}"
        with service(out,a.cap,a.port,patched=True):
            collect(out,keys,ids,ds,True,1,a.port)


if __name__=="__main__":
    main()
