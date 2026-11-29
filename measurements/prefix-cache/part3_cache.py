"""Measure prefix-cache ownership and score the last 128 causal positions."""
import argparse
import json
import os
import uuid

from pyarrow import parquet as pq

from common import HERE, service, stream_request, windows, write_records
from part1 import compare_rankings, prompt_scores, read_rows

PAIRS = [(5,3),(3,2),(2,3),(1,3),(3,3)]
MECHANISM = [(3,2),(5,3),(2,3),(1,3)]


def trace_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def find_trace(traces, salt, length, depth):
    matches = [r for r in traces if (r["salt"] or "").endswith(salt) and
               r["prompt_tokens"]==length and r["depth"]==depth]
    if len(matches)!=1:
        raise ValueError(f"Expected one scheduler lookup for {(salt,length,depth)}, got {len(matches)}")
    return matches[0]


def trace_groups(row):
    for i,(hits,owned) in enumerate(zip(row["hit_ids"],row["assigned_ids"],strict=True)):
        hits_set = set(hits)
        yield dict(group=i,cache_hit_ids=hits,assigned_ids=owned,
                   new_ids=[b for b in owned if b not in hits_set],
                   hit_blocks=len(hits_set),assigned_blocks=len(set(owned)),
                   new_blocks=len(set(owned)-hits_set))


def requests_and_positions(out, mode, port, ids, keys, pairs, mechanism):
    trace = out/"lookup.jsonl"
    os.environ["LOOPDEPTH_PREFIX_TRACE"] = str(trace.resolve())
    # A per-run salt isolates all pairs from past runs and each pair from the next one.
    run_id = uuid.uuid4().hex
    with service(out,5,port,patched=True,mode=mode,prefix=True,
                 extra=["--scheduler-cls","prefix_probe.PrefixProbe"]):
        for j,k in pairs:
            requests, positions = [], []
            pair = f"j{j}-k{k}"
            for dataset,window in keys:
                tokens = ids[dataset,window]
                salt = f"{run_id}-{pair}-{dataset}-{window}"
                base = dict(config=out.name,source_depth=j,target_depth=k,concurrency=1,
                            dataset=dataset,window=window,salt=salt)
                prime = stream_request(port,tokens[:128],1,depth=j,extra={"cache_salt":salt})
                requests.append({**base,**prime,"role":"prime","depth":j})
                if mechanism:
                    use = stream_request(port,tokens,1,depth=k,extra={"cache_salt":salt})
                else:
                    use,ranks = prompt_scores(port,tokens,depth=k,start=128,salt=salt)
                    for pos,(t1,p1,t2,p2) in enumerate(ranks,start=128):
                        positions.append(dict(**base,request_id=use["request_id"],depth=k,pos=pos,
                                              input_id=tokens[pos],top1=t1,logp1=p1,top2=t2,logp2=p2))
                requests.append({**base,**use,"role":"target","depth":k})
            raw = trace_rows(trace)
            block_rows = []
            for row in requests:
                worker = find_trace(raw,row["salt"],row["input_tokens"],row["depth"])
                row["engine_request_id"] = worker["engine_request_id"]
                row["actual_source_depth"] = worker["source_depth"]
                row["scheduler_hit_tokens"] = worker["hit_tokens"]
                if row["cached_tokens"]!=row["scheduler_hit_tokens"]:
                    raise ValueError(f"API and scheduler disagree on cache hits: {row}")
                if mechanism:
                    for group in trace_groups(worker):
                        block_rows.append({k:row[k] for k in ("request_id","dataset","window","role",
                                                              "source_depth","target_depth","depth",
                                                              "actual_source_depth","scheduler_hit_tokens")} |
                                          {"config":out.name,**group})
            write_records(out/pair/"requests",requests)
            if mechanism:
                write_records(out/pair/"groups",block_rows)
            else:
                write_records(out/pair/"positions",positions)

    rows = trace_rows(trace)
    write_records(out/"scheduler-lookups", rows)


def compare(base):
    rows = []
    for j,k in PAIRS:
        pair = f"j{j}-k{k}"
        # In off mode different depths have disjoint prefix keys. Use the
        # cold full-prompt control even for (3,3), whose own prefix hits.
        cold_prefix_depth = {2:3,3:5}[k]
        off = base/"off"/f"j{cold_prefix_depth}-k{k}"
        if not (off/"positions.parquet").exists():
            continue
        fixed = [r for r in pq.read_table(off/"requests.parquet").to_pylist() if r["role"]=="target"]
        if not fixed or any(r["scheduler_hit_tokens"]!=0 for r in fixed):
            raise ValueError(f"Expected an uncached off-k={k} full-prompt reference")
        ref = read_rows(off,"positions")
        for mode in ["off","down","full"]:
            stored = base/mode/pair
            if not (stored/"positions.parquet").exists():
                continue
            meta, original = [json.loads((s.parent/"service.json").read_text()) for s in (stored,off)]
            if any(meta[k]!=original[k] for k in ("gpu","revision")):
                raise ValueError("Unpaired origin in suffix comparison")
            requests = [r for r in pq.read_table(stored/"requests.parquet").to_pylist() if r["role"]=="target"]
            tests = read_rows(stored,"positions")
            rows.append(dict(config=mode,source_depth=j,target_depth=k,windows=len(requests),
                             reference=f"off/j{cold_prefix_depth}-k{k}, zero hits",
                             hits=sum(r["scheduler_hit_tokens"]>0 for r in requests),
                             full_hits=sum(r["scheduler_hit_tokens"]==128 for r in requests),
                             **compare_rankings(ref,tests)))
    write_records(base/"summary",rows)
    print(json.dumps(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["mechanism","suffix","compare"])
    p.add_argument("--mode",choices=["off","down","full"],default="off")
    p.add_argument("--limit",type=int,choices=(8,200),default=200)
    p.add_argument("--stage2b", action="store_true", help="Measure off on the preceding engine")
    p.add_argument("--port",type=int,default=8000)
    a = p.parse_args()
    label = a.mode
    if a.stage2b:
        if a.part != "suffix" or a.mode != "off":
            p.error("--stage2b is an off-mode suffix control")
        os.environ["LOOPDEPTH_OVERLAY"] = os.environ["STAGE2B_OVERLAY"]
        label = "off-stage2b"
    suffix = HERE/("part3b" if a.limit==200 else "part3b-smoke")
    if a.part=="compare":
        compare(suffix)
        return
    ids = windows()
    if a.part=="mechanism":
        requests_and_positions(HERE/"part3a"/a.mode,a.mode,a.port,ids,[next(iter(ids))],MECHANISM,True)
    else:
        keys = list(ids)
        if a.limit==8:
            keys = [k for name in sorted({k[0] for k in ids}) for k in [k for k in ids if k[0]==name][:4]]
        requests_and_positions(suffix/label,a.mode,a.port,ids,keys,PAIRS,False)


if __name__=="__main__":
    main()
