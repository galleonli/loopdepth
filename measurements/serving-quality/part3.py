"""Run preregistered depth comparisons, preserving full output and scoring each final answer."""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from quality_data import CASES, boxed, grade_code, normalize, reference_check
from services import HERE, MODEL, REVISION, clear_cache, service, stream_request, warmup, write_records

ROOT=HERE/"part3"
SYSTEMS={
    "math":"Solve the problem and give your final answer in a LaTeX \\boxed{...}.",
    "lcb":"Solve the programming problem in Python. Give the complete program in one fenced Python code block. Follow the supplied interface, or read from standard input and write to standard output."
}


def make_prompt(tok,ds,row):
    prompt=row["prompt"]
    if ds=="lcb" and row["starter"]:
        prompt+="\n\nUse this starter code:\n```python\n"+row["starter"]+"\n```"
    messages=[dict(role="system",content=SYSTEMS[ds]),dict(role="user",content=prompt)]
    ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,reasoning_effort="none")
    return list(ids["input_ids"] if hasattr(ids,"keys") else ids)


def response(tok,ids):
    text_id=tok.convert_tokens_to_ids("<|content_text|>")
    end_id=tok.convert_tokens_to_ids("<|end_message|>")
    if text_id not in ids:return ""
    final=ids[ids.index(text_id)+1:]
    if end_id in final:final=final[:final.index(end_id)]
    return tok.decode(final,skip_special_tokens=True)



def final_math(text):
    value=boxed(text)
    if value is not None:
        return value,"boxed"
    tail=text.strip().rstrip(".").strip()
    explicit=re.search(r"(?:final answer|answer)\s*(?:is|:|=)\s*(.+?)\s*$",tail,re.I)
    last=explicit.group(1).strip() if explicit else tail.rsplit("\n",1)[-1].strip()
    delimiters=[("$","$"),(r"\(",r"\)"),(r"\[",r"\]")]
    for left,right in delimiters:
        if last.startswith(left) and last.endswith(right) and len(last)>len(left)+len(right):
            return last[len(left):-len(right)].strip(),"delimited"
    if explicit or re.fullmatch(r"[-+]?\d+(?:[./]\d+)?",last):
        return last,"plain"
    return None,"missing"

def extract_code(final):
    blocks=re.findall(r"\x60\x60\x60(?:python3?|py)?[ \t]*\n(.*?)\x60\x60\x60",final,re.S|re.I)
    if blocks:return "\n\n".join(blocks)
    if final.lstrip().startswith(("\x60\x60\x60","def ","from ","import ","class ","for ","while ")):
        return re.sub(r"^\s*\x60\x60\x60(?:python3?|py)?\s*\n?","",final,flags=re.I).strip()
    return ""


def run_config(tok,ds,rows,d,j,name,directory,rep):
    out=directory/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists() or (out/"skip.txt").exists():return
    config_start=time.time()
    mode="full" if j is not None else "off"
    prompts={row["id"]:make_prompt(tok,ds,row) for row in rows}
    if max(map(len,prompts.values()))+8192>32768:raise ValueError("Prompt exceeds context allowance")
    def issue(row,phase,score=True):
        ids=prompts[row["id"]]
        index=rows.index(row)
        salt=f"s4-{directory.name}-{ds}-{name}-{phase}-{index}"
        base=dict(config=name,dataset=ds,problem=row["id"],index=index,concurrency=8,
                  target_depth=d,source_depth=j,mode=mode,repeat=rep,prompt_tokens=len(ids))
        requests=[]
        if j is not None:
            donor=stream_request(8000,ids,1,depth=j,extra={"cache_salt":salt})
            requests.append(dict(**donor,**base,role="donor",depth=j))
        trace=stream_request(8000,ids,8192,depth=d,extra={"ignore_eos":False,"cache_salt":salt})
        requests.append(dict(**trace,**base,role="target",depth=d))
        for r in requests:
            r.pop("token_arrival_s")  # Absolute time is wall_start plus token_offsets_s.
        if not score:return None,requests
        generated=trace["token_ids"]
        final=response(tok,generated)
        if ds=="math":
            answer,method=final_math(final)
            done=answer is not None
            passed=done and normalize(answer)==normalize(row["answer"])
            error="" if passed else "answer_mismatch" if done else "no_final_answer"
        else:
            answer=extract_code(final)
            done=bool(answer.strip())
            method="program" if done else "missing"
            passed,error=(grade_code(json.loads((CASES/row["test_file"]).read_text()),answer)
                          if done else (False,"no_final_answer"))
        result=dict(**base,passed=passed,has_final=done,at_limit=len(generated)==8192,
                    output_tokens=len(generated),cached_tokens=trace["cached_tokens"],
                    hit_below_90=bool(j is not None and trace["cached_tokens"]<.9*len(ids)),
                    answer=answer,extraction=method,has_final_channel=bool(final.strip()),error=error,generation=tok.decode(generated,skip_special_tokens=False))
        return result,requests
    def warm(n):
        clear_cache(8000)
        # Replay the complete problem list at the measured concurrency and output budget.
        with ThreadPoolExecutor(max_workers=8) as pool:
            requests=[]
            for start in range(0,len(rows),16):
                wave=list(pool.map(lambda row:issue(row,"warm"+str(n),False),rows[start:start+16]))
                requests.extend(r for _,rs in wave for r in rs)
                print(name, "warm", n, start+len(wave), len(rows), flush=True)
            return requests
    if not warmup(out/"warm",[directory/"service"],warm):
        (out/"skip.txt").write_text("Six complete benchmark warm-up passes failed the gate.")
        return
    clear_cache(8000)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(rows),16):
            shard=out/f"shard-{start:04d}"
            if (shard/"complete").exists():continue
            batch=list(pool.map(lambda r:issue(r,"record"),rows[start:start+16]))
            write_records(shard/"scores",[r for r,_ in batch])
            write_records(shard/"requests",[t for _,rs in batch for t in rs])
            (shard/"complete").touch()
            print(name,start+len(batch),len(rows),flush=True)
    scored=[r for f in sorted(out.glob("shard-*/scores*.parquet")) for r in pq.read_table(f).to_pylist()]
    assert len(scored)==len(rows) and len({r["problem"] for r in scored})==len(rows)
    summary=dict(config=name,dataset=ds,target_depth=d,source_depth=j,repeat=rep,questions=len(scored),
                 passed=sum(r["passed"] for r in scored),no_final=sum(not r["has_final"] for r in scored),
                 at_limit=sum(r["at_limit"] for r in scored),hit_below_90=sum(r["hit_below_90"] for r in scored),
                 output_tokens=sum(r["output_tokens"] for r in scored))
    summary.update(start_utc_s=config_start, end_utc_s=time.time(), wall_s=time.time()-config_start)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))


def select():
    candidates=[]
    results=[]
    for ds in ("math","lcb"):
        files=[ROOT/"pilot"/f"{ds}-d{d}"/"summary.json" for d in (1,3)]
        if not all(f.is_file() for f in files):
            return dict(selected=None,reason="At least one required pilot failed the warm-up gate.",results=results)
        a,b=[json.loads(f.read_text()) for f in files]
        gap=abs(b["passed"]-a["passed"])
        results.append(dict(dataset=ds,pass1=a["passed"],pass3=b["passed"],gap=gap,
                            no_final3=b["no_final"],eligible=b["no_final"]/b["questions"]<.05))
        if results[-1]["eligible"]:candidates.append((gap,ds))
    selected=max(candidates)[1] if candidates and max(r["gap"] for r in results)>=15 else None
    return dict(selected=selected,results=results,reason="absolute pass-count gap and depth-three final-answer gate")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","select","formal"])
    p.add_argument("--limit",type=int,default=500)
    p.add_argument("--omit-up-five",action="store_true")
    a=p.parse_args()
    if a.stage=="select":
        ROOT.mkdir(exist_ok=True)
        result=select()
        (ROOT/"selection.json").write_text(json.dumps(result,indent=2))
        print(result);return
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    if a.stage=="pilot":
        directory=ROOT/"pilot"
        import subprocess
        import sys
        math_control=ROOT/"data/math-references-150.parquet"
        if not math_control.exists():reference_check("math",150)
        lcb_control=ROOT/"data/lcb-references-150.parquet"
        def verified(file):
            if not file.exists():return False
            data=pq.read_table(file,columns=["passed"]).to_pylist()
            return len(data)==150 and all(row["passed"] for row in data)
        if not verified(math_control):raise RuntimeError("MATH reference check failed")
        control=None
        if not verified(lcb_control):
            # Only code controls run in this low-priority CPU process. Math scoring is already qualified.
            control=subprocess.Popen(["nice","-n","15",sys.executable,"-u",str(HERE/"quality_data.py"),"lcb","--limit","150"])
        try:
            with service(directory/"service",5,8000,mixed=True,prefix=True,mode="off",context=32768):
                for ds in ("math","lcb"):
                    if ds=="lcb":
                        if control is not None and control.wait()!=0:raise RuntimeError("LCB reference check failed")
                        if not verified(lcb_control):raise RuntimeError("Incomplete LCB reference checks")
                    rows=json.loads((CASES/(ds+".json")).read_text())[:150]
                    for d in (1,3):
                        run_config(tok,ds,rows,d,None,f"{ds}-d{d}",directory,1)
        finally:
            if control is not None and control.poll() is None:
                control.terminate()
                control.wait()
        return
    decision=json.loads((ROOT/"selection.json").read_text())
    ds=decision["selected"]
    if ds is None:return
    rows=json.loads((CASES/(ds+".json")).read_text())[:a.limit]
    reference_check(ds,len(rows))
    for mode in ("off","full"):
        directory=ROOT/("formal-"+mode)
        configs=([(None,d,i) for d in (1,2,3,5) for i in range(1,4 if d==3 else 2)]
                 if mode=="off" else [(j,k,1) for j,k in ((5,3),(2,3),(1,3),(3,2),(3,5),(2,5))
                                       if not (a.omit_up_five and k==5)])
        with service(directory/"service",5,8000,mixed=True,prefix=True,mode=mode,context=32768):
            for j,d,i in configs:
                run_config(tok,ds,rows,d,j,f"{ds}-j{j or 0}-d{d}-r{i}",directory,i)

if __name__=="__main__":
    main()
