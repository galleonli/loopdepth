"""Freeze eligible problems and validate pinned reference answers independently of TML."""
import os
import argparse
import base64
import hashlib
import io
import json
import pickle
import re
import subprocess
import urllib.request
import zlib
from pathlib import Path

from fetch_quality import CACHE, LCB, LCB_REV, MATH, MATH_REV, REF_REV

HERE=Path(__file__).resolve().parent
JUDGE_REV="28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
CASES=CACHE/"cases"


def order(case):
    return hashlib.sha256(("20261127:"+case["id"]).encode()).digest()


def boxed(text):
    for match in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{",text))):
        start=match.end()
        depth=1
        for i in range(start,len(text)):
            depth += (text[i]=="{")-(text[i]=="}")
            if not depth:
                return text[start:i]
    return None


def normalize(text):
    if text is None: return None
    text=text.strip().strip("$").replace(r"\left","").replace(r"\right","")
    text=text.replace(r"\dfrac",r"\frac").replace(r"\tfrac",r"\frac")
    for spacing in (r"\,",r"\!",r"\;",r"\quad",r"\ "):
        text=text.replace(spacing,"")
    return re.sub(r"\s+","",text)


class LiteralOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Expected the benchmark's serialized JSON string")


def test_payload(row):
    try:
        hidden=json.loads(row["private_test_cases"])
    except ValueError:
        raw=zlib.decompress(base64.b64decode(row["private_test_cases"]))
        string=LiteralOnly(io.BytesIO(raw)).load()
        if not isinstance(string,str):
            raise ValueError("Expected JSON text")
        hidden=json.loads(string)
    cases=json.loads(row["public_test_cases"])+hidden
    return dict(inputs=[c["input"] for c in cases],outputs=[c["output"] for c in cases],
                fn_name=json.loads(row["metadata"]).get("func_name"))


def grade_code(payload, code):
    input_data=json.dumps(dict(payload=payload,program=code))
    try:
        proc=subprocess.run(["/usr/bin/python3","-I","-B",str(HERE/"lcb_judge.py")],
                            input=input_data,text=True,capture_output=True,timeout=125,
                            env={"PATH":"/usr/bin:/bin","OPENBLAS_NUM_THREADS":"1", "JUDGE_ROOT":os.environ["JUDGE_ROOT"], "BENCHMARK_DATA":os.environ["BENCHMARK_DATA"]})
    except subprocess.TimeoutExpired:
        return False,"wall_timeout"
    if proc.returncode:
        return False,proc.stderr.strip()[-240:] or f"exit_{proc.returncode}"
    return True,""


def prepare():
    CASES.mkdir(exist_ok=True)
    target=CACHE/"testing_util.py"
    urllib.request.urlretrieve("https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/"+JUDGE_REV+
                               "/lcb_runner/evaluation/testing_util.py",target)
    math=[]
    for line in (CACHE/"math-test.jsonl").open():
        r=json.loads(line)
        if r["level"] in (4,5):
            math.append(dict(id=r["unique_id"],dataset="math",level=r["level"],prompt=r["problem"],
                             answer=r["answer"],solution=r["solution"]))
    published=json.loads((CACHE/"published-controls.json").read_text())
    refs={r["question_id"]:[s for s,ok in zip(r["code_list"],r["graded_list"]) if ok]
          for r in published if r["difficulty"] in ("medium","hard")}
    code=[]
    for f in sorted(CACHE.glob("lcb-test*.jsonl")):
        for line in f.open():
            r=json.loads(line)
            if r["difficulty"] not in ("medium","hard") or not refs.get(r["question_id"]):continue
            key=r["question_id"]
            code.append(dict(id=key,dataset="lcb",level=r["difficulty"],prompt=r["question_content"],
                             starter=r["starter_code"]))
    assert len(math)==262 and len(code)>=500 and len({c["id"] for c in code})==len(code)
    code=sorted(code,key=order)[:500]
    cs={r["id"]:i for i,r in enumerate(code)}
    for f in sorted(CACHE.glob("lcb-test*.jsonl")):
        for line in f.open():
            r=json.loads(line)
            key=r["question_id"]
            if key in cs:
                payload=test_payload(r)
                (CASES/f"tests-{cs[key]}.json").write_text(json.dumps(payload))
                code[cs[key]].update(test_file=f"tests-{cs[key]}.json",references=refs[key])
    for ds,rows in [("math",sorted(math,key=order)),("lcb",code)]:
        (CASES/(ds+".json")).write_text(json.dumps(rows))
        out=HERE/"part3"/"data"
        out.mkdir(parents=True,exist_ok=True)
        listing=[dict(index=i,id=r["id"],level=r["level"],pilot=i<150) for i,r in enumerate(rows)]
        (out/(ds+"-ids.json")).write_text(json.dumps(listing,indent=2))
    (out/"revisions.json").write_text(json.dumps(dict(math=[MATH,MATH_REV],lcb=[LCB,LCB_REV,"release_v6"],
             control_repository=["LiveCodeBench/submissions",REF_REV],judge=["LiveCodeBench/LiveCodeBench",JUDGE_REV],
             lcb_medium_hard=len(refs),lcb_with_accepted_control=sum(bool(v) for v in refs.values())),
             indent=2))


def reference_check(ds,limit):
    from services import write_records
    rows=json.loads((CASES/(ds+".json")).read_text())[:limit]
    output=HERE/"part3/data"/f"{ds}-references-{len(rows)}"
    previous={}
    if output.with_suffix(".parquet").exists():
        import pyarrow.parquet as pq
        previous={r["id"]:r for r in pq.read_table(output.with_suffix(".parquet")).to_pylist() if r["passed"]}
    if limit>150:
        import pyarrow.parquet as pq
        pilot=HERE/"part3/data"/f"{ds}-references-150.parquet"
        if pilot.exists():previous.update({r["id"]:r for r in pq.read_table(pilot).to_pylist() if r["passed"]})
    result=[]
    for index,r in enumerate(rows):
        if r["id"] in previous:
            result.append(previous[r["id"]]);continue
        control=None
        if ds=="math":
            given=normalize(boxed(r["solution"]))
            passed=given==normalize(r["answer"])
            error="" if passed else json.dumps([given,normalize(r["answer"])])
        else:
            payload=json.loads((CASES/r["test_file"]).read_text())
            programs=r["references"]
            if r["id"]=="abc368_g":
                programs=[Path(os.environ["LCB_ABC_CONTROL"]).read_text(),*programs]
            for code in programs:
                passed,error=grade_code(payload,code)
                if passed:
                    control=hashlib.sha256(code.encode()).hexdigest()
                    break
        result.append(dict(index=index,id=r["id"],dataset=ds,passed=passed,error=error,source_sha256=control))
        if index%10==9:write_records(output,result)
    write_records(output,result)
    bad=[r for r in result if not r["passed"]]
    if bad:raise ValueError(f"{ds}: {len(bad)} failed references: {bad[:4]}")
    print("references",ds,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=["prepare","math","lcb"])
    p.add_argument("--limit",type=int,default=150)
    a=p.parse_args()
    if a.cmd=="prepare":prepare()
    else:reference_check(a.cmd,a.limit)
