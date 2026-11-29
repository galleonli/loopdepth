"""Remote-only LiveCodeBench release_v6 pilot and scored runs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from dialogue import HERE, PREVIOUS, warmup
from services import MODEL, REVISION, service, stream_request, write_records
from quality_data import CACHE, grade_code, test_payload
from part3 import extract_code, make_prompt, response
from transformers import AutoTokenizer
import pyarrow.parquet as pq


def cases(limit):
    rows = []
    for f in sorted(CACHE.glob("lcb-test*.jsonl")):
        with f.open() as src:
            for line in src:
                row = json.loads(line)
                if row["difficulty"] in ("medium", "hard"):
                    rows.append((row["question_id"], f.name))
    ids = sorted(k for k, _ in rows)[:limit]
    if len(set(ids)) != limit:
        raise ValueError("Incomplete or duplicate fixed IDs")
    selected = set(ids)
    items = {}
    for name in {f for _, f in rows}:
        with (CACHE/name).open() as src:
            for line in src:
                r = json.loads(line)
                key = r["question_id"]
                if key in selected:
                    items[key] = dict(id=key, level=r["difficulty"], prompt=r["question_content"],
                                      starter=r["starter_code"], tests=test_payload(r))
    return [items[key] for key in ids]


def controls(rows, out):
    refs = {r["question_id"]: r for r in json.loads((CACHE/"published-controls.json").read_text())}
    extra_file = CACHE/"stage5-extra-controls.json"
    extra = json.loads(extra_file.read_text()) if extra_file.exists() else {}
    previous = {}
    for file in (HERE/"a3").glob("controls-*/references.parquet"):
        previous.update({r["problem"]:r for r in pq.read_table(file).to_pylist() if r["passed"]})
    local_hash = hashlib.sha256(Path(os.environ["LCB_EXTRA_CONTROL"]).read_bytes()).hexdigest()
    checked = []
    for r in rows:
        cached = previous.get(r["id"])
        if cached and (r["id"] not in ("3478","3527","3763") or cached["sha256"]==local_hash):
            checked.append(previous[r["id"]])
            continue
        control = refs.get(r["id"], {})
        programs = [s for s, ok in zip(control.get("code_list", []), control.get("graded_list", [])) if ok]
        programs.extend(item["code"] for item in extra.get(r["id"],[]))
        if r["id"] in ("3478","3527","3763"):
            programs.append(Path(os.environ["LCB_EXTRA_CONTROL"]).read_text())
        if r["id"] == "abc368_g":
            programs.insert(0, Path(os.environ["LCB_ABC_CONTROL"]).read_text())
        passed, reason, sha = False, "no_accepted_control", None
        for prog in programs:
            passed, reason = grade_code(r["tests"], prog)
            if passed:
                sha = hashlib.sha256(prog.encode()).hexdigest()
                break
        checked.append(dict(problem=r["id"], level=r["level"], passed=passed, error=reason, sha256=sha))
        if len(checked)%10==0:
            write_records(out/"references", checked)
    write_records(out/"references", checked)
    catalog={}
    for key,row in refs.items():
        for code,ok in zip(row["code_list"],row["graded_list"]):
            if ok:
                catalog[key,hashlib.sha256(code.encode()).hexdigest()]="DeepSeek-R1-0528/Scenario.codegeneration_10_0.6_eval_all.json"
    for key,items in extra.items():
        for item in items:
            catalog[key,hashlib.sha256(item["code"].encode()).hexdigest()]=item["source"]
    for key in ("3478","3527","3763"):
        catalog[key,local_hash]="external control"
    catalog["abc368_g",hashlib.sha256(Path(os.environ["LCB_ABC_CONTROL"]).read_bytes()).hexdigest()]="external control"
    source_rows=[]
    for r in checked:
        source=catalog.get((r["problem"],r["sha256"]))
        if r["passed"] and source is None:raise ValueError(f"Unresolved reference source for {r['problem']}")
        source_rows.append(dict(problem=r["problem"],sha256=r["sha256"],source=source))
    write_records(out/"sources",source_rows)
    if not all(c["passed"] for c in checked):
        raise ValueError("Reference self-check failed; see references.csv")


def main(args):
    root = HERE/"a3"
    root.mkdir(exist_ok=True)
    rows = cases(args.limit)
    control_dir = root/f"controls-{args.limit}"
    control_file = control_dir/"references.parquet"
    if (not control_file.exists() or pq.ParquetFile(control_file).metadata.num_rows!=args.limit
            or not all(pq.read_table(control_file)["passed"].to_pylist())):
        controls(rows, control_dir)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    prompts = {r["id"]:make_prompt(tok,"lcb",r) for r in rows}
    svc = root/("service" if args.limit==20 else f"formal-service-{args.limit}")
    with service(svc, 5, 8000, mixed=True, mode="off", prefix=False, context=65536):
        for d, repeat in ((2,1),(3,1),(5,1),(3,2)):
            out = root / f"d{d}-r{repeat}"
            def issue(row, graded):
                trace = stream_request(8000, prompts[row["id"]], 30000, depth=d, extra={"ignore_eos":False})
                ids = trace["token_ids"]
                trace.pop("token_arrival_s")
                meta = dict(problem=row["id"], config=out.name, depth=d, concurrency=16, repeat=repeat)
                req = dict(**trace, **meta)
                if not graded:
                    return req, None
                final = extract_code(response(tok,ids))
                ok, reason = grade_code(row["tests"],final) if final.strip() else (False, "no_final_answer")
                result = dict(**meta, passed=ok, error=reason, has_final=bool(final.strip()),
                              at_limit=len(ids)==30000, output_tokens=len(ids),
                              generation=tok.decode(ids,skip_special_tokens=False))
                return req, result
            with ThreadPoolExecutor(max_workers=16) as pool:
                warmdir = "warm" if args.limit==20 else "warm-formal"
                warmup(out/warmdir, [svc],
                       lambda n:[r for r,_ in pool.map(lambda q:issue(q,False),rows[:20])])
                remaining = [i for i in range(0,args.limit,20) if not (out/f"from-{i:03d}"/"complete").exists()]
                futures = {i:[pool.submit(issue, row, True) for row in rows[i:i+20]] for i in remaining}
                wave_started = time.monotonic()
                for start in remaining:
                    shard = out/f"from-{start:03d}"
                    if (shard/"complete").exists():
                        continue
                    completed = [f.result() for f in futures[start]]
                    write_records(shard/"requests",[r for r,_ in completed])
                    write_records(shard/"questions",[q for _,q in completed])
                    seconds = time.monotonic()-wave_started
                    if start==0:
                        estimate=seconds*300/len(completed)
                        write_records(shard/"pilot-estimate",[dict(questions=len(completed), depth=d,repeat=repeat,
                                      measured_seconds=seconds,full_seconds=estimate,
                                      full_questions=300, reduced_seconds=estimate*2/3)])
                    (shard/"complete").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit",type=int,choices=[20,200,300],default=20)
    main(p.parse_args())
