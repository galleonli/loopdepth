"""Generate and score the two fixed test sets on the rented Linux GPU host."""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from common import HERE, MODEL, REVISION, service, stream_request, write_records

DATA = {
    "HumanEval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  "openai_humaneval/test-00000-of-00001.parquet"),
    "MBPP": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
             "full/test-00000-of-00001.parquet"),
}
CONFIGS = {"off3-c1": ("off", 3, None, 1), "off3-c8": ("off", 3, None, 8),
           "down5to3": ("down", 3, 5, 8), "full2to3": ("full", 3, 2, 8),
           "full1to3": ("full", 3, 1, 8), "off2-c8": ("off", 2, None, 8),
           "down3to2": ("down", 2, 3, 8)}

def program_from(text, row):
    blocks = re.findall(r"```(?:python3?|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
    code = "\n\n".join(blocks) if blocks else re.sub(r"^\s*```(?:python3?|py)?\s*\n?", "", text)
    if "entry_point" in row and not re.search(r"\bdef\s+" + re.escape(row["entry_point"]) + r"\s*\(", code):
        return row["prompt"] + "\n" + code.rstrip() + "\n"
    return code.strip() + "\n"

def judge(program, tests):
    command = ["/usr/bin/python3", "-I", "-B", str(HERE/"judge.py")]
    try:
        result = subprocess.run(command, input=json.dumps(dict(program=program, tests=tests)),
                                text=True, timeout=15, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, env={"PATH":"/usr/bin:/bin", "JUDGE_ROOT":os.environ["JUDGE_ROOT"]})
        return result.returncode == 0, result.stderr[-200:].strip() or (f"exit_{result.returncode}" if result.returncode else "")
    except subprocess.TimeoutExpired:
        return False, "timeout"

def load_data():
    cases = []
    for dataset, (name, revision, filename) in DATA.items():
        file = hf_hub_download(name,filename,revision=revision,repo_type="dataset")
        rows = pq.read_table(file).to_pylist()
        assert len(rows) == (164 if dataset == "HumanEval" else 500)
        for row in rows:
            if dataset == "HumanEval":
                query = row["prompt"]
                tests = row["test"]+"\ncheck("+row["entry_point"]+")\n"
            else:
                query = row["text"]+"\n\nExamples:\n"+"\n".join(row["test_list"])
                tests = (row.get("test_setup_code") or "")+"\n"+"\n".join(row["test_list"])
            cases.append((dataset, row, query, tests))
    return cases

def template(tokenizer, messages):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            reasoning_effort="none")
    if hasattr(encoded,"keys"):
        encoded = encoded["input_ids"]
    return list(encoded)

def run_config(config, cap, tokenizer, common, prefix, cases, smoke):
    mode, depth, seed, concurrency = CONFIGS[config]
    out = HERE/("smoke-code" if smoke else "code")/config
    out.mkdir(parents=True,exist_ok=True)
    text_marker = tokenizer.convert_tokens_to_ids("<|content_text|>")
    end_marker = tokenizer.convert_tokens_to_ids("<|end_message|>")
    def solve(item):
        dataset,row,prompt,tests = item
        key = str(row["task_id"])
        ids = template(tokenizer, common+[dict(role="user", content=prompt)])
        assert ids[:len(prefix)] == prefix
        salt = f"code-{config}-{dataset}-{key.rsplit('/', 1)[-1]}"
        extra = dict(ignore_eos=False)
        prime = None
        if seed is not None:
            # A namespace per problem keeps previous target-depth programs from
            # replacing the requested donor in later queries of the same prefix.
            extra["cache_salt"] = salt
            prime = stream_request(8000,prefix,1,depth=seed,extra={"cache_salt":salt})
        budget = 4096 - len(ids)
        trace = stream_request(8000,ids,budget,depth=depth,extra=extra)
        generated = trace["token_ids"]
        text = tokenizer.decode(generated, skip_special_tokens=False)
        final = ""
        if text_marker in generated:
            answer = generated[generated.index(text_marker) + 1:]
            if end_marker in answer:
                answer = answer[:answer.index(end_marker)]
            final = tokenizer.decode(answer, skip_special_tokens=True)
        code = program_from(final, row) if final.strip() else ""
        passed, error = judge(code, tests) if code else (False, "no_final_text")
        base = dict(config=config,dataset=dataset,problem=key,concurrency=concurrency)
        if prime is not None:
            prime.update(base,depth=seed,role="prime")
        trace.update(base,depth=depth,role="target")
        score = dict(**base,depth=depth,seed_depth=seed,passed=passed,error=error,
                     program=code,generation=text,final_text=final,max_output_tokens=budget,
                     at_budget=len(generated)==budget,has_final_text=bool(final.strip()),
                     prompt_tokens=len(ids),prefix_tokens=len(prefix),
                     cached_tokens=trace.get("cached_tokens"),output_tokens=trace["output_tokens"])
        return score,[r for r in [prime,trace] if r is not None]
    with service(out/"service",cap,8000,patched=True,mode=mode,prefix=True):
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for start in range(0,len(cases),32):
                chunk = out/f"shard-{start:04d}"
                if (chunk/"complete").exists():
                    continue
                batch = list(pool.map(solve,cases[start:start+32]))
                write_records(chunk/"scores",[x for x,_ in batch])
                write_records(chunk/"requests",[r for _,rs in batch for r in rs])
                (chunk/"complete").touch()
                print(config,start+len(batch),len(cases),flush=True)
    summarize(out, config, len(cases))


def summarize(out, config, expected):
    _, depth, seed, concurrency = CONFIGS[config]
    scores = [row for file in sorted(out.glob("shard-*/scores*.parquet"))
              for row in pq.read_table(file).to_pylist()]
    assert len(scores)==expected and len({(r["dataset"],r["problem"]) for r in scores})==expected
    counts = []
    for dataset in DATA:
        rows = [r for r in scores if r["dataset"]==dataset]
        counts.append(dict(config=config,dataset=dataset,depth=depth,seed_depth=seed,
                           concurrency=concurrency,passed=sum(r["passed"] for r in rows),total=len(rows),
                           at_budget=sum(r["at_budget"] for r in rows),
                           no_final=sum(not r["has_final_text"] for r in rows)))
    (out/"summary.json").write_text(json.dumps(counts,indent=2))

def rescore(config, cases, smoke):
    out = HERE/("smoke-code" if smoke else "code")/config
    tests = {(dataset, str(row["task_id"])): body for dataset, row, _, body in cases}
    for file in sorted(out.glob("shard-*/scores.parquet")):
        rows = pq.read_table(file).to_pylist()
        for row in rows:
            program = row["program"]
            row["passed"], row["error"] = (judge(program, tests[row["dataset"], row["problem"]])
                                             if program else (False, "no_final_text"))
        write_records(file.with_suffix(""), rows)
    summarize(out, config, len(cases))


def main():
    if sys.platform!="linux" or not (Path(os.environ["JUDGE_ROOT"])/".ready").is_file():
        raise SystemExit("GPU host only")
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["prepare","grade-check","grade-references","run","rescore"])
    parser.add_argument("--configs",nargs="+",choices=CONFIGS,default=list(CONFIGS))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    cases=load_data()
    if args.phase=="grade-check":
        for dataset,row,_,tests in [cases[0],cases[164]]:
            expected = row["prompt"]+row["canonical_solution"] if dataset=="HumanEval" else row["code"]
            assert judge(expected,tests)[0],(dataset,judge(expected,tests))
            assert not judge("raise ValueError()",tests)[0]
        print("canonical and failing controls passed");return
    if args.phase=="grade-references":
        counts = {dataset: 0 for dataset in DATA}
        for dataset,row,_,tests in cases:
            expected = row["prompt"]+row["canonical_solution"] if dataset=="HumanEval" else row["code"]
            passed, error = judge(expected, tests)
            if not passed:
                raise ValueError((dataset, row["task_id"], error))
            counts[dataset] += 1
        (HERE/"judge-reference-check.json").write_text(json.dumps(counts, indent=2))
        return
    if args.smoke:
        cases=cases[:2]+cases[164:166]
    if args.phase=="rescore":
        for config in args.configs:
            rescore(config, cases, args.smoke)
        return
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    examples=json.loads(Path(os.environ["CODE_EXAMPLES_JSON"]).read_text())
    # Pick complete demonstrations nearest 1500 tokens, preserving turn boundaries.
    candidates=[]
    for n in range(3,len(examples)+1,2):
        messages=examples[:n]
        ids=template(tok,messages)
        candidates.append((abs(len(ids)-1500),messages,ids))
    _,common,prefix=min(candidates,key=lambda x:x[0])
    (HERE/"code-prefix.json").write_text(json.dumps(dict(messages=common,ids=prefix,token_count=len(prefix)),indent=2))
    if args.phase=="prepare":
        print("prefix",len(prefix),"problems",len(cases));return
    for config in args.configs:
        run_config(config,5,tok,common,prefix,cases,args.smoke)

if __name__=="__main__":
    main()
