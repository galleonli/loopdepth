"""Compare the native scheduler to the step-logging scheduler in separate services."""
from pathlib import Path
from part1 import run_wave, schedule, summarize
from services import HERE, service, warmup, windows, write_records

def run():
    root=HERE/"part1/logging-cost"
    if (root/"complete").exists():return
    ids=windows()
    records=[]
    for mode in ("native","recorded"):
        folder=root/mode
        index=folder/"service-8000"
        index.mkdir(parents=True,exist_ok=True)
        if mode=="recorded":(index/"steps.enabled").touch()
        with service(index,3,8000,mixed=True,probe="probes.StepProbe" if mode=="recorded" else None):
            def wave(rep):
                return run_wave("2-3-50","mixed",schedule("2-3-50","closed",rep,ids,None),ids,None)
            if not warmup(folder/"warm",[index],lambda n:wave(-n)[0]):
                (folder/"skip.txt").write_text("Six full warm-up passes failed.")
                continue
            for rep in (1,2,3):
                rows,start,end=wave(rep)
                write_records(folder/f"r{rep}-requests",rows)
                records.append(dict(scheduler=mode,repeat=rep,output_tok_s=summarize(rows,start,end)[0]["total_output_tok_s"]))
    if records:write_records(root/"summary",records)
    (root/"complete").touch()
