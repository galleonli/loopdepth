"""Export scheduler traces as matching Parquet and size-bounded CSV shards."""
import argparse
import json
import re
from dialogue import HERE
from services import write_records


def export(root):
    for ready in root.rglob("ready.json"):
        service=ready.parent
        log=service/"server.log"
        if not (service/"service.json").is_file() or not log.is_file():
            continue
        text=log.read_text(errors="replace")
        match=re.findall(r"Graph capturing finished[^\n]*?took ([\d.]+) GiB",text)
        sizes=re.findall(r"Capturing CUDA graphs \(FULL\)[^\r\n]*?100%[^\r\n]*?\s(\d+)/\1",text)
        memfile=service/"memory.json"
        profile=json.loads(memfile.read_text()) if memfile.exists() else {}
        write_records(service/"graph-capture",[dict(startup_s=json.loads(ready.read_text())["seconds"],
                      full_graphs=profile.get("full_graphs",int(sizes[-1]) if sizes else None),
                      segment_graphs=profile.get("segment_graphs"),piecewise_graphs=profile.get("piecewise_graphs"),
                      capture_gib=float(match[-1]) if match else None)])
    for file in root.rglob("*.jsonl"):
        if file.name not in ("steps.jsonl","worker-steps.jsonl","jit.jsonl","blocks.jsonl"):continue
        with file.open() as reader:
            buf=[]
            chunk=0
            for line in reader:
                if not line.strip():continue
                buf.append(json.loads(line))
                if len(buf)==10000:
                    write_records(file.parent/f"{file.stem}-chunk{chunk:04d}",buf)
                    chunk+=1
                    buf=[]
            if buf:
                write_records(file.parent/f"{file.stem}-chunk{chunk:04d}",buf)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("section",choices=["a1","a2","a3","b-worker","b-service","c"])
    export(HERE/p.parse_args().section)
