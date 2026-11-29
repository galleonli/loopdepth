"""Collect accepted controls from the same pinned submissions release on the GPU host."""
import json
from urllib.parse import quote
from urllib.request import urlopen

from dialogue import PREVIOUS
from fetch_quality import CACHE, REF_REV


def main():
    ids=[]
    for file in CACHE.glob("lcb-test*.jsonl"):
        with file.open() as reader:
            for line in reader:
                row=json.loads(line)
                if row["difficulty"] in ("medium","hard"):
                    ids.append(row["question_id"])
    primary=json.loads((CACHE/"published-controls.json").read_text())
    primary_ok={r["question_id"] for r in primary if any(r["graded_list"])}
    selected=set(sorted(ids)[:300])
    missing=selected-primary_ok
    programs={}
    archives = [(name,"1_0.2") for name in ("Gemini-2.5-Pro-06-05","O3 (High)",
                "Gemini-2.5-Pro-05-06","Gemini-2.5-Pro-03-25","Claude-Opus-4 (Thinking)",
                "O4-Mini (High)","Claude-3.7-Sonnet","Claude-Sonnet-4 (Thinking)")]
    archives.extend((name,"10_0.2") for name in ("DeepSeek-R1-Preview","DeepSeek-R1-Lite-Preview",
                    "Claude-3.5-Sonnet-20241022","DeepSeek-V3"))
    for name, suffix in archives:
        file=f"{name}/Scenario.codegeneration_{suffix}_eval_all.json"
        with urlopen("https://raw.githubusercontent.com/LiveCodeBench/submissions/"+REF_REV+"/"+quote(file)) as response:
            archive=json.load(response)
        for row in archive:
            key=row["question_id"]
            if key not in selected:continue
            for code,passed in zip(row["code_list"],row["graded_list"]):
                if passed:
                    programs.setdefault(key,[]).append(dict(source=file,code=code))
    stage=CACHE/"stage5-extra-controls.part"
    stage.write_text(json.dumps(programs))
    stage.replace(CACHE/"stage5-extra-controls.json")
    print("Missing after published controls",sorted(missing-programs.keys()),flush=True)


if __name__=="__main__":main()
