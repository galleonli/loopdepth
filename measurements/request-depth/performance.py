"""Time single/dual services on the same GPU, after the full correctness comparison."""
import json
import os
from contextlib import ExitStack

from serving import HERE, fetch, service, windows
from timing import load_test, prompts


def run(out, name, endpoints, ids, concurrencies=(8,32)):
    for c in concurrencies:
        for kind, length, n, count in [("decode",256,64,4*c), ("first",2000,1,4*c)]:
            jobs = [(i, *endpoints[i % len(endpoints)], prompt)
                    for i,prompt in enumerate(prompts(ids, count, length))]
            load_test(out, f"{name}-{kind}-c{c}-warm", jobs[:c], c, min(8,n))
            for rep in (1,2):
                load_test(out, f"{name}-{kind}-c{c}-r{rep}", jobs, c, n)


def main():
    gate = json.loads((HERE/"correctness/comparison.json").read_text())
    if gate["windows"] != 200 or gate["flagged"]:
        raise SystemExit("Full correctness comparison must pass first.")
    ids = windows()
    out = HERE/"performance"
    with service(out/"fixed3", 3, 8000):
        run(out, "fixed3", [(8000,None)], ids)
    with service(out/"max3", 3, 8000, patched=True):
        run(out, "max3-depth3", [(8000,3)], ids)
        run(out, "max3-mixed", [(8000,2),(8000,3)], ids)
        run(out, "max3-depth2", [(8000,2)], ids, (8,))
    with service(out/"fixed2", 2, 8000):
        run(out, "fixed2", [(8000,None)], ids, (8,))
    with service(out/"fixed2-eager", 2, 8000, extra=["--enforce-eager"]):
        run(out, "fixed2-eager", [(8000,None)], ids, (8,))

    dual = out/"dual"
    with ExitStack() as stack:
        try:
            stack.enter_context(service(dual/"d2", 2, 8001, fraction=.47))
            stack.enter_context(service(dual/"d3", 3, 8002, fraction=.47))
        except RuntimeError as exc:
            (dual/"startup.json").write_text(json.dumps(dict(started=False, error=str(exc))))
        else:
            (dual/"startup.json").write_text(json.dumps(dict(started=True)))
            run(out, "dual-mixed", [(8001,None),(8002,None)], ids)

    record = out/"allocation"
    record.mkdir(exist_ok=True)
    # A separate service keeps the scheduler measurement hook out of timed runs.
    trace = record/"blocks.jsonl"
    if trace.exists():
        raise FileExistsError(f"Preserve the preceding allocation run at {trace}")
    os.environ["LOOPDEPTH_ALLOC_LOG"] = str(trace)
    with service(record, 3, 8000, patched=True,
                 extra=["--scheduler-cls","allocation_probe.AllocationProbe"]):
        prompt = prompts(ids,1,1000)[0]
        for depth in (2,3):
            body = dict(model="tml", prompt=prompt, max_tokens=1, add_special_tokens=False,
                        temperature=0, vllm_xargs={"loop_depth":depth})
            with fetch(8000,"v1/completions",body) as response:
                assert json.load(response)["usage"]["prompt_tokens"] == 1000
    stride = json.loads((record/"memory.json").read_text())["bytes_per_block"]
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    final = {}
    for depth in (2,3):
        complete = [r for r in rows if r["depth"] == depth and r["num_computed_tokens"] >= 1000]
        assert len({r["request_id"] for r in complete}) == 1
        blocks = max(r["distinct_blocks"] for r in complete)
        final[depth] = dict(blocks=blocks, physical_bytes=blocks*stride, stride=stride)
    (record/"occupancy.json").write_text(json.dumps(final,indent=2))


if __name__ == "__main__":
    main()
