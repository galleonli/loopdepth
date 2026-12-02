"""Record the ordered rows, token positions and token counts of each offline step."""
import json
import os
import time
from pathlib import Path
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class Scheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = (Path(os.environ["STAGE10_OUT"]) / "steps.jsonl").open("w", buffering=1)
        self.order = {}
        self.admissions = 0

    def add_request(self, request, *args, **kwargs):
        self.order[request.request_id] = self.admissions
        self.admissions += 1
        return super().add_request(request, *args, **kwargs)

    def schedule(self, *args, **kwargs):
        start = time.time_ns()
        out = super().schedule(*args, **kwargs)
        if out.num_scheduled_tokens:
            cached = out.scheduled_cached_reqs
            before = dict(zip(cached.req_ids, cached.num_computed_tokens))
            before.update({r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs})
            visits = [[self.order[rid], before[rid], n] for rid, n in out.num_scheduled_tokens.items()]
            self.trace.write(json.dumps(dict(begin_ns=start, end_ns=time.time_ns(), rows=visits)) + "\n")
        return out
