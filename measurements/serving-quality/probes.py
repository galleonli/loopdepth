"""Read-only scheduler and Triton instrumentation for the stage four services."""
import csv
import json
import os
import threading
import time
from pathlib import Path

from stage1_speed import CacheProfile
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class CompileProbe(CacheProfile):
    def loopdepth_profile(self):
        from triton.runtime.jit import JITFunction
        result = super().loopdepth_profile()
        fn = JITFunction._do_compile
        if getattr(fn, "_stage4", False):
            return result
        file = (Path(os.environ["STAGE4_SERVICE"])/"jit.jsonl").open("a", buffering=1)

        def observed(kernel, *args, **kwargs):
            start = time.time_ns()
            try:
                return fn(kernel, *args, **kwargs)
            finally:
                file.write(json.dumps(dict(start_ns=start, end_ns=time.time_ns(),
                           main=threading.current_thread() is threading.main_thread(),
                           kernel=kernel.__name__))+"\n")
        observed._stage4 = True
        JITFunction._do_compile = observed
        return result


class StepProbe(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        directory = Path(os.environ["STAGE4_SERVICE"])
        self._enable = directory/"steps.enabled"
        self._file = (directory/"steps.csv").open("w", buffering=1)
        self._writer = csv.writer(self._file)
        self._writer.writerow(("start_ns", "end_ns", "wall_ms", "loop_depth",
                               "decode_requests", "prefill_tokens", "scheduled_tokens", "pid"))
        self._pending = {}
        self._fixed_depth = int(os.environ["STAGE4_DEPTH"])

    def schedule(self, *args, **kwargs):
        start = time.time_ns()
        output = super().schedule(*args, **kwargs)
        if output.total_num_scheduled_tokens and self._enable.exists():
            new = output.scheduled_new_reqs
            cached = output.scheduled_cached_reqs
            before = {r.req_id:r.num_computed_tokens for r in new}
            before.update(zip(cached.req_ids, cached.num_computed_tokens))
            prefill = decode = 0
            for req, count in output.num_scheduled_tokens.items():
                prompt = self.requests[req].num_prompt_tokens
                n = min(count, max(0, prompt-before[req]))
                prefill += n
                decode += count > n
            self._pending[id(output)] = (start, output.loop_depth or self._fixed_depth,
                                          decode, prefill, output.total_num_scheduled_tokens)
        return output

    def update_from_output(self, output, *args, **kwargs):
        result = super().update_from_output(output, *args, **kwargs)
        row = self._pending.pop(id(output), None)
        if row:
            end = time.time_ns()
            start, depth, decode, prefill, total = row
            self._writer.writerow((start, end, (end-start)/1e6, depth, decode, prefill,
                                   total, os.getpid()))
        return result
