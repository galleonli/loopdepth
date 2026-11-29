"""Read actual allocated block IDs from the scheduler after the 1000-token prefill."""
import json
import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class AllocationProbe(AsyncScheduler):
    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        for rid in output.num_scheduled_tokens:
            request = self.requests[rid]
            if request.num_prompt_tokens != 1000:
                continue
            groups = self.kv_cache_manager.get_blocks(rid).blocks
            ids = [[b.block_id for b in group if not b.is_null] for group in groups]
            row = dict(request_id=rid, depth=request.loop_depth, group_ids=ids,
                       prompt_length=request.num_prompt_tokens,
                       num_computed_tokens=request.num_computed_tokens,
                       distinct_blocks=len({i for group in ids for i in group}))
            with open(os.environ["LOOPDEPTH_ALLOC_LOG"], "a") as f:
                print(json.dumps(row), file=f)
        return output
