"""Trace physical prefix hits and allocated pages during isolated requests."""
import json
import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


def ids(groups):
    return [[block.block_id for block in group if not block.is_null] for group in groups]


class PrefixProbe(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.lookup = {}
        self.recorded = set()

    def _get_local_prefix_cache_hit(self,request,max_cache_hit_length=None):
        result = super()._get_local_prefix_cache_hit(request,max_cache_hit_length)
        blocks,n_hit,_,_ = result
        self.lookup[request.request_id] = (n_hit,ids(blocks.blocks))
        return result

    def schedule(self,*args,**kwargs):
        output = super().schedule(*args,**kwargs)
        for rid in output.num_scheduled_tokens:
            if rid in self.recorded:
                continue
            req = self.requests[rid]
            groups = ids(self.kv_cache_manager.get_blocks(rid).blocks)
            n_hit, hits = self.lookup.pop(rid,(0,[[] for _ in groups]))
            src = getattr(req,"loop_prefix_source_depth",None)
            if n_hit and src is None:
                src = req.loop_depth
            row = dict(engine_request_id=rid,salt=req.cache_salt,depth=req.loop_depth,
                       source_depth=src,prompt_tokens=req.num_prompt_tokens,
                       hit_tokens=n_hit,hit_ids=hits,assigned_ids=groups)
            with open(os.environ["LOOPDEPTH_PREFIX_TRACE"],"a") as log:
                print(json.dumps(row),file=log)
            self.recorded.add(rid)
        return output
