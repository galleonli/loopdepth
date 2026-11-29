"""Record scheduled token counts and physical page IDs on the engine host."""
import json
import os
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class DepthTrace(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.root=Path(os.environ["STAGE4_SERVICE"])
        self.trace=(self.root/"steps.jsonl").open("w",buffering=1)
        self.pending={}
        self.fixed=int(os.environ["STAGE4_DEPTH"])
        self.record_blocks=os.environ.get("STAGE5_RECORD_BLOCKS")=="1"
        self.allocated=set()

    def schedule(self,*args,**kwargs):
        start=time.time_ns()
        out=super().schedule(*args,**kwargs)
        if not out.total_num_scheduled_tokens:
            return out
        cached=out.scheduled_cached_reqs
        before=dict(zip(cached.req_ids,cached.num_computed_tokens))
        before.update({r.req_id:r.num_computed_tokens for r in out.scheduled_new_reqs})
        depths=out.decode_depths or {}
        per_pass=[0]*self.fixed
        decode=prefill=0
        for rid,count in out.num_scheduled_tokens.items():
            req=self.requests[rid]
            d=depths.get(rid,out.loop_depth or self.fixed)
            for p in range(d):per_pass[p]+=count
            n=min(count,max(0,req.num_prompt_tokens-before[rid]))
            decode+=int(count>n)
            prefill+=n
            if self.record_blocks and depths and rid not in self.allocated:
                self.allocated.add(rid)
                groups=self.kv_cache_manager.get_blocks(rid).blocks
                specs=self.kv_cache_manager.kv_cache_config.kv_cache_groups
                with (self.root/"blocks.jsonl").open("a") as f:
                    for i,(group,spec) in enumerate(zip(groups,specs,strict=True)):
                        ids=[b.block_id for b in group if not b.is_null]
                        print(json.dumps(dict(request=rid,depth=d,group=i,min_depth=spec.min_loop_depth,
                                              block_ids=ids,timestamp_ns=start)),file=f)
        self.pending[id(out)]=dict(start_ns=start,pass_tokens=per_pass,scheduled_tokens=out.total_num_scheduled_tokens,
                                   decode_requests=decode,prefill_tokens=prefill,depths=sorted(set(depths.values())) or [out.loop_depth or self.fixed])
        return out

    def update_from_output(self,out,*args,**kwargs):
        result=super().update_from_output(out,*args,**kwargs)
        row=self.pending.pop(id(out),None)
        if row:
            end=time.time_ns()
            row.update(end_ns=end,wall_ms=(end-row["start_ns"])/1e6)
            self.trace.write(json.dumps(row,separators=(",",":"))+"\n")
        return result
