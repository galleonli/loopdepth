"""Exact step fixtures on an idle worker. The service is dedicated to these RPCs."""
import math
import json
import os
import re
import time
from collections import deque
from pathlib import Path

import torch
from probes import CompileProbe
from vllm import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput


class WorkerProbe(CompileProbe):
    def loopdepth_profile(self):
        profile = super().loopdepth_profile()
        manager = self.model_runner.cudagraph_manager
        graphs = manager.graphs
        wrapper = manager.breakable_cg_runner
        pieces = [e.capture for e in wrapper.entries.values() if e.capture] if wrapper else []
        profile.update(full_graphs=len(graphs),piecewise_descriptors=len(pieces),
                       piecewise_graphs=sum(p.num_graphs for p in pieces),
                       segment_graphs=sum(getattr(d,"loop_segment",None) is not None for d in graphs))
        if os.environ.get("STAGE5_TIMING") == "1" and not getattr(self,"_stage5_timing",False):
            self._stage5_timing = True
            self._install_timing()
        return profile

    def _install_timing(self):
        runner = self.model_runner
        original = runner.execute_model
        pending = deque()
        file = (Path(os.environ["STAGE4_SERVICE"])/"worker-steps.jsonl").open("w",buffering=1)
        fixed = int(os.environ["STAGE4_DEPTH"])
        def flush(all_steps=False):
            if all_steps and pending:
                pending[-1][1].synchronize()
            while pending and pending[0][1].query():
                begin,end,row = pending.popleft()
                row["gpu_stream_ms"] = begin.elapsed_time(end)
                file.write(json.dumps(row,separators=(",",":"))+"\n")
        def traced(step,*args,**kwargs):
            flush()
            begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            wall=time.time_ns()
            begin.record()
            result=original(step,*args,**kwargs)
            end.record()
            state=runner.execute_model_state
            if state is not None and step.total_num_scheduled_tokens:
                counts=step.num_scheduled_tokens
                depths=step.decode_depths or {}
                passes=[sum(n for rid,n in counts.items() if depths.get(rid,step.loop_depth or fixed)>=p)
                        for p in range(1,fixed+1)]
                batch=state.input_batch
                pending.append((begin,end,dict(start_ns=wall,host_end_ns=time.time_ns(),
                                requests=batch.req_ids,pass_tokens=passes,
                                num_tokens=batch.num_tokens,batch_slots=batch.num_tokens_after_padding,
                                segmented=bool(depths),scheduled_per_request=[counts[rid] for rid in batch.req_ids])))
            return result
        runner.execute_model=traced
        self._stage5_flush=flush

    def flush_stage5_steps(self):
        self._stage5_flush(True)
        return True

    @torch.inference_mode()
    def fixed_batch(self, encoded):
        name, prompts, depths, teacher_tokens, merged = json.loads(encoded)
        if not re.fullmatch(r"(?:fixed|merged)-(?:1|2|3|5)/[0-7]/[a-z0-9-]+", name):
            raise ValueError("Invalid fixture name")
        if len(prompts) not in (4,8) or any(len(p)!=16 for p in prompts):
            raise ValueError("Invalid fixed batch dimensions")
        runner = self.model_runner
        model = runner.get_model()
        out = Path(os.environ["WORKER_LOGITS_DIR"]) / name
        out.mkdir(parents=True, exist_ok=True)
        ids = [f"fixture-{i}" for i in range(len(prompts))]
        groups = runner.kv_cache_config.kv_cache_groups
        next_page = 1
        reqs = {}
        for rid, prompt, d in zip(ids, prompts, depths, strict=True):
            blocks = []
            for g in groups:
                count = math.ceil((len(prompt)+1)/g.block_size) if g.min_loop_depth <= d else 0
                blocks.append(list(range(next_page,next_page+count)))
                next_page += count
            reqs[rid] = NewRequestData(rid, prompt, [], SamplingParams(temperature=0,max_tokens=2),
                                       None, tuple(blocks), 0, None, prompt)
        if next_page > runner.extensible_kv_cache.num_committed_blocks:
            raise ValueError("Insufficient committed pages for the isolated fixture")
        if runner.req_states.req_id_to_index:
            raise ValueError("Fixture requires an idle service")
        def execute(selected, phase, save_logits=True):
            step = SchedulerOutput.make_empty()
            counts = {rid:len(reqs[rid].prompt_token_ids) if phase=="prefill" else 1 for rid in selected}
            step.num_scheduled_tokens = counts
            step.total_num_scheduled_tokens = sum(counts.values())
            ds = {rid:depths[ids.index(rid)] for rid in selected}
            if merged and len(set(ds.values()))>1:
                assert phase=="decode"
                step.decode_depths = ds
            elif merged:
                step.loop_depth = next(iter(ds.values()))
            if phase=="prefill":
                step.scheduled_new_reqs = [reqs[rid] for rid in selected]
            else:
                cached = step.scheduled_cached_reqs
                cached.req_ids = selected
                cached.num_computed_tokens = [len(reqs[rid].prompt_token_ids) for rid in selected]
                cached.num_output_tokens = [1]*len(selected)
                cached.new_block_ids = [None]*len(selected)
                for rid in selected:
                    idx = runner.req_states.req_id_to_index[rid]
                    runner.req_states.last_sampled_tokens[idx] = teacher_tokens[ids.index(rid)]
            runner.execute_model(step)
            state = runner.execute_model_state
            if save_logits:
                all_logits = model.compute_logits(state.hidden_states[:sum(counts.values())])
                offset = 0
                for rid in state.input_batch.req_ids:
                    count = counts[rid]
                    logits = all_logits[offset:offset+count]
                    if torch.isnan(logits).any() or not torch.isfinite(logits).any(-1).all():
                        raise ValueError("Nonfinite logit row")
                    torch.save(logits.cpu(),out/f"{phase}-{ids.index(rid)}.pt")
                    offset += count
                assert offset == sum(counts.values())
            sampled = runner.sample_tokens(None)
            if hasattr(sampled,"get_output"):
                sampled.get_output()
        def finish():
            step = SchedulerOutput.make_empty()
            step.finished_req_ids = set(ids)
            runner.finish_requests(step)
        try:
            for d in dict.fromkeys(depths):
                execute([rid for rid,dep in zip(ids,depths) if dep==d], "prefill")
            finish()
            # Prime the compared rows with the same four-row prefill in every
            # fixture. A decode difference then starts at the measured step.
            for start in range(0,len(ids),4):
                cohort=ids[start:start+4]
                assert len(set(depths[start:start+4]))==1
                execute(cohort, "prefill", save_logits=False)
            execute(ids, "decode")
        finally:
            finish()
        return {"requests":len(ids),"depths":depths,"fixture":name}
