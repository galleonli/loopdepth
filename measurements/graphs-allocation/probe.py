"""Count host-side Triton specializations and trace the first execution of each expert plan."""
import json
import os
import sys
import threading
import time
from pathlib import Path

from stage1_speed import CacheProfile


class CompileProfile(CacheProfile):
    def loopdepth_profile(self):
        from triton.runtime.jit import JITFunction
        from vllm.models.inkling2.nvidia import moe
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

        result = super().loopdepth_profile()
        result["group_min_depth"] = [getattr(g, "min_loop_depth", None)
                                     for g in self.model_runner.kv_cache_config.kv_cache_groups]
        path = Path(os.environ["LOOPDEPTH_TRACE"])
        raw = path.open("a", buffering=1)
        seen = set()
        experts = next(m for m in self.model_runner.get_model().modules()
                       if isinstance(m, moe.Inkling2Experts))
        def emit(**row):
            print(json.dumps(dict(time=time.time(), **row)), file=raw)
        def record(n, plan, source):
            key = (n, plan.tile, plan.max_ctas, source)
            if key not in seen:
                seen.add(key)
                emit(event="plan", tokens=n, tile=plan.tile, max_ctas=plan.max_ctas, source=source)
        orig_plan = moe.expert_plan
        def expert_plan(tokens,*a,**kw):
            plan = orig_plan(tokens,*a,**kw)
            record(tokens,plan,"forward")
            return plan
        moe.expert_plan = expert_plan
        replay = ModelCudaGraphManager.run_fullgraph
        def graph(manager, desc, *a, **kw):
            key = (desc, str(a), str(kw))
            if key not in seen:
                seen.add(key)
                plan = orig_plan(desc.num_tokens, experts.topk, experts.num_experts, experts.nvfp4, experts.shapes)
                record(desc.num_tokens,plan,"fullgraph")
                emit(event="graph", descriptor=str(desc), args=str(a), kwargs=str(kw))
            return replay(manager, desc, *a, **kw)
        ModelCudaGraphManager.run_fullgraph = graph
        compile_fn = JITFunction._do_compile
        def compile(kernel,key,signature,device,constexprs,options,attrs,warmup):
            frame = sys._getframe(1)
            plan = None
            while frame is not None:
                if "/inkling2/" in frame.f_code.co_filename and "plan" in frame.f_locals:
                    p = frame.f_locals["plan"]
                    if hasattr(p,"max_ctas"):
                        plan = [p.tile,p.max_ctas]
                        break
                frame = frame.f_back
            start = time.perf_counter()
            try:
                return compile_fn(kernel,key,signature,device,constexprs,options,attrs,warmup)
            finally:
                simple = {str(k): str(v) for k, v in constexprs.items()}
                emit(event="compile", kernel=kernel.__name__, plan=plan, constexprs=simple, attrs=str(attrs)[:800],
                     seconds=time.perf_counter()-start, main=threading.current_thread() is threading.main_thread())
        JITFunction._do_compile = compile
        emit(event="ready")
        return result
