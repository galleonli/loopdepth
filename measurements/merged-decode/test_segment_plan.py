"""Exercise the engine's actual replay loop using CPU graph stubs."""
import ast
import itertools
import os
import unittest
from pathlib import Path
from types import SimpleNamespace


def replay_plan():
    repo = Path(os.environ["VLLM_CHECKOUT"])
    tree = ast.parse((repo/"vllm/v1/worker/gpu/cudagraph_utils.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=="run_loop_segments")
    fn.returns = None
    ns = {"get_offloader":lambda:SimpleNamespace(sync_prev_onload=lambda:None)}
    exec(compile(ast.Module([fn], type_ignores=[]), "<engine>", "exec"), ns)
    return ns[fn.name]


class SegmentPlanTest(unittest.TestCase):
    def test_admissions_and_resumed_prefills_use_sliced_steps(self):
        repo = Path(os.environ["VLLM_CHECKOUT"])
        tree = ast.parse((repo/"vllm/v1/core/sched/scheduler.py").read_text())
        predicate = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id=="merge_decodes" for t in n.targets))
        expression = compile(ast.Expression(predicate), "<scheduler>", "eval")
        request = SimpleNamespace(num_computed_tokens=128, num_prompt_tokens=128, is_prefill_chunk=False)
        config = SimpleNamespace(model_config=SimpleNamespace(loop_batching="merged"))
        scheduler = SimpleNamespace(vllm_config=config, running=[request], waiting=[], max_num_active_reqs=2,
                                    kv_holding_waiting=[], async_kv_waiting=[])
        def can_merge():
            return bool(eval(expression, {"self":scheduler, "spec":None}))
        self.assertTrue(can_merge())
        scheduler.waiting.append("new-request")
        self.assertFalse(can_merge())
        scheduler.max_num_active_reqs=1
        self.assertTrue(can_merge())
        request.num_computed_tokens=150
        request.is_prefill_chunk=True
        self.assertFalse(can_merge())

    def test_nested_active_rows_and_single_coda(self):
        run = replay_plan()
        for cap in (3, 5):
            for unordered in itertools.product(range(1,cap+1), repeat=4):
                depths = sorted(unordered, reverse=True)
                calls = []
                keys = [(p,n) for p in range(cap+2) for n in range(1,5)]
                manager = SimpleNamespace(
                    vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_loop_passes=cap)),
                    segment_descs={k:k for k in keys}, segment_state=[list(range(4))],
                    graphs={k:SimpleNamespace(replay=lambda k=k:calls.append(k)) for k in keys})
                self.assertEqual(run(manager, depths), list(range(4)))
                expected = [(p,sum(d>=p for d in depths)) for p in range(1,max(depths)+1)]
                self.assertEqual(calls, [(0,4), *expected, (cap+1,4)])


if __name__ == "__main__":
    unittest.main()
