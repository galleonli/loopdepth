"""Sample the original engine after startup in the dedicated C32 diagnostic."""
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from stage1_speed import CacheProfile


class StackProfile(CacheProfile):
    def loopdepth_profile(self):
        profile = super().loopdepth_profile()
        if not hasattr(self, "_stack_sampler"):
            destination = Path(os.environ["LOOPDEPTH_STACKS"]) / f"worker-{os.getpid()}.jsonl"

            def sample():
                ident = threading.main_thread().ident
                with destination.open("w") as out:
                    while True:
                        now = time.time()
                        frame = sys._current_frames().get(ident)
                        if frame is not None:
                            stack = [[f.filename, f.lineno, f.name] for f in traceback.extract_stack(frame)]
                            row = {"time": now, "stack": stack}
                            current = frame
                            while current:
                                if current.f_code.co_filename.endswith(("/ops/moe.py", "/ops/moe_sm120.py")):
                                    plan = current.f_locals.get("plan")
                                    if plan is not None:
                                        row["max_ctas"] = plan.max_ctas
                                        row["tile"] = plan.tile
                                        break
                                current = current.f_back
                            print(json.dumps(row), file=out, flush=True)
                        time.sleep(.25)
            self._stack_sampler = threading.Thread(target=sample, daemon=True)
            self._stack_sampler.start()
        return profile
