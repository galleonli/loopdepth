"""Log allocator occupancy after each scheduling step in the prefix benchmark."""
import csv
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class PoolProbe(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool_log = open(os.environ["STAGE3_POOL_LOG"], "w", buffering=1)
        self._writer = csv.writer(self._pool_log)
        self._writer.writerow(("wall_ns", "occupied_blocks", "capacity_blocks"))
        self._last_usage = None
        self._record()

    def _record(self):
        pool = self.kv_cache_manager.block_pool
        capacity = pool.num_gpu_blocks - 1  # Exclude the allocator's null block.
        usage = (capacity - pool.get_num_free_blocks(), capacity)
        if usage != self._last_usage:
            self._writer.writerow((time.time_ns(), *usage))
            self._last_usage = usage

    def schedule(self, *args, **kwargs):
        result = super().schedule(*args, **kwargs)
        self._record()
        return result

    def update_from_output(self, *args, **kwargs):
        result = super().update_from_output(*args, **kwargs)
        self._record()
        return result
