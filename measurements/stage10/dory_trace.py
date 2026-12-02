"""Expose the worker's group layout and declared request eligibility."""
from size_trace import Worker as CacheWorker


class Worker(CacheWorker):
    def block_stride_bytes(self):
        from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block

        runner = self.model_runner
        return _pool_bytes_per_block(runner.vllm_config, runner.kv_cache_config.kv_cache_groups)

    def cache_groups(self):
        groups = self.model_runner.kv_cache_config.kv_cache_groups
        rows = []
        for i, group in enumerate(groups):
            enabled = getattr(group, "enabled_for", None)
            rows.append(dict(group=i, owners=group.layer_names, block_tokens=group.block_size,
                             enabled_depths=[n for n in range(1, 5) if enabled is None or enabled({"loops": n})]))
        return rows
