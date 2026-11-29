"""Compare prefix lookup after generating and prefilling the identical token IDs."""
import csv
import os
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class LookupProbe(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        lookup = manager.get_computed_blocks
        log = (Path(os.environ["STAGE4_SERVICE"]) / "lookup.csv").open("w", buffering=1)
        writer = csv.writer(log)
        writer.writerow(["request", "target_depth", "source_depth", "input_tokens", "group",
                         "manager", "group_min_depth", "block_tokens", "group_hit_tokens", "served_hit_tokens"])

        def record(request, max_cache_hit_length=None):
            result = lookup(request, max_cache_hit_length)
            target = request.loop_depth
            if target is None:
                return result
            source = request.loop_prefix_source_depth or target
            coord = manager.coordinator
            hashes = request.block_hashes if source == target else request.block_hashes_at_depth(source)
            _, hits = coord.find_longest_cache_hit_per_group(
                hashes, request.get_max_cache_hit_length(max_cache_hit_length),
                request.num_tokens, min(source, target))
            for group_id, group in enumerate(coord.kv_cache_config.kv_cache_groups):
                writer.writerow([request.request_id, target, source, request.num_prompt_tokens,
                                 group_id, group.manager_cls.__name__, group.min_loop_depth, group.block_size,
                                 hits[group_id], result[1]])
            return result

        manager.get_computed_blocks = record


def run():
    from part2 import session_jobs
    from services import HERE, clear_cache, service, stream_request, warmup, windows, write_records
    import pyarrow.csv as pc
    import pyarrow.parquet as pq

    base = HERE / "part2" / "boundary-check"
    if (base / "complete").exists():
        return
    _, prompt, suffix = session_jobs(windows(), 2000)[0]
    folder = base / "service"
    with service(folder, 3, 8000, mixed=True, prefix=True, context=32768,
                 probe="boundary_check.LookupProbe"):
        def wave(rep):
            clear_cache(8000)
            traces = []
            def ask(case, role, ids, budget):
                row = stream_request(8000, ids, budget, depth=3,
                                     extra={"cache_salt":f"boundary-{rep}-{case}"})
                traces.append(dict(**row, config=case, role=role, depth=3, concurrency=1))
                return row
            generated = ask("decode", "source", prompt, 64)["token_ids"]
            prefix = prompt + generated
            target = prefix + suffix
            ask("decode", "target", target, 1)
            ask("prefill", "source", prefix, 1)
            ask("prefill", "target", target, 1)
            return traces
        if warmup(base/"warm", [folder], lambda n:wave(f"warm{n}")):
            write_records(base/"requests", wave("measured"))
        else:
            (base/"skip.txt").write_text("Six warm-up passes failed.")
    f=folder/"lookup.csv"
    pq.write_table(pc.read_csv(f), f.with_suffix(".parquet"), compression="zstd")
    (base/"complete").touch()


if __name__ == "__main__":
    run()
