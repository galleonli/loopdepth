"""Compare one batch and forty sequential requests in a fresh in-process engine."""
import json
import os
import sys
import time
from pathlib import Path

from inputs import MODELS, ROOT, jobs, positions, write_records


def main(tag, overlay):
    out = ROOT / "part1a" / tag
    out.mkdir(exist_ok=True, parents=True)
    os.environ["STAGE10_OUT"] = str(out)
    from vllm import LLM, SamplingParams
    import vllm
    assert Path(vllm.__file__).parent == Path("/workspace/overlays") / overlay / "vllm"
    dataset = jobs("tml", 5)
    repo, revision = MODELS["tml"]
    config = dict(model=repo, revision=revision, hf_overrides={"text_config": {"loop_max_passes": 5}},
                  max_num_seqs=64, max_model_len=4096, max_num_batched_tokens=12288,
                  enable_prefix_caching=False, seed=0, gpu_memory_utilization=0.90,
                  scheduler_cls="offline_trace.Scheduler")
    (out / "config.json").write_text(json.dumps(dict(config=config, overlay=overlay,
            imported_file=vllm.__file__, multiprocessing=os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]), indent=2))
    engine = LLM(**config)
    for mode in ("batch", "serial"):
        records, details = [], []
        groups = [dataset] if mode == "batch" else [[job] for job in dataset]
        for group in groups:
            params = [SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, logprobs=5,
                       detokenize=False, extra_args={"loops": n}) for _, _, _, n, _ in group]
            start = time.time_ns()
            replies = engine.generate([{"prompt_token_ids": ids} for _, _, _, _, ids in group],
                                      params, use_tqdm=False)
            end = time.time_ns()
            for (index, ds, window, n, ids), reply in zip(group, replies, strict=True):
                assert list(reply.prompt_token_ids) == ids
                result = reply.outputs[0]
                meta = dict(index=index, dataset=ds, window=window, loops=n, system=tag, mode=mode)
                tokens = list(result.token_ids)
                top = [{k: score.logprob for k, score in row.items()} for row in result.logprobs]
                details.extend(positions(meta, tokens, top))
                records.append(dict(**meta, input_tokens=len(ids), token_ids=tokens, begin_ns=start, end_ns=end))
        write_records(out / mode / "requests", records)
        write_records(out / mode / "positions", details)
    (out / "complete").touch()


if __name__ == "__main__":
    main(*sys.argv[1:])
