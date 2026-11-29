"""Score the same 256 next-token predictions on cold and primed long prompts."""
import json
import os
import sys
import time
import uuid
from pathlib import Path

from dialogue import HERE, PREVIOUS, warmup
from services import MODEL, REVISION, fetch, service, stream_request, write_records
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.append(str(HERE.parent / "request-depth"))
from correctness import top_prompt

PAIRS = [(3, 3), (5, 3), (2, 3), (1, 3), (3, 2), (3, 5), (2, 5)]


def get_stream():
    path = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet",
                           revision="b08601e04326c79dfdd32d625aee71d232d685c3", repo_type="dataset")
    text = "\n\n".join(pq.read_table(path, columns=["text"])["text"].to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    return tokenizer.encode(text, add_special_tokens=False)


def score(ids, prefix, depth, salt):
    # Include one lookahead token so the native response contains the teacher
    # token's log probability even when it falls outside the returned top two.
    sp = dict(max_tokens=1, temperature=0, ignore_eos=True, prompt_logprobs=2,
              prompt_logprob_start=prefix, skip_reading_prefix_cache=False,
              extra_args={"loop_depth": depth})
    start = time.time()
    with fetch(8000, "inference/v1/generate", dict(model="tml", token_ids=ids,
               cache_salt=salt, return_token_ids=True, sampling_params=sp)) as reply:
        res = json.load(reply)
    end = time.time()
    scores = res["prompt_logprobs"]
    if res["prompt_token_ids"] != ids or len(scores) != len(ids):
        raise ValueError("Teacher-forced prefix mismatch")
    ranks = []
    for pos in range(prefix, len(ids)-1):
        values = scores[pos+1]
        truth = ids[pos+1]
        a, x, b, y = top_prompt(values)
        ranks.append(dict(pos=pos, input_id=ids[pos], next_id=truth,
                          true_logp=values[str(truth)]["logprob"], top1=a, logp1=x, top2=b, logp2=y))
    assert len(ranks) == 256
    req = dict(request_id=res["request_id"], wall_start=start, first_token_time=end,
               token_arrival_s=[end], token_offsets_s=[end-start], ttft_s=end-start,
               latency_s=end-start, output_tokens=1, input_tokens=len(ids),
               cached_tokens=res["usage"]["prompt_tokens_details"]["cached_tokens"])
    return req, ranks


def write_windows(stream):
    records=[]
    for prefix,count in ((1792,60),(7936,30)):
        if prefix==7936 and os.environ.get("STAGE5_SHORT_A2")=="1":
            continue
        size=prefix+256
        for window in range(count):
            start=window*size
            records.append(dict(prefix=prefix,window=window,start=start,
                                input_ids=stream[start:start+size],lookahead=stream[start+size]))
    write_records(HERE/"a2/windows",records)


def run():
    stream = get_stream()
    write_windows(stream)
    for mode in ("off", "full"):
        root = HERE / "a2" / mode
        svc = root / "service"
        with service(svc, 5, 8000, mixed=True, mode=mode, prefix=True, context=16384):
            for prefix, count in ((1792, 60), (7936, 30)):
                if prefix == 7936 and os.environ.get("STAGE5_SHORT_A2") == "1":
                    continue
                size = prefix + 256
                assert len(stream) >= size * count + 1
                pairs = [(0, k) for k in (2, 3, 5)] if mode == "off" else PAIRS
                for j, k in pairs:
                    out = root / f"p{prefix}-j{j}-k{k}"
                    if (out / "complete").exists():
                        continue
                    def issue(window):
                        ids = stream[window*size:(window+1)*size+1]
                        salt = uuid.uuid4().hex
                        base = dict(config=mode, prefix=prefix, window=window, source_depth=j,
                                    target_depth=k, concurrency=1)
                        requests = []
                        if j:
                            donor = stream_request(8000, ids[:prefix], 1, depth=j, extra={"cache_salt":salt})
                            requests.append({**base, **donor, "role":"donor", "depth":j})
                        target, ranks = score(ids, prefix, k, salt)
                        if mode == "off" and target["cached_tokens"] != 0:
                            raise RuntimeError("Cold reference reported a prefix hit")
                        requests.append({**base, **target, "role":"target", "depth":k})
                        return requests, [{**base, **r, "depth":k, "request_id":target["request_id"]} for r in ranks]
                    warmup(out/"warm", [svc], lambda n:[r for i in range(4) for r in issue(i)[0]])
                    requests, positions = [], []
                    for i in range(count):
                        reqs, ranks = issue(i)
                        requests.extend(reqs)
                        positions.extend(ranks)
                    write_records(out/"requests", requests)
                    write_records(out/"positions", positions)
                    (out/"complete").touch()


if __name__ == "__main__":
    if sys.argv[1:]==["--write-windows"]:
        write_windows(get_stream())
    else:
        run()
