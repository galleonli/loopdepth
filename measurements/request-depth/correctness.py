"""Collect paired token rankings from fixed servers and one mixed-depth server."""
import argparse
import json
import random
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from serving import HERE, fetch, service, windows

DEPTHS = (1, 2, 3, 5)


def assignments(ids):
    keys = list(ids)
    random.Random(20261126).shuffle(keys)
    return {key: DEPTHS[i % 4] for i, key in enumerate(keys)}


def top_generated(scores, sampled):
    items = {int(t.removeprefix("token_id:")): score for t, score in scores.items()}
    second = max((t for t in items if t != sampled), key=items.get)
    if items[sampled] < items[second]:
        raise ValueError("Greedy output disagrees with the returned scores")
    return sampled, items[sampled], second, items[second]


def top_prompt(scores):
    # The dictionary also contains the observed next token, even outside top two.
    # On a tie retain vLLM's reported top-k order, including its rank metadata.
    items = [(int(t), v["logprob"], v["rank"]) for t, v in scores.items()]
    if len(items) == 3:
        # The pinned engine inserts the observed token first, then its two top-k entries.
        items = items[1:]
    first = [x for x in items if x[2] == 1]
    second = [x for x in items if x[2] == 2]
    if len(first) != 1 or len(second) != 1:
        raise ValueError(f"Ambiguous API ranking: {items}")
    return *first[0][:2], *second[0][:2]


def collect(out, keys, inputs, assigned, fixed, concurrency, mode):
    def request(key):
        dataset, window = key
        depth = fixed or assigned[key]
        tokens = inputs[key][:128] if mode == "decode" else inputs[key]
        n = 64 if mode == "decode" else 1
        body = dict(model="tml", prompt=tokens, add_special_tokens=False, temperature=0,
                    ignore_eos=True, max_tokens=n, logprobs=2, return_token_ids=True,
                    return_tokens_as_token_ids=True)
        if mode == "prompt":
            body["prompt_logprobs"] = 2
        if fixed is None:
            body["vllm_xargs"] = {"loop_depth": depth}
        with fetch(8000, "v1/completions", body) as reply:
            response = json.load(reply)
        choice = response["choices"][0]
        assert response["usage"]["prompt_tokens"] == len(tokens)
        assert len(choice["token_ids"]) == n
        generated = [top_generated(scores, sampled) for scores, sampled in
                     zip(choice["logprobs"]["top_logprobs"], choice["token_ids"], strict=True)]
        if mode == "prompt":
            scores = choice["prompt_logprobs"]
            assert len(scores) == 256 and scores[0] is None
            rankings = [top_prompt(s) for s in scores[1:]] + generated
            consumed = tokens
        else:
            rankings = generated
            consumed = [tokens[-1], *choice["token_ids"][:-1]]
        return [dict(dataset=dataset, window=window, depth=depth, pos=i,
                     input_id=consumed[i], top1=a, logp1=za, top2=b, logp2=zb,
                     request_id=response["id"])
                for i, (a, za, b, zb) in enumerate(rankings)]

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = [row for sequence in pool.map(request, keys) for row in sequence]
    pq.write_table(pa.Table.from_pylist(rows), out / f"{mode}-c{concurrency}.parquet",
                   compression="zstd")


def check_errors():
    for invalid in (0, 6, True, 2.5, "2"):
        try:
            with fetch(8000, "v1/completions", dict(model="tml", prompt=[100],
                       max_tokens=1, vllm_xargs={"loop_depth": invalid})):
                raise AssertionError(f"Invalid depth accepted: {invalid!r}")
        except urllib.error.HTTPError as exc:
            assert exc.code in (400, 422) and "loop_depth" in exc.read().decode()


def check_prefix_partition(out, tokens):
    observed = []
    # Explicit three and the omitted depth must occupy the same hash domain.
    for d in (2, 3, None, 2):
        body = dict(model="tml", prompt=tokens, max_tokens=1, add_special_tokens=False,
                    temperature=0, return_token_ids=True)
        if d is not None:
            body["vllm_xargs"] = {"loop_depth": d}
        with fetch(8000, "v1/completions", body) as reply:
            answer = json.load(reply)
        observed.append(dict(depth=d, cached=answer["usage"]["prompt_tokens_details"]["cached_tokens"],
                             token=answer["choices"][0]["token_ids"][0]))
    (out/"prefix.json").write_text(json.dumps(observed, indent=2))
    assert observed[0]["cached"] == observed[1]["cached"] == 0
    assert observed[2]["cached"] > 0 and observed[3]["cached"] > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--server", choices=["all", "mixed", "1", "2", "3", "5"], default="all")
    a = p.parse_args()
    inputs = windows()
    assigned = assignments(inputs)
    keys = list(assigned)
    if a.smoke:
        keys = keys[:8]
    root = HERE / ("correctness-smoke" if a.smoke else "correctness")
    root.mkdir(exist_ok=True)
    (root/"assignment.json").write_text(json.dumps(
        [dict(dataset=x, window=y, depth=assigned[x, y]) for x, y in keys], indent=2))
    for depth in DEPTHS:
        if a.server not in ("all", str(depth)):
            continue
        out = root / f"original-p{depth}"
        with service(out, depth, 8000):
            for c in (1, 8):
                for mode in ("prompt", "decode"):
                    collect(out, keys, inputs, assigned, depth, c, mode)
    if a.server in ("all", "mixed"):
        out = root / "mixed-max5"
        with service(out, 5, 8000, patched=True):
            check_errors()
            for mode in ("prompt", "decode"):
                collect(out, keys, inputs, assigned, None, 8, mode)

        if a.smoke:
            cache = root/"prefix-check"
            with service(cache, 5, 8000, patched=True,
                         extra=["--enable-prefix-caching", "--enable-prompt-tokens-details"]):
                check_prefix_partition(cache, inputs[keys[0]])


if __name__ == "__main__":
    main()
