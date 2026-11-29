"""Switch the pass count between the two 128-token chunks without changing model code."""
import argparse
import copy
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from stage1_common import base, compare, gap_class, ids, load, passes, put, rows_for, save, windows

PAIRS = [(2,2),(5,5),(2,3),(1,3),(3,2),(3,5),(5,3)]


def suffix(model, inputs, cache, j, k, strategy):
    assert cache.get_seq_length() == 128 and len(cache.layers) == 24+12*(j-1)
    if strategy == "copy_last":
        start = 6 if j == 1 else 24+12*(j-2)
        source = cache.layers[start:start+12]
        for _ in range(k-j):
            cache.layers.extend(copy.deepcopy(layer) for layer in source)
    passes(model, k)
    return model(inputs[:,128:], cache=cache, use_cache=True).logits


@torch.inference_mode()
def diagnose(a, model):
    passes(model, 3)
    seqs = windows(a.smoke)
    data = []
    for offset in range(0, len(seqs), 8):
        group = seqs[offset:offset+8]
        for size in (8, 1):
            for start in range(0, len(group), size):
                subset = group[start:start+size]
                inputs = ids([t[:-1] for _,_,t in subset])
                full = model(inputs, use_cache=False).logits.cpu()
                paths = []
                if size == 8:
                    same = model(inputs, use_cache=True).logits.cpu()
                    paths.append(("cache_full",full,same,0))
                    prefix = model(inputs[:,:128],use_cache=False).logits.cpu()
                    paths.append(("shape_prefix",full[:,:128],prefix,0))
                pref = model(inputs[:,:128],use_cache=True)
                cache = pref.cache
                if size == 8:
                    paths.append(("cache_prefix",prefix,pref.logits.cpu(),0))
                del pref
                lengths = [cache.get_seq_length(i) for i in range(len(cache.layers))]
                assert len(lengths)==48 and all(x==128 for x in lengths)
                after = model(inputs[:,128:],cache=cache,use_cache=True).logits.cpu()
                paths.append(("split_suffix",full[:,128:],after,128))
                for name,left,right,p in paths:
                    for lane,(label,index,tokens) in enumerate(subset):
                        rows = rows_for(label,index,tokens,p)[:left.shape[1]]
                        put(rows,compare(left[lane].cuda(),right[lane].cuda()))
                        for row in rows:
                            row.update(path=name,batch=size)
                        data.extend(rows)
        print("diagnostic windows",offset+len(group),flush=True)
    save(data,a.out/"cache_diagnostic.parquet")


@torch.inference_mode()
def main(model=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pairs", action="store_true", help="Run the remaining pairs after the (3,3) check.")
    p.add_argument("--diagnose", action="store_true", help="Isolate cache construction and prefix shape.")
    a = p.parse_args()
    if a.diagnose:
        return diagnose(a, load() if model is None else model)
    seqs = windows(a.smoke)
    noise = pq.read_table(a.out/"noise.parquet").to_pylist()
    control = {(r["dataset"],r["window"],r["pos"]):r for r in noise}
    pairs = PAIRS if a.pairs else [(3,3)]
    if a.pairs:
        gate_path = a.out/"cache_gate.json"
        if a.smoke and (a.out.parent/"cache_gate.json").exists():
            # The full matched-suffix control covers both smoke corpora and all 200 windows.
            gate_path = a.out.parent/"cache_gate.json"
        verdict = json.loads(gate_path.read_text())
        if not verdict["within_noise"]:
            raise RuntimeError("The (3,3) control exceeds the batch8 noise on these suffixes.")
    model = load() if model is None else model
    records, errors = [], {}
    for offset in range(0, len(seqs), 8):
        group = seqs[offset:offset+8]
        inputs = ids([tokens[:-1] for _,_,tokens in group])
        # Keep full-sequence references on the host while GPU memory holds the prefix cache.
        references = {}
        for k in sorted({k for _,k in pairs}):
            passes(model, k)
            references[k] = model(inputs, use_cache=False).logits[:,128:].cpu()
        for j in sorted({j for j,_ in pairs}):
            passes(model, j)
            original = model(inputs[:,:128], use_cache=True, logits_to_keep=1).cache
            for src,k in pairs:
                if src != j:
                    continue
                for strategy in (["native","copy_last"] if k > j else ["native"]):
                    key = f"{j}-{k}-{strategy}"
                    if key in errors:
                        continue
                    try:
                        logits = suffix(model, inputs, copy.deepcopy(original), j, k, strategy)
                    except (IndexError, ValueError, RuntimeError) as e:
                        if strategy != "native" or k <= j or "out of memory" in str(e).lower():
                            raise
                        errors[key] = dict(error=type(e).__name__, message=str(e), first_window=offset)
                        continue
                    for lane,(label,index,tokens) in enumerate(group):
                        rows = rows_for(label, index, tokens, 128)
                        gold = ids(tokens[129:])
                        ref, v = references[k][lane].to(inputs.device), logits[lane]
                        put(rows, base(ref, gold))
                        put(rows, compare(ref, v))
                        put(rows, {"path_nll":base(v, gold)["nll"]})
                        for r in rows:
                            r.update(j=j,k=k,strategy=strategy,gap_class=gap_class(r["gap_steps"]))
                            if k == 3:
                                orig = control[label,index,r["pos"]]
                                assert (r["ref_id"],r["input_id"],r["target"]) == (orig["batch8_id"],orig["input_id"],orig["target"])
                        records.extend(rows)
                        del ref,v
                    del logits
            del original
        print("cache windows", offset+len(group),flush=True)
    save(records, a.out/("cache_pairs.parquet" if a.pairs else "cache33.parquet"))
    if a.pairs:
        (a.out/"native_errors.json").write_text(json.dumps(errors,indent=2))
    else:
        keys = [(r["dataset"],r["window"],r["pos"]) for r in records]
        def stats(flips, kls):
            t = torch.tensor(kls,dtype=torch.float64)
            return dict(flips=sum(flips), mean_kl=float(t.mean()), p99_kl=float(t.quantile(.99)))
        split = stats([r["flip"] for r in records], [r["kl"] for r in records])
        b8 = stats([control[key]["batch8_flip"] for key in keys],[control[key]["batch8_kl"] for key in keys])
        # Compare both empirical distributions on exactly the same suffix positions.
        within = all(split[m] <= b8[m] + 1e-14 for m in split)
        (a.out/"cache_gate.json").write_text(json.dumps(dict(positions=len(keys), split=split,
                      batch8=b8, within_noise=within),indent=2))


if __name__ == "__main__":
    main()
