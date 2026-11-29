"""Compare only identical prompt positions or the first mismatch on a shared decode prefix."""
import argparse
import json
import math
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from serving import HERE

BANDS = ("zero", "(0,.125]", "(.125,.375]", ">.375")


def band(row):
    gap = row["logp1"] - row["logp2"]
    if not (math.isfinite(gap) and gap >= 0):
        raise ValueError(f"Invalid reference margin {gap}")
    return BANDS[0 if gap == 0 else 1 if gap <= .125 else 2 if gap <= .375 else 3]


def read(folder, name):
    grouped = defaultdict(list)
    for row in pq.read_table(folder/name).to_pylist():
        grouped[row["dataset"], row["window"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["pos"])
        assert [r["pos"] for r in rows] == list(range(len(rows)))
    return grouped


def sign_test(differences):
    # The independent unit is a window; positions within it share a prefix.
    wins = sum(d > 0 for d in differences)
    n = wins + sum(d < 0 for d in differences)
    return sum(math.comb(n, i) for i in range(wins, n+1)) / 2**n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    root = HERE/("correctness-smoke" if a.smoke else "correctness")
    assignment = {(r["dataset"], r["window"]): r["depth"] for r in
                  json.loads((root/"assignment.json").read_text())}
    assert len(assignment) == (8 if a.smoke else 200)
    mixed = root/"mixed-max5"
    hardware = {k: json.loads((mixed/"service.json").read_text())[k] for k in ("gpu",)}
    counts = defaultdict(Counter)
    cases, firsts, changes = [], [], defaultdict(list)
    for mode in ("prompt", "decode"):
        modified = read(mixed, f"{mode}-c8.parquet")
        assert modified.keys() == assignment.keys()
        for d in (1,2,3,5):
            fixed = root/f"original-p{d}"
            meta = json.loads((fixed/"service.json").read_text())
            assert all(meta[k] == v for k,v in hardware.items())
            one = read(fixed, f"{mode}-c1.parquet")
            eight = read(fixed, f"{mode}-c8.parquet")
            assert one.keys() == eight.keys() == modified.keys()
            for key in assignment:
                selected = d == assignment[key]
                paired = {}
                for cond, refs, tests in [("baseline",one[key],eight[key]),
                                          ("mixed",eight[key],modified[key])]:
                    if cond == "mixed" and not selected:
                        continue
                    first = None
                    flips = Counter()
                    assert len(refs) == len(tests) == (256 if mode=="prompt" else 64)
                    for ref, test in zip(refs, tests):
                        assert ref["depth"] == test["depth"] == d
                        assert ref["input_id"] == test["input_id"]
                        category = band(ref)
                        changed = ref["top1"] != test["top1"]
                        targets = [cond]
                        if cond == "baseline" and selected:
                            targets.append("matched_baseline")
                        for subset in targets:
                            c = counts[mode, subset, d, category]
                            c["positions"] += 1
                            c["flips"] += int(changed)
                        if changed:
                            flips[category] += 1
                            if first is None:
                                first = dict(pos=ref["pos"], band=category,
                                             margin=ref["logp1"]-ref["logp2"],
                                             original=ref["top1"], other=test["top1"])
                            if mode == "decode":
                                break
                    if mode == "decode":
                        firsts.append(dict(condition=cond, dataset=key[0], window=key[1],
                                           depth=d, assigned=selected,
                                           first_position=first["pos"]+1 if first else None,
                                           band=first["band"] if first else None,
                                           margin=first["margin"] if first else None,
                                           original=first["original"] if first else None,
                                           other=first["other"] if first else None))
                    if selected:
                        paired[cond] = {"all": sum(flips.values()), "large_gap": flips[BANDS[-1]]}
                        if mode == "decode":
                            # Maps a matching 64-token continuation to zero.
                            paired[cond]["earlier_first_flip"] = 64-first["pos"] if first else 0
                if selected:
                    for stat in paired["baseline"]:
                        delta = paired["mixed"][stat]-paired["baseline"][stat]
                        for group in (d, "pooled"):
                            changes[mode,group,stat].append(delta)
    for (mode, cond, d, cat), c in sorted(counts.items()):
        cases.append(dict(mode=mode, condition=cond, depth=d, band=cat,
                          positions=c["positions"], flips=c["flips"]))
    pq.write_table(pa.Table.from_pylist(firsts), root/"first_decode_difference.parquet")
    (root/"by_margin.json").write_text(json.dumps(cases, indent=2))
    tests = [dict(mode=mode, depth=depth, metric=stat, windows=len(deltas),
                  excess=sum(deltas), p_one_sided=sign_test(deltas))
             for (mode,depth,stat),deltas in changes.items()]
    # A material repeated excess, especially at larger margins, needs investigation.
    flagged = [t for t in tests if t["excess"] > 0 and t["p_one_sided"] < .01]
    status = dict(hardware=hardware, windows=len(assignment), tests=tests, flagged=flagged)
    (root/"comparison.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(flagged, indent=2))
    if flagged:
        raise SystemExit("Inspect the excess before timing the modified service.")


if __name__ == "__main__":
    main()
