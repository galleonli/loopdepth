"""Check record pairs and section coverage on the remote host before transfer."""
import argparse
import csv
from pathlib import Path

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent


def verify(section):
    root=HERE/section
    files=sorted(root.rglob("*.csv"))
    if not files:raise ValueError(f"No CSV files in {root}")
    pairs=rows=largest=0
    for file in files:
        sibling=file.with_suffix(".parquet")
        if not sibling.is_file():raise ValueError(f"Missing Parquet for {file}")
        size=file.stat().st_size
        if size>50_000_000:raise ValueError(f"Oversize CSV {file}: {size}")
        largest=max(largest,size)
        meta=pq.ParquetFile(sibling)
        with file.open(newline="") as src:
            reader=csv.reader(src)
            cols=next(reader)
            count=sum(1 for _ in reader)
        if meta.schema_arrow.names!=cols or meta.metadata.num_rows!=count:
            raise ValueError(f"CSV/Parquet differ: {file}")
        rows+=count
        pairs+=1
    for file in root.rglob("*.parquet"):
        if not file.with_suffix(".csv").is_file():
            raise ValueError(f"Missing CSV for {file}")
    if section=="a1":
        sums=sorted(root.glob("part2/*/*/summary.parquet"))
        assert len(sums)==12
        for file in sums:
            requests=pq.read_table(file.parent/"requests.parquet").to_pylist()
            assert len(requests)==80
            assert len({(r["session"],r["turn"]) for r in requests})==80
            assert all(r["output_tokens"]==len(r["token_offsets_s"])==64 for r in requests)
    elif section=="a2":
        controls=sorted((root/"off").glob("*/positions.parquet"))
        lengths={int(f.parent.name.split("-")[0][1:]) for f in controls}
        assert lengths in ({1792},{1792,7936})
        assert {f.parent.name for f in controls}=={f"p{p}-j0-k{k}" for p in lengths for k in (2,3,5)}
        depth_pairs=((3,3),(5,3),(2,3),(1,3),(3,2),(3,5),(2,5))
        assert {f.name for f in (root/"full").glob("p*")}=={f"p{p}-j{j}-k{k}" for p in lengths for j,k in depth_pairs}
        for file in controls+sorted((root/"full").glob("*/positions.parquet")):
            table=pq.read_table(file)
            prefix=table["prefix"][0].as_py()
            assert table.num_rows==256*({1792:60,7936:30}[prefix])
    elif section=="a3":
        assert {f.name for f in root.glob("d*-r*")}=={"d2-r1","d3-r1","d3-r2","d5-r1"}
        fixed_ids=None
        for folder in sorted(root.glob("d*-r*")):
            qq=[r for f in folder.glob("from-*/questions*.parquet") for r in pq.read_table(f).to_pylist()]
            rr=[r for f in folder.glob("from-*/requests*.parquet") for r in pq.read_table(f).to_pylist()]
            assert len(qq)==len(rr)==len({r["problem"] for r in qq})
            assert {r["problem"] for r in qq}=={r["problem"] for r in rr}
            assert len(qq) in (200,300)
            group={r["problem"] for r in qq}
            if fixed_ids is None:fixed_ids=group
            assert group==fixed_ids
        control=pq.read_table(root/f"controls-{len(fixed_ids)}"/"references.parquet").to_pylist()
        assert {r["problem"] for r in control if r["passed"]}==fixed_ids
    elif section=="b-worker":
        from collections import Counter
        records=[r for f in root.glob("positions*.parquet") for r in pq.read_table(f).to_pylist()]
        counted=Counter((r["config"],r["phase"],r["seed"]) for r in records)
        labels={*(f"a-d{d}" for d in (1,2,3,5)),*(f"b-{kind}-d{d}" for kind in ("size","replace") for d in (2,3)),"c-5-3","c-3-2","size-matched-5-3","size-matched-3-2"}
        expected={(label,phase,seed):(8 if label.startswith("a-") else 4)*n
                  for label in labels for phase,n in (("prefill",16),("decode",1)) for seed in range(8)}
        assert counted==expected
        assert all(r["bit_equal"] for r in records if r["config"].startswith("a-"))
        noise=pq.read_table(root/"noise-comparisons.parquet").to_pylist()
        assert all(r["within"] for r in noise if r["seed"] is None)
    elif section=="b-service":
        summary=pq.read_table(root/"summary.parquet").to_pylist()
        assert {r["test"] for r in summary}=={"e","f","g-mixed","g-noise","g-noise-matched"}
        assert all(r["value"]==0 for r in summary if r["test"] in ("e","f") and r["metric"]!="positions")
    elif section=="c":
        combos={p.name for p in root.iterdir() if p.is_dir()}
        assert {"2-3-50","2-3-90","2-5-90","d2","d3","d5"}<=combos
        for combo in combos:
            regression=combo.startswith("d")
            systems=("all-max","merged") if regression else ("all-max","all-min","sliced","merged")
            for system in systems:
                folder=root/combo/system
                loads={p.name for p in folder.glob("*-c*") if p.is_dir()}
                if regression:
                    assert loads=={"closed-c8","closed-c32"}
                else:
                    assert {"closed-c32","poisson85-c32"}<=loads
                for load in loads:
                    out=folder/load
                    assert (out/"complete").is_file()
                    closed=load.startswith("closed")
                    trials=list(out.glob("r*/summary.parquet"))
                    assert len(trials)==(3 if closed else 2)
                    for file in trials:
                        raw=[r for f in file.parent.glob("requests*.parquet") for r in pq.read_table(f).to_pylist()]
                        assert len(raw)==len({r["request_id"] for r in raw})==(128 if closed else 480)
                        assert all(r["output_tokens"]==len(r["token_offsets_s"])==64 for r in raw)
                        assert all(all(t<=t_next for t,t_next in zip(r["token_offsets_s"],r["token_offsets_s"][1:])) for r in raw)
                        assert list(file.parent.glob("steps*.parquet"))
    print(f"{section}: {pairs} CSV/Parquet pairs, {rows} rows, largest CSV {largest} bytes")


if __name__=="__main__":
    import sys
    csv.field_size_limit(min(sys.maxsize,2**31-1))
    p=argparse.ArgumentParser()
    p.add_argument("section")
    verify(p.parse_args().section)
