"""Compare the bounded, cached suffix scores with the preceding off implementation."""
import pyarrow.parquet as pq
from common import HERE, write_records
from part1 import compare_rankings, read_rows
from part3_cache import PAIRS

def main():
    base = HERE / "part3b"
    rows = []
    for j, k in PAIRS:
        name = f"j{j}-k{k}"
        old, new = [base / system / name for system in ("off-stage2b", "off")]
        def hits(directory):
            return {(r["dataset"], r["window"]): r["scheduler_hit_tokens"]
                    for r in pq.read_table(directory/"requests.parquet").to_pylist()
                    if r["role"] == "target"}
        before, after = hits(old), hits(new)
        assert before.keys() == after.keys() and len(before) == 200
        rows.append(dict(source_depth=j, target_depth=k, windows=len(before),
                         different_hit_counts=sum(before[x] != after[x] for x in before),
                         **compare_rankings(read_rows(old,"positions"), read_rows(new,"positions"))))
    write_records(base / "off-version-comparison", rows)

if __name__ == "__main__":
    main()
