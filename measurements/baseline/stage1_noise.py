"""Three-pass repeatability and batch-size noise on fixed prefixes."""
import torch
from stage1_common import args, base, compare, gap_class, ids, load, passes, put, rows_for, save, windows


@torch.inference_mode()
def main(model=None):
    a = args()
    seqs = windows(a.smoke)
    model = load() if model is None else model
    passes(model, 3)
    records = []
    for offset in range(0, len(seqs), 8):
        group = seqs[offset:offset+8]
        inputs = ids([t[:-1] for _, _, t in group])
        batched = model(inputs, use_cache=False).logits
        for lane, (dataset, index, tokens) in enumerate(group):
            one = inputs[lane:lane+1]
            ref = model(one, use_cache=False).logits[0]
            rerun = model(one, use_cache=False).logits[0]
            rows = rows_for(dataset, index, tokens)
            put(rows, base(ref, ids(tokens[1:])))
            put(rows, compare(ref, rerun), "rerun_")
            put(rows, compare(ref, batched[lane]), "batch8_")
            for row in rows:
                row["ref_dtype"] = str(ref.dtype)
                row["gap_class"] = gap_class(row["gap_steps"])
            records.extend(rows)
        print("windows", offset+len(group), flush=True)
    save(records, a.out / "noise.parquet")


if __name__ == "__main__":
    main()
