"""Teacher-forced next-token scores and pass-count agreement at fixed batch size eight."""
import torch
import pyarrow.parquet as pq
from stage1_common import args, base, gap_class, ids, load, passes, put, rows_for, save, windows


@torch.inference_mode()
def main(model=None):
    a = args()
    noise = pq.read_table(a.out/"noise.parquet").to_pylist()
    reference = {(r["dataset"], r["window"], r["pos"]):r for r in noise}
    seqs = windows(a.smoke)
    model = load() if model is None else model
    records = []
    for offset in range(0, len(seqs), 8):
        group = seqs[offset:offset+8]
        inputs = ids([t[:-1] for _,_,t in group])
        batch_rows = [rows_for(label, index, tokens) for label,index,tokens in group]
        for k in range(1, 6):
            passes(model, k)
            logits = model(inputs, use_cache=False).logits
            for lane, (label,index,tokens) in enumerate(group):
                v = base(logits[lane], ids(tokens[1:]))
                rows = batch_rows[lane]
                put(rows, {n:v[n] for n in ("ref_id", "gap_steps", "nll")}, f"p{k}_")
                if k == 3:
                    for r in rows:
                        ref = reference[label,index,r["pos"]]
                        assert (r["p3_ref_id"],r["input_id"],r["target"]) == (ref["batch8_id"],ref["input_id"],ref["target"])
            del logits
        for rows in batch_rows:
            for r in rows:
                for k in (2, 3):
                    r[f"p{k}_class"] = gap_class(r[f"p{k}_gap_steps"])
            records.extend(rows)
        print("agreement windows",offset+len(group),flush=True)
    save(records, a.out/"agreement.parquet")


if __name__ == "__main__":
    main()
