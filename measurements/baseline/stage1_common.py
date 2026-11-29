"""Shared inputs, model loading, and per-position metrics for the TML measurements."""
import argparse
import os
from pathlib import Path


import pyarrow as pa
import pyarrow.parquet as pq
import torch
from accelerate import dispatch_model
from huggingface_hub import hf_hub_download
from transformers import (
    AutoTokenizer,
    Inkling2LoopForConditionalGeneration,
)


def top_two(z):
    first = z.argmax(-1)
    two = z.topk(2, dim=-1).indices
    second = torch.where(two[:, 0] == first, two[:, 1], two[:, 0])
    return first, second, z.gather(1, first[:, None])[:, 0], z.gather(1, second[:, None])[:, 0]


REV = "91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d"
SNAP = Path(os.environ["HF_HOME"]) / "hub/models--thinkingmachines--TML-d24-varloop-research/snapshots" / REV


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def load():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        SNAP, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager",
        device_map={"": "cpu"}).eval()
    # Keep the recurrent core resident. Only five single-visit feed-forwards are offloaded.
    mapping = {name: 0 for name, _ in model.named_children()}
    del mapping["model"]
    mapping.update({"model." + n: 0 for n, _ in model.model.named_children()})
    del mapping["model.language_model"]
    mapping.update({"model.language_model." + n: 0 for n, _ in model.model.language_model.named_children()})
    del mapping["model.language_model.layers"]
    mapping["model.vision_tower"] = "cpu"
    for i, layer in enumerate(model.model.language_model.layers):
        for name, _ in layer.named_children():
            mapping[f"model.language_model.layers.{i}.{name}"] = "cpu" if i < 5 and name == "mlp" else 0
    model = dispatch_model(model, device_map=mapping, main_device=0)
    return model.eval()


def windows(smoke):
    tok = AutoTokenizer.from_pretrained(SNAP)
    result = []
    specs = [
        ("wiki", "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
         "wikitext-103-raw-v1/test-00000-of-00001.parquet", 6 if smoke else 150),
        ("he", "openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
         "openai_humaneval/test-00000-of-00001.parquet", 2 if smoke else 50)]
    for label, repo, rev, f, count in specs:
        rows = pq.read_table(hf_hub_download(repo, f, repo_type="dataset", revision=rev)).to_pylist()
        texts = [r["text"] if label == "wiki" else r["prompt"] + r["canonical_solution"] for r in rows]
        stream = tok.encode("\n\n".join(texts), add_special_tokens=False)
        assert len(stream) >= count * 256 + 1
        for i in range(count):
            result.append((label, i, stream[256*i:256*i+257]))
    return result


def ids(seq):
    return torch.tensor(seq, device="cuda")


def passes(model, k):
    model.model.language_model.config.loop_num_passes = k


def base(z, gold):
    a, b, x, y = top_two(z)
    step = torch.exp2(x.abs().clamp_min(torch.finfo(torch.bfloat16).tiny).log2().floor()-7)
    steps = (x-y)/step
    nll = torch.cat([v.double().logsumexp(-1) - v.gather(1, t[:, None]).squeeze(1).double()
                     for v, t in zip(z.split(16), gold.split(16))])
    if not torch.isfinite(nll).all() or not torch.isfinite(steps).all():
        raise ValueError("Non-finite reference scores")
    return dict(ref_id=a, second_id=b, top_logit=x, second_logit=y, gap_steps=steps, nll=nll)


def gap_class(g):
    if g == 0:
        return "tie"
    if 1 <= g <= 2:
        return "near"
    if g >= 3:
        return "large"
    return "fractional"


def compare(z, v):
    assert z.dtype == v.dtype == torch.float32 and z.shape == v.shape
    kl = []
    for r, t in zip(z.split(16), v.split(16)):
        p, q = r.double().log_softmax(-1), t.double().log_softmax(-1)
        kl.append((p.exp() * (p-q)).sum(-1))
    if not torch.isfinite(torch.cat(kl)).all():
        raise ValueError("Non-finite KL")
    return dict(id=v.argmax(-1), flip=v.argmax(-1) != z.argmax(-1),
                identical=(v.contiguous().view(torch.int32) == z.contiguous().view(torch.int32)).all(-1),
                kl=torch.cat(kl))


def rows_for(label, index, tokens, start=0):
    return [dict(dataset=label, window=index, pos=p, input_id=tokens[p], target=tokens[p+1])
            for p in range(start, 256)]


def put(rows, values, prefix=""):
    for key, tensor in values.items():
        for row, val in zip(rows, tensor.tolist(), strict=True):
            row[prefix + key] = val


def save(rows, dest):
    pq.write_table(pa.Table.from_pylist(rows), dest, compression="zstd")
