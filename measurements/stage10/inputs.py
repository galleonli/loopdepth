"""Read the pinned stage 6 windows and retain the exact returned scores."""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S6 = ROOT.parent / "2026-11-28-stage6"
S7 = ROOT.parent / "2026-11-30-stage7"
S7B = ROOT.parent / "2026-11-30-stage7b"
S8 = ROOT.parent / "2026-12-01-stage8"
S9 = ROOT.parent / "2026-12-02-stage9"
sys.path.extend(map(str, (S6, S7, S7B, S8, S9)))
from service import MODELS, windows, write_records
from model_windows import get_windows


def jobs(model, depths):
    ids = windows() if model == "tml" else get_windows(model)
    names = sorted({ds for ds, _ in ids})
    assert len(names) == 2
    return [(i, names[i % 2], i // 2, i % depths + 1, ids[names[i % 2], i // 2])
            for i in range(40)]


def positions(meta, tokens, scores):
    assert len(tokens) == len(scores) == 64
    rows = []
    for pos, (token, top) in enumerate(zip(tokens, scores, strict=True)):
        assert len(top) in (5, 6) and token in top
        ids = sorted(top)
        rows.append(dict(**meta, position=pos, token_id=token, top_ids=ids,
                         logprob_bits=[struct.pack(">d", top[i]).hex() for i in ids],
                         chosen_bits=struct.pack(">d", top[token]).hex()))
    return rows
