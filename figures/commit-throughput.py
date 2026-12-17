"""Output throughput after each engine commit, from tables/stage8/table-02.csv.

480 requests, loop counts 1:2:6:2:1, 32 concurrent, two launches per system.
Bars are the mean of the two launches and the dots are the launches.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).resolve()
table = here.parents[1] / "tables" / "stage8" / "table-02.csv"
with table.open(encoding="utf-8") as f:
    rows = list(csv.reader(f))[1:]

runs = {}
for row in rows:
    system = row[0].split("-", 1)[1]
    runs.setdefault(system, []).append(float(row[5]))

order = [
    ("fixed3", "every request at 3 passes", "#b8b8b8"),
    ("all-max", "every request at 5 passes", "#b8b8b8"),
    ("c1", "c1  per-request loop count", "#9fb7d4"),
    ("c2", "c2  + per-pass KV groups", "#9fb7d4"),
    ("c3", "c3  + CUDA graphs per count", "#5b87b8"),
    ("c4", "c4  + prefix reuse across counts", "#5b87b8"),
    ("c5", "c5  + mixed-count decode", "#1f4e8c"),
]

fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
for i, (key, label, color) in enumerate(order):
    values = runs[key]
    mean = sum(values) / len(values)
    y = len(order) - 1 - i
    ax.barh(y, mean, height=0.62, color=color)
    ax.scatter(values, [y] * len(values), s=9, color="#222222", zorder=3)
    ax.text(max(values) + 14, y, f"{mean:.0f}", va="center", fontsize=9)
ax.axhline(4.5, color="#dddddd", linewidth=0.8)
ax.set_yticks(range(len(order)), [label for _, label, _ in reversed(order)], fontsize=9)
ax.set_xlabel("Output tokens per second")
ax.set_xlim(0, 900)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("TML-d24-varloop, loop counts 1:2:6:2:1, 32 concurrent requests", fontsize=10, loc="left")
fig.savefig(here.with_suffix(".png"), dpi=200)
fig.savefig(here.with_suffix(".pdf"))
