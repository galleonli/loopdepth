from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

path = Path(__file__).resolve()
data = pd.read_csv(path.with_suffix(".csv"), comment="#")

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 4.1), layout="constrained")
for ax, (length, group) in zip(axes, data.groupby("context")):
    pairs = sorted(set(zip(group.source_depth, group.target_depth)))
    for i, mode in enumerate(["off", "full"]):
        values = group[group["mode"] == mode].set_index(["source_depth", "target_depth"]).loc[pairs]
        x = [j + (i - .5) * .36 for j in range(len(pairs))]
        bars = ax.bar(x, values.p50_ms, .34, label=mode)
        ax.vlines(x, values.p50_ms, values.p95_ms, color="black", linewidth=1)
        ax.scatter(x, values.p95_ms, marker="_", color="black", s=30)
    ax.set_xticks(range(len(pairs)), [f"{j}→{k}" for j, k in pairs])
    ax.set_title(f"{length:,} context tokens")
    ax.set_xlabel("First → second turn depth")
axes[0].set_ylabel("Second-turn first-token time (ms)")
axes[-1].legend(title="Cross-depth reuse")
fig.suptitle("Median (bar) and 95th percentile (cap) across 40 sessions")

fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", metadata={"Creator": "matplotlib"})
