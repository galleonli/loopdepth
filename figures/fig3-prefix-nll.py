from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

path = Path(__file__).resolve()
data = pd.read_csv(path.with_suffix(".csv"), comment="#")

fig, ax = plt.subplots(figsize=(7.6, 4), layout="constrained")
pairs = sorted(set(zip(data.source_depth, data.target_depth)), key=lambda p: (p[1], p[0]))
for i, (length, g) in enumerate(data.groupby("prefix")):
    values = g.set_index(["source_depth", "target_depth"]).loc[pairs]
    ax.bar([j + (i - 0.5) * .36 for j in range(len(pairs))], values.delta_nll, .34,
           label=f"{length:,} prefix tokens")
ax.axhline(0, color="black", linewidth=.7)
ax.set_xticks(range(len(pairs)), [f"{j}→{k}" for j, k in pairs])
ax.set_xlabel("Prefix source → target depth")
ax.set_ylabel("Mean NLL change (nats/token)")
ax.set_title("Full prefix reuse minus cold target · 256 suffix positions")
ax.legend()

fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", metadata={"Creator": "matplotlib"})
