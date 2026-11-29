from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

path = Path(__file__).resolve()
data = pd.read_csv(path.with_suffix(".csv"), comment="#")

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for depth, values in data.groupby("depth"):
    values = values.sort_values("decode_requests")
    ax.plot(values.decode_requests, values.median_ms, marker=".", label=f"{depth} passes")
ax.set_xlabel("Decode requests in the step")
ax.set_ylabel("Median time between completions (ms)")
ax.set_title("Overlapping pure decode steps · at least 15 per point")
ax.legend()

fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", metadata={"Creator": "matplotlib"})
