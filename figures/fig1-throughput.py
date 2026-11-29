from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

path = Path(__file__).resolve()
data = pd.read_csv(path.with_suffix(".csv"), comment="#")

fig, ax = plt.subplots(figsize=(8.0, 4.1), layout="constrained")
mixes = list(data["mix"].drop_duplicates())
for i, (system, label) in enumerate([("all-min", "All shallow"), ("all-max", "All deep"),
                                      ("sliced", "Sliced"), ("merged", "Merged")]):
    values = data[data.system == system].set_index("mix").loc[mixes]
    x = [j + (i - 1.5) * 0.2 for j in range(len(mixes))]
    ax.bar(x, values["median"], 0.18, label=label)
    ax.errorbar(x, values["median"], yerr=[values["median"] - values["min"],
                values["max"] - values["median"]], fmt="none", color="black", capsize=3)
labels = []
for mix in mixes:
    a, b, share = map(int, mix.split("-"))
    labels.append(f"{a} / {b} passes\n{share}:{100-share}")
ax.set_xticks(range(len(mixes)), labels)
ax.set_ylabel("Output throughput (tokens/s)")
ax.set_title("Concurrency 32 · median and range of three runs")
ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.19))

fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", metadata={"Creator": "matplotlib"})
