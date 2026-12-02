"""Plot part 1b completion intervals. Input values are in milliseconds."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

file=Path(__file__).resolve()
with file.with_suffix(".csv").open() as f:
    rows=[r for r in csv.DictReader(f) if int(r["samples"])>0]
fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
for depth in (2,3,5):
    part=sorted((r for r in rows if int(r["depth"])==depth),key=lambda r:int(r["decode_requests"]))
    x=[int(r["decode_requests"]) for r in part]
    ax.plot(x,[float(r["median_ms"]) for r in part],marker="o",label=f"{depth} passes")
    ax.fill_between(x,[float(r["p10_ms"]) for r in part],[float(r["p90_ms"]) for r in part],alpha=.13)
ax.set(title="Pure decode steps overlapping the preceding step",xlabel="Decode requests per step",
       ylabel="Time between completions (ms)")
ax.legend(title="Median, shading P10–P90")
fig.savefig(file.with_suffix(".pdf"))
