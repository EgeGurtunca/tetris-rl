"""Learning curves from results/*.json: mean over seeds with a +-1 std band; baselines as dashed lines.

python plot.py   ->  results/curves.png, plus a table of final lines per game
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------- Settings ----------------
FILES = []              # e.g. ["q_alpha0.01_gamma0.9.json", "random.json"]; empty = every file
METRIC = "lines"        # "lines", "placements" or "reward"
OUT = "curves.png"
# -------------------------------------------

results = Path(__file__).parent / "results"
paths = [results / f for f in FILES] or sorted(results.glob("*.json"))
for path in paths:
    runs = list(json.loads(path.read_text())["runs"].values())
    values = np.array([[point[METRIC] for point in curve] for curve in runs])  # seeds x eval points
    mean, std = values.mean(0), values.std(0)
    final = values[:, -1]
    print(f"{path.stem:40s} final {METRIC}: {final.mean():7.1f} +- {final.std():.1f}  ({len(runs)} seeds)")
    if len(mean) == 1:  # a baseline: no training, one number
        plt.axhline(mean[0], linestyle="--", label=path.stem)
        continue
    episodes = [point["episode"] for point in runs[0]]
    plt.plot(episodes, mean, label=path.stem)
    plt.fill_between(episodes, mean - std, mean + std, alpha=0.2)

plt.xlabel("training games")
plt.ylabel(f"{METRIC} per evaluation game")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(results / OUT, dpi=150, bbox_inches="tight")
print("saved", results / OUT)
