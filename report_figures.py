"""Figures for the README: one plot per experiment, from results/*.json and results/long/*.json.

python report_figures.py   ->  figures/*.png
Each curve is the mean over 5 seeds with a +-1 std band; baselines are dashed lines.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "figures"


def load(stem, long=False):
    folder = ROOT / "results" / "long" if long else ROOT / "results"
    # the time stamp starts with a digit, so "q_alpha0.01_gamma0.9" does not match the "_gameover0" files
    return json.loads(sorted(folder.glob(f"{stem}_[0-9]*.json"))[-1].read_text())


def curve(ax, stem, label):
    runs = list(load(stem)["runs"].values())
    values = np.array([[p["lines"] for p in c] for c in runs])
    if values.shape[1] == 1:  # baseline: no training
        ax.axhline(values.mean(), linestyle="--", color="gray" if "random" in stem else "black", label=label)
        return
    episodes = [p["episode"] for p in runs[0]]
    mean, std = values.mean(0), values.std(0)
    ax.plot(episodes, mean, label=label)
    ax.fill_between(episodes, mean - std, mean + std, alpha=0.2)


def figure(name, panels, title):
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), sharey=True, squeeze=False)
    for ax, (sub, lines) in zip(axes[0], panels):
        for stem, label in lines:
            curve(ax, stem, label)
        ax.set_title(sub)
        ax.set_xlabel("training games")
        ax.set_ylim(-5, 210)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("lines per test game (cap 500 pieces)")
    fig.suptitle(title)
    fig.savefig(OUT / f"{name}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


OUT.mkdir(exist_ok=True)
base = [("heuristic", "hand-tuned heuristic"), ("random", "random")]

figure("main", [("Q-learning vs SARSA", [
    ("q_alpha0.01to0.001_gamma0.9", "Q-learning"),
    ("sarsa_alpha0.01to0.001_gamma0.9", "SARSA")] + base)],
    "Main result (alpha 0.01 -> 0.001, gamma 0.9)")

figure("alpha", [(name, [
    (f"{m}_alpha0.001_gamma0.9", "alpha 0.001"),
    (f"{m}_alpha0.01_gamma0.9", "alpha 0.01"),
    (f"{m}_alpha0.05_gamma0.9", "alpha 0.05"),
    (f"{m}_alpha0.01to0.001_gamma0.9", "alpha 0.01 -> 0.001")]) for m, name in [("q", "Q-learning"), ("sarsa", "SARSA")]],
    "Step size alpha (gamma 0.9)")

figure("gamma", [(name, [
    (f"{m}_alpha0.01_gamma0.9", "gamma 0.9, alpha 0.01"),
    (f"{m}_alpha0.01_gamma0.99", "gamma 0.99, alpha 0.01"),
    (f"{m}_alpha0.01to0.001_gamma0.9", "gamma 0.9, alpha 0.01 -> 0.001"),
    (f"{m}_alpha0.01to0.001_gamma0.99", "gamma 0.99, alpha 0.01 -> 0.001")]) for m, name in [("q", "Q-learning"), ("sarsa", "SARSA")]],
    "Discount factor gamma")

figure("reward", [(name, [
    (f"{m}_alpha0.01_gamma0.9", "game over -20"),
    (f"{m}_alpha0.01_gamma0.9_gameover0", "game over 0")]) for m, name in [("q", "Q-learning"), ("sarsa", "SARSA")]],
    "Game-over penalty (alpha 0.01, gamma 0.9)")

# long test: final weights, games of up to 5000 pieces
rows = [("random", None), ("heuristic", "heuristic"),
        ("Q a0.01", "q_alpha0.01_gamma0.9"), ("SARSA a0.01", "sarsa_alpha0.01_gamma0.9"),
        ("Q a0.01->0.001", "q_alpha0.01to0.001_gamma0.9"), ("SARSA a0.01->0.001", "sarsa_alpha0.01to0.001_gamma0.9"),
        ("SARSA g0.99", "sarsa_alpha0.01_gamma0.99")]
means, stds = [], []
for _, stem in rows:
    if stem is None:
        means.append(0.0)
        stds.append(0.0)
        continue
    seed_means = [np.mean(v) for v in load(stem, long=True)["seeds"].values()]
    means.append(np.mean(seed_means))
    stds.append(np.std(seed_means))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar([r[0] for r in rows], means, yerr=stds, capsize=4, color="tab:blue")
for i, m in enumerate(means):
    ax.text(i, m + 40, f"{m:.0f}", ha="center", fontsize=8)
ax.set_ylabel("lines per game (cap 5000 pieces)")
ax.set_title("Long test: final weights, 10 games per seed, mean +- std over 5 seeds")
ax.grid(alpha=0.3, axis="y")
plt.xticks(rotation=20, fontsize=8)
fig.savefig(OUT / "long.png", dpi=120, bbox_inches="tight")
print("saved", OUT / "long.png")
