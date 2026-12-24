"""Long test: plays the trained agents again with a much higher piece limit.

Training stops a game after 500 pieces, so no agent can clear more than 200 lines (500 * 4 cells / 10).
Good agents reach that, so here the final weights of a run play test games of up to 5000 pieces (2000 lines).
Nothing is trained again. Run: python test_long.py results/<run>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import train

LIMIT = 5000      # pieces per test game
GAMES = 10        # test games per seed (the first 5 are the same games as the normal test)

path = Path(sys.argv[1])
run = json.loads(path.read_text())
settings = run["settings"]
# the agent picks its move with these, so they must be the same as in training
train.GAMMA = settings["GAMMA"]
train.LINE_REWARD = settings["LINE_REWARD"]
train.GAME_OVER = settings["GAME_OVER"]
train.MAX_PLACEMENTS = LIMIT

env = train.make_env()
start = time.time()
out = {"limit": LIMIT, "games": GAMES, "from": path.name, "seeds": {}}
for i, (seed, curve) in enumerate(run["runs"].items()):
    if settings["METHOD"] == "heuristic":
        w = train.HEURISTIC_W.copy()
    else:
        w = np.array(curve[-1]["w"])
    lines = []
    for k in range(GAMES):
        result = train.play(env, 10_000 + int(seed) * 100 + k, w)
        lines.append(result[0])
        print(f"PROGRESS {i * GAMES + k + 1}/{len(run['runs']) * GAMES} seed {seed} game {k}: "
              f"{result[0]} lines, {result[1]} pieces ({time.time() - start:.0f} s)", flush=True)
    out["seeds"][seed] = lines

means = [np.mean(v) for v in out["seeds"].values()]
print(f"{path.stem}: {np.mean(means):.1f} +- {np.std(means):.1f} lines per game (limit {LIMIT} pieces)")
(path.parent / "long").mkdir(exist_ok=True)
(path.parent / "long" / path.name).write_text(json.dumps(out, indent=1))
