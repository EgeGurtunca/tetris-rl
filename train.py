"""CMP4501 Group 15 - Tetris with linear Q-learning and SARSA.

Change the settings below and run: python train.py
The results are saved in the results folder. Use plot.py to draw them.
"""
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from tetris_gymnasium.envs import Tetris  # needed so gym knows the Tetris environment
from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation

# ---------------- Settings ----------------
METHOD = "q"            # "q" (Q-learning), "sarsa", "random" or "heuristic"
SEEDS = [0, 1, 2, 3, 4]
EPISODES = 300          # training games per seed
ALPHA = 0.01            # learning rate at the start
ALPHA_END = ALPHA       # alpha goes down in a straight line to ALPHA_END over the training games (same = no decay)
GAMMA = 0.9             # discount factor
EPS_START = 1.0         # epsilon goes down from EPS_START to EPS_END
EPS_END = 0.05          # during the first EPS_DECAY games
EPS_DECAY = 150
LINE_REWARD = 10        # reward for one placement = 1 + LINE_REWARD * lines^2
GAME_OVER = -20         # reward when the game is lost
MAX_PLACEMENTS = 500    # a game stops after this many pieces
EVAL_EVERY = 25         # test the agent every EVAL_EVERY training games
EVAL_GAMES = 5          # number of test games
if METHOD == "q" or METHOD == "sarsa":
    RUN_NAME = f"{METHOD}_alpha{ALPHA}_gamma{GAMMA}"
    if ALPHA_END != ALPHA:
        RUN_NAME = f"{METHOD}_alpha{ALPHA}to{ALPHA_END}_gamma{GAMMA}"
    if GAME_OVER != -20:
        RUN_NAME += f"_gameover{GAME_OVER}"
else:
    RUN_NAME = METHOD
# ------------------------------------------

# weights we picked by hand for the heuristic baseline: height, holes, bumpiness, bias
HEURISTIC_W = np.array([-1.0, -4.0, -0.5, 0.0])


def make_env():
    # With these wrappers one action is one placement (column + rotation, 40 actions).
    # The observation has one row per placement: the features of the board after that placement
    # (10 column heights, max height, holes, bumpiness).
    env = gym.make("tetris_gymnasium/Tetris")
    return GroupedActionsObservations(env, observation_wrappers=[FeatureVectorObservation(env)])


def candidates(obs, info, cells_now):
    # features, reward and game over for every placement
    raw = obs.astype(float)
    height = raw[:, :10].sum(axis=1)
    holes = raw[:, 11]
    bump = raw[:, 12]

    # our features, divided so they are all around 0-1, plus a bias
    feats = np.zeros((len(raw), 4))
    feats[:, 0] = height / 200
    feats[:, 1] = holes / 200
    feats[:, 2] = bump / 100
    feats[:, 3] = 1.0

    # if a placement ends the game, the wrapper gives a row of zeros
    # (an empty board after a perfect clear would also look like this, but we never saw it)
    ends = raw.sum(axis=1) == 0

    # number of filled cells = column heights - holes
    # a piece adds 4 cells and a cleared line removes 10, so we can find the cleared lines
    cells = height - holes
    lines = np.round((cells_now + 4 - cells) / 10).astype(int)
    lines[ends] = 0

    reward = 1 + LINE_REWARD * lines ** 2
    reward[ends] = GAME_OVER
    legal = np.flatnonzero(info["action_mask"])
    return feats, reward, ends, lines, cells, legal


def q_values(w, feats, reward, ends):
    # Q(s, a) = r + gamma * V(board after a), where V(board) = w . features
    # after a game over there is no next board, so V = 0
    v = feats @ w
    v[ends] = 0.0
    return reward + GAMMA * v


def play(env, seed, w, eps=0.0, learn=None, rng=None, alpha=0.0):
    # plays one game; if learn is "q" or "sarsa" it also updates w
    if rng is None:
        rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    cells_now = 0
    total_lines = 0
    total_reward = 0.0
    prev = None  # features of the board after our last placement

    for step in range(1, MAX_PLACEMENTS + 1):
        feats, reward, ends, lines, cells, legal = candidates(obs, info, cells_now)
        q = q_values(w, feats, reward, ends)

        # epsilon-greedy
        if rng.random() < eps:
            a = int(rng.choice(legal))
        else:
            a = int(legal[np.argmax(q[legal])])

        if learn and prev is not None:
            # this is the only difference between Q-learning and SARSA
            if learn == "sarsa":
                target = q[a]              # value of the action we really take
            else:
                target = q[legal].max()    # value of the best action
            w += alpha * (target - prev @ w) * prev

        obs, _, done, _, info = env.step(a)
        total_lines += lines[a]
        total_reward += reward[a]
        cells_now = cells[a]
        if ends[a]:
            prev = None
        else:
            prev = feats[a]

        if done:
            # the piece fit but the next piece had no space, so that board was a losing board
            if prev is not None:
                total_reward += GAME_OVER
                if learn:
                    w += alpha * (GAME_OVER - prev @ w) * prev
            break
    return int(total_lines), step, float(total_reward)


def evaluate(env, w, seed):
    # plays EVAL_GAMES games without exploration and returns the averages
    lines, placements, rewards = [], [], []
    for k in range(EVAL_GAMES):
        result = play(env, 10_000 + seed * 100 + k, w)
        lines.append(result[0])
        placements.append(result[1])
        rewards.append(result[2])
    return {"lines": float(np.mean(lines)), "placements": float(np.mean(placements)),
            "reward": float(np.mean(rewards))}


def main():
    env = make_env()
    start = time.time()
    runs = {}
    for i, seed in enumerate(SEEDS):
        if METHOD == "random" or METHOD == "heuristic":
            # no training, just play the test games
            if METHOD == "heuristic":
                w = HEURISTIC_W.copy()
                eps = 0.0
            else:
                w = np.zeros(4)
                eps = 1.0  # always a random placement
            lines, placements, rewards = [], [], []
            for k in range(EVAL_GAMES):
                result = play(env, 10_000 + seed * 100 + k, w, eps=eps)
                lines.append(result[0])
                placements.append(result[1])
                rewards.append(result[2])
            runs[seed] = [{"episode": 0, "lines": float(np.mean(lines)),
                           "placements": float(np.mean(placements)), "reward": float(np.mean(rewards))}]
            print(f"PROGRESS {i + 1}/{len(SEEDS)} seed {seed}: lines {runs[seed][0]['lines']:.1f}", flush=True)
            continue

        w = np.zeros(4)
        rng = np.random.default_rng(seed)
        curve = []
        for ep in range(1, EPISODES + 1):
            # epsilon goes down in a straight line, then stays at EPS_END
            eps = EPS_START + min((ep - 1) / EPS_DECAY, 1.0) * (EPS_END - EPS_START)
            alpha = ALPHA + (ep - 1) / max(EPISODES - 1, 1) * (ALPHA_END - ALPHA)
            play(env, seed * 100_000 + ep, w, eps, METHOD, rng, alpha)
            if ep % EVAL_EVERY == 0:
                result = evaluate(env, w, seed)
                result["episode"] = ep
                result["w"] = w.tolist()
                curve.append(result)
                print(f"PROGRESS {i * EPISODES + ep}/{len(SEEDS) * EPISODES} seed {seed} game {ep}: "
                      f"eval lines {result['lines']:.1f}  w={np.round(w, 2).tolist()}  ({time.time() - start:.0f} s)", flush=True)
        runs[seed] = curve

    # save the settings and the results; the time in the file name keeps every run in its own file
    settings = {}
    for name, value in globals().items():
        if name.isupper() and isinstance(value, (int, float, str, list)):
            settings[name] = value
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(__file__).parent / "results" / f"{RUN_NAME}_{stamp}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"settings": settings, "runs": runs}, indent=1))

    final = [curve[-1]["lines"] for curve in runs.values()]
    print(f"{RUN_NAME}: final lines per game {np.mean(final):.1f} +- {np.std(final):.1f}  -> {out}")

    # also add one line to results/log.tsv
    log = out.parent / "log.tsv"
    names = ["METHOD", "ALPHA", "ALPHA_END", "GAMMA", "EPS_END", "EPS_DECAY", "LINE_REWARD", "GAME_OVER", "EPISODES", "SEEDS"]
    new_file = not log.exists()
    with open(log, "a", encoding="utf-8") as f:
        if new_file:
            f.write("time\tfile\t" + "\t".join(n.lower() for n in names) + "\tfinal_lines_mean\tfinal_lines_std\tseconds\n")
        row = [stamp, out.name] + [str(settings[n]) for n in names]
        row += [f"{np.mean(final):.1f}", f"{np.std(final):.1f}", f"{time.time() - start:.0f}"]
        f.write("\t".join(row) + "\n")


if __name__ == "__main__":
    main()
