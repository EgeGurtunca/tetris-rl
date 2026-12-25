"""Makes the GIFs and videos for the README: one test game per agent, one frame per placed piece.

The agent picks a final placement (column and rotation) for each piece. Each GIF is the whole game with one frame
per piece. Each .mp4 is its first CLIP pieces drawn like normal Tetris: the piece slides from the spawn column to
its column at the top and falls one row per frame, and full rows flash before they clear (only drawn, the agent
still decides the placement at once). The videos stay under GitHub's 10 MB limit, to drag into the README editor.

Run: python make_gifs.py   (writes gifs/*.gif and gifs/*.mp4, a few minutes)
The library's own render() fails with new numpy versions, so the board is drawn here from the observation.
"""
import copy
import json
from pathlib import Path

import gymnasium as gym
import cv2
import numpy as np
from PIL import Image, ImageDraw
from tetris_gymnasium.envs import Tetris  # needed so gym knows the Tetris environment

import train

ROOT = Path(__file__).parent
CELL = 20          # pixels per board cell
HEADER = 34        # pixels for the text above the board
LIMIT = 5000       # a game stops after this many pieces, as in test_long.py
SPEED = 20         # milliseconds per piece in the GIF (50 pieces per second)
FPS = 60           # frames per second in the video (one frame = one row of falling)
CLIP = 150         # pieces in the video
WHITE, BLACK, RED = 9, 10, 11  # palette entries after the 9 board colours
TRAIN_SEED = "1"   # training seed whose weights are shown (its stages differ the most)
SEED = 10_100      # its first test game
BEST = "q_alpha0.01to0.001_gamma0.9"   # the run whose training stages are shown
FAIL = "q_alpha0.01to0.001_gamma0.99"  # a run that collapsed


def weights(run, episode):
    # w of TRAIN_SEED at a test point during training (saved every 25 games)
    path = sorted((ROOT / "results").glob(f"{run}_[0-9]*.json"))[-1]
    data = json.loads(path.read_text())
    curve = data["runs"][TRAIN_SEED]
    return [p["w"] for p in curve if p["episode"] == episode][0], data["settings"]["GAMMA"]


def frame(env, title, lines, piece, over=False, board=None):
    u = env.unwrapped
    if board is None:
        board = u._get_obs()["board"]
    board = board[: u.height, u.padding: u.padding + u.width]
    # palette images (1 byte per pixel): a whole game can be thousands of frames
    palette = [c for p in u.pixels for c in p.color_rgb] + [255, 255, 255, 0, 0, 0, 220, 0, 0]
    img = Image.fromarray(board.astype(np.uint8), "P").resize((u.width * CELL, u.height * CELL), Image.NEAREST)
    out = Image.new("P", (img.width, img.height + HEADER), WHITE)
    out.putpalette(palette)
    out.paste(img, (0, HEADER))
    draw = ImageDraw.Draw(out)
    draw.text((4, 3), title, fill=BLACK)
    draw.text((4, 18), f"piece {piece}   lines {lines}" + ("   GAME OVER" if over else ""), fill=RED if over else BLACK)
    return out


def falling(env, a, title, lines, piece):
    # frames of the piece moving to its place, the same placement the wrapper's step() makes
    u = env.unwrapped
    t = copy.deepcopy(u.active_tetromino)
    for _ in range(a % 4):
        t = u.rotate(t)
    x_end = a // 4 + u.padding - u.active_tetromino.matrix.shape[1] // 2
    y_end = 0
    while not u.collision(t, x_end, y_end + 1):
        y_end += 1
    step = 1 if x_end >= u.x else -1
    path = [(x, 0) for x in range(u.x, x_end, step)] + [(x_end, y) for y in range(y_end + 1)]
    out = []
    for x, y in path:
        if not u.collision(t, x, y):
            out.append(frame(env, title, lines, piece, board=u.project_tetromino(t, x, y)))
    landed = u.project_tetromino(t, x_end, y_end)
    full = np.all(landed[: u.height, u.padding: u.padding + u.width] > 0, axis=1)
    if full.any():  # flash the full rows white for a few frames
        flash = landed.copy()
        flash[: u.height][full, u.padding: u.padding + u.width] = WHITE
        out += [frame(env, title, lines, piece, board=landed)] * 4 + [frame(env, title, lines, piece, board=flash)] * 6
    return out


def record(name, title, w, eps=0.0, gamma=0.9):
    train.GAMMA = gamma  # the move is picked with r + gamma * V, as in training
    env = train.make_env()
    rng = np.random.default_rng(SEED)
    obs, info = env.reset(seed=SEED)
    cells_now, lines_total = 0, 0
    frames = [frame(env, title, 0, 0)]
    clip = [frames[0]]
    for piece in range(1, LIMIT + 1):
        feats, reward, ends, lines, cells, legal = train.candidates(obs, info, cells_now)
        if rng.random() < eps:
            a = int(rng.choice(legal))
        else:
            a = int(legal[np.argmax(train.q_values(np.array(w), feats, reward, ends)[legal])])
        if piece <= CLIP:
            clip += falling(env, a, title, lines_total, piece)
        obs, _, done, _, info = env.step(a)
        cells_now = cells[a]
        lines_total += int(lines[a])
        frames.append(frame(env, title, lines_total, piece))
        if piece <= CLIP:
            clip.append(frames[-1])
        if done:
            frames.append(frame(env, title, lines_total, piece, over=True))
            clip.append(frames[-1])
            break
    durations = [SPEED] * (len(frames) - 1) + [2000]  # hold the last frame for 2 seconds
    out = ROOT / "gifs" / f"{name}.gif"
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    clip += [clip[-1]] * 2 * FPS  # hold the last frame for 2 seconds
    size = (clip[0].width * 2, clip[0].height * 2)
    video = cv2.VideoWriter(str(out.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"avc1"), FPS, size)  # H.264 plays in browsers
    for f in clip:
        video.write(cv2.cvtColor(np.array(f.convert("RGB").resize(size, Image.NEAREST)), cv2.COLOR_RGB2BGR))
    video.release()
    kb = lambda path: path.stat().st_size // 1024
    print(f"{out.name}: {piece} pieces, {lines_total} lines, {kb(out)} KB; video {kb(out.with_suffix('.mp4'))} KB")


record("random", "Random agent", np.zeros(4), eps=1.0)
record("heuristic", "Hand-tuned heuristic", train.HEURISTIC_W)
for ep, stage in [(25, "early"), (50, "middle"), (300, "final")]:
    w, g = weights(BEST, ep)
    record(f"q_{stage}", f"Q-learning, {ep} games", w, gamma=g)
w, g = weights(FAIL, 300)
record("q_collapsed", "Q-learning, gamma 0.99", w, gamma=g)
