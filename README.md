# tetris-rl

CMP4501 course project (Group 15): linear Q-learning and SARSA on [Tetris-Gymnasium](https://github.com/Max-We/Tetris-Gymnasium),
10x20 board, one action = one placement (column and rotation). Runs on the CPU, on Windows and macOS. No graphics card
is needed.

**Using Claude Code?** Open this folder with it and say "set this up". `CLAUDE.md` tells it what to do.

## Install (once)

You need about 1 GB of free disk space (the packages take about 700 MB) and Python 3.10 or newer (https://www.python.org/downloads/; on Windows tick "Add python.exe to PATH").
In a terminal in this folder:

Windows:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
chmod +x start.command
```

## Run

1. Open `train.py` in a text editor and change the settings block at the top (`METHOD`, `ALPHA`, `GAMMA`, ...).
   Save the file.
2. Double-click `start.bat` (Windows) or `start.command` (Mac; the first time, right-click it and choose Open).
   Or run `python train.py` in a terminal with the venv active.
3. The window prints `PROGRESS i/n` lines while it trains, and the final result at the end. A full run (5 seeds,
   300 games) of Q-learning or SARSA takes about 1.5 hours on a laptop (our test: 82 minutes), because good games
   are long. Leave the window open.

Every run writes two things to `results/`:
- `<method>_..._<date>_<time>.json`: the settings and the learning curve of every seed.
- one line in `results/log.tsv`: time, file, the main settings, final lines per game (mean and std over seeds), seconds.

**When you are done, zip the whole `results/` folder and send it to the group.** Do not rename the files.

## Runs we need

Change only what the row says; everything else stays as it is in `train.py`. The group decides who runs which row.

| # | Change in `train.py` | Why |
|---|---|---|
| 1 | `METHOD = "random"` | baseline (fast) |
| 2 | `METHOD = "heuristic"` | baseline: hand-written weights (a few minutes) |
| 3 | `METHOD = "q"` | Q-learning, main run |
| 4 | `METHOD = "sarsa"` | SARSA, main run |
| 5 | `METHOD = "q"`, `ALPHA = 0.001` | learning rate |
| 6 | `METHOD = "sarsa"`, `ALPHA = 0.001` | learning rate |
| 7 | `METHOD = "q"`, `ALPHA = 0.05` | learning rate |
| 8 | `METHOD = "sarsa"`, `ALPHA = 0.05` | learning rate |
| 9 | `METHOD = "q"`, `GAMMA = 0.99` | discount factor |
| 10 | `METHOD = "sarsa"`, `GAMMA = 0.99` | discount factor |
| 11 | `METHOD = "q"`, `GAME_OVER = 0` | reward |
| 12 | `METHOD = "sarsa"`, `GAME_OVER = 0` | reward |

## Plot

`python plot.py` draws every file in `results/` to `results/curves.png` and prints the final numbers. Put the files
you want in `FILES` at the top of `plot.py`, or leave it empty for all of them.

## Files

- `train.py`: the agents and the training loop. The settings are at the top.
- `plot.py`: learning curves from `results/*.json`.
- `start.bat` (Windows) and `start.command` (Mac): double-click to run `train.py`.
- `results/`: made by the first run; send it back to the group.
