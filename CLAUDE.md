# Setup instructions for Claude

This folder is a reinforcement learning project for a university course (CMP4501). The person who opened it wants
to run experiments with it and send the results back to their group. README.md has the same steps for humans.
Follow these steps in order and check each one before going on.

## 1. Look at the computer

- Find the OS (Windows, macOS or Linux) and use that OS's commands below.
- Find the Python version: `python --version` (Windows) or `python3 --version` (Mac/Linux). It must be 3.10 or newer.
  If it is missing or older, tell the person to install it from https://www.python.org/downloads/ (on Windows, with
  "Add python.exe to PATH" ticked). Do not install Python yourself.
- No graphics card is needed. Everything runs on the CPU.

## 2. Ask before downloading

Tell the person that `pip` will download tetris-gymnasium, numpy, matplotlib and their dependencies (jax, scipy, opencv) from PyPI
(about 250 MB to download, about 700 MB on disk) and wait for a yes.

## 3. Install

- Windows: `python -m venv .venv` then `.venv\Scripts\python -m pip install -r requirements.txt`
- Mac/Linux: `python3 -m venv .venv` then `.venv/bin/python -m pip install -r requirements.txt`, then
  `chmod +x start.command`

## 4. Check that it works

Run a short test without touching `train.py`: copy it to a temporary folder outside this one, change only
`SEEDS = [0]` and `EPISODES = 25` in the copy, and run the copy with the venv's Python from that temporary folder.
It takes about 10 to 30 seconds and ends with a line like `q_alpha0.01_gamma0.9: final lines per game ...`.
Delete the temporary folder afterwards, so no test results end up in this folder's `results/`.

## 5. Tell the person how to use it

- Which run to do is decided by the group: the table "Runs we need" in README.md. Ask the person which rows are
  theirs. If they ask you to, change the settings in `train.py` for that row and nothing else.
- They start a run by double-clicking `start.bat` (Windows) or `start.command` (Mac; the first time, right-click it
  and choose Open). A full run of q or sarsa takes about 1.5 hours; the window must stay open.
- Every run adds a `.json` file and a line in `results/log.tsv`. When they are done, they zip the whole `results/`
  folder and send it to the group.

## Rules

- Do not change the logic in `train.py` or `plot.py`. Only the settings block at the top of `train.py` may change,
  and only as the person asks.
- Do not delete or rename anything in `results/`.
- Do not use sudo or admin rights, and do not change system settings.
- If a step fails, show the person the error and what you think it means before trying something else.
