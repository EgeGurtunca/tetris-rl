# Tetris with linear Q-learning and SARSA

CMP4501 Introduction to AI and Expert Systems, Fall 2026, course project, Group 15.

| Name           | Student No |
| -------------- | ---------- |
| Ege Gürtunca  | 2202775    |
| Efe Erel       | 2201288    |
| Ege Arda Tekin | 2365822    |

## Abstract

We train two agents from the course, Q-learning and SARSA, to play Tetris. Both use the same linear value function
on four board features and the same reward. We compare them with a random agent and a hand-tuned heuristic, and run
experiments on the step size, the discount factor and the game-over penalty. Everything runs on a laptop CPU.

Both methods learn to clear lines for thousands of pieces. With a step size that decays from 0.01
to 0.001, Q-learning clears **1664 ± 167** lines per game and SARSA **1528 ± 293** in games of up to 5000 pieces
(5 seeds). The hand-tuned heuristic clears 1432 ± 156, so both are better on average, but each beats it in only 3
of the 5 seeds and the difference is not significant. The random agent clears 0. The difference between Q-learning
and SARSA is smaller than one standard deviation, so with 5 seeds we cannot call either method better. The step size
and the discount factor matter most: with a fixed α of 0.001 every seed reaches about 195 lines at some point and
then falls back (final 50 and 68 lines), a fixed α of 0.05 is unstable, and
γ = 0.99 with a decaying step size breaks learning (33 lines for Q-learning instead of 195 in the 500-piece games).

## Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Method](#2-method)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experiments and comparisons](#5-experiments-and-comparisons)
6. [Results](#6-results)
7. [Videos](#7-videos)
8. [How to run](#8-how-to-run)
9. [Discussion and failure cases](#9-discussion-and-failure-cases)
10. [Team contributions and AI use](#10-team-contributions-and-ai-use)
11. [References](#11-references)

## 1. Environment and problem

We use [Tetris-Gymnasium](https://github.com/Max-We/Tetris-Gymnasium) (`tetris_gymnasium/Tetris`): a 10 × 20 board
and the seven standard tetrominoes. The goal is to clear as many lines as possible before the stack reaches the top.

The raw environment acts one key press at a time (left, right, rotate, drop). We use the library's
`GroupedActionsObservations` wrapper, so **one action places one piece**: the agent picks a column and a rotation
and the piece is hard-dropped there. This lets the agent see the result of every placement before it chooses.

**MDP formulation.**

|                 |                                                                                                                                                                                                                                                                                                                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| State $s_t$   | the board (10 × 20 cells, filled or empty) and the current piece                                                                                                                                                                                                                                                 |
| Actions $a_t$ | 40 placements: 10 columns × 4 rotations. Placements outside the walls are masked out, so the agent only chooses among legal ones                                                                                                                                                                                 |
| Transition      | the chosen placement is deterministic: the piece drops, full rows are cleared. Then the environment draws the next piece from a shuffled bag of the 7 pieces (each piece comes once per bag of 7, the library's default `BagRandomizer`), so $s_{t+1}$ is random but depends on the earlier pieces of the bag |
| Reward $r_t$  | our own reward, see [section 3](#3-reward-and-penalty-design). The environment's built-in reward is not used                                                                                                                                                                                                       |
| Discount        | $\gamma = 0.9$ (we also test 0.99)                                                                                                                                                                                                                                                                              |
| Termination     | game over: the chosen placement does not fit under the top of the board, or the next piece has no space to spawn. Training and test games are also cut after 500 pieces; the long test cuts them after 5000                                                                                                       |

**What the agent observes.** For every legal placement $a$, the wrapper gives the features of the board *after*
that placement and after clearing full rows, called the afterstate $s'_a$. We use four numbers per afterstate:

$$
\phi(s') = \left[\frac{H(s')}{200},\ \frac{O(s')}{200},\ \frac{B(s')}{100},\ 1\right]
$$

- $H$: aggregate height, the sum of the 10 column heights.
- $O$: holes, empty cells with a filled cell somewhere above them in the same column.
- $B$: bumpiness, the sum of $|h_i - h_{i+1}|$ over neighbouring columns.
- The last 1 is a bias term.

The divisions put every feature roughly between 0 and 1, so one step size works for all weights. The number of
lines a placement clears is not a feature: we compute it from the change in filled cells (a piece adds 4 cells and
a cleared line removes 10), and it goes into the reward.

## 2. Method

**Value function.** Both agents learn a linear value of the afterstate:

$$
V_w(s') = w^\top \phi(s'), \qquad w \in \mathbb{R}^4
$$

and score each placement with a one-step lookahead:

$$
Q_w(s, a) = r(s, a) + \gamma\, V_w(s'_a)
$$

where $r(s,a)$ is the reward of that placement and $V_w(s'_a) = 0$ if the placement ends the game. The greedy
action is $\arg\max_a Q_w(s,a)$ over the legal placements. Learning the value of afterstates instead of
state-action pairs works well for Tetris: the placement itself is known and deterministic, and only the next piece
is random, so the learner does not have to learn what each of the 40 actions does.

**Update.** After the agent places piece $t$ it is in afterstate $s'_t$. When the next piece arrives, the agent
scores the new placements and uses one of them as the TD target for $V_w(s'_t)$:

$$
w \leftarrow w + \alpha \left( y_t - w^\top \phi(s'_t) \right) \phi(s'_t)
$$

This is the semi-gradient TD(0) update with linear function approximation. The two methods differ only in the
target $y_t$:

| Method                  | Target $y_t$                                                                   |
| ----------------------- | -------------------------------------------------------------------------------- |
| Q-learning (off-policy) | $\max_{a} Q_w(s_{t+1}, a)$, the best next placement                            |
| SARSA (on-policy)       | $Q_w(s_{t+1}, a_{t+1})$, the next placement the ε-greedy agent actually takes |

If the next piece cannot spawn, $s'_t$ was a losing board and the target is the game-over reward:
$y_t = -20$. In code the difference between the two methods is one `if` in `play()` in [`train.py`](train.py).

**Why these two methods.** Both are model-free TD methods from the course (week 9 and week 10). A table is not
possible here: there are about $2^{200}$ boards. The four features turn the board into a small vector, so a linear
value function with four weights is enough, it trains in minutes on a CPU, and the learned weights can be read and
explained. Q-learning and SARSA use the same everything except the target, so the comparison isolates the
difference between off-policy and on-policy learning.

**Step size.** In most runs $\alpha$ is constant. In the best runs it decays linearly over the training games:

$$
\alpha_k = \alpha_0 + \frac{k-1}{K-1}\,(\alpha_{\text{end}} - \alpha_0), \qquad \alpha_0 = 0.01,\ \alpha_{\text{end}} = 0.001,\ K = 300
$$

**Baselines.**

- *Random:* a uniformly random legal placement.
- *Hand-tuned heuristic:* the same greedy rule with fixed weights $w = [-1, -4, -0.5, 0]$ on (height, holes,
  bumpiness, bias), chosen by hand. It does not learn.

## 3. Reward and penalty design

For one placement that clears $L$ lines:

$$
r = \begin{cases} 1 + 10\,L^2 & \text{if the game goes on} \\ -20 & \text{if the game is over} \end{cases}
$$

- **+1 per placed piece** rewards staying alive. Without it, every move that clears nothing is worth the same.
- **$10\,L^2$ for cleared lines** is the main goal. The square makes clearing 4 lines at once (160) worth more than
  4 single lines (40), as in real Tetris scoring.
- **−20 for game over** makes losing clearly worse than any normal move. Losing also costs the future rewards. With
  $\gamma = 0.9$ an agent that clears nothing expects at most $1/(1-\gamma) = 10$ from the +1 rewards, so early in
  training the −20 is the larger part of the cost. An agent that survives clears about 0.4 lines per piece (4 cells
  in, 10 out per line), earns about 5 per piece and expects about 50, so for a good agent the penalty matters less.
  [Section 5](#5-experiments-and-comparisons) shows the effect of removing it.

The library's own reward is not used, because we wanted a reward we could explain and change in one line
(`LINE_REWARD` and `GAME_OVER` at the top of `train.py`).

## 4. Exploration

Both agents use ε-greedy exploration over the legal placements: with probability ε a random legal placement,
otherwise the greedy one. ε decays linearly with the training game number $k$:

$$
\varepsilon_k = \max\!\left(0.05,\ 1 - 0.95 \cdot \frac{k-1}{150}\right)
$$

So the first games are almost fully random, ε reaches 0.05 after 150 of the 300 training games and stays there. Test
games use ε = 0 (always greedy), so the test numbers show what the agent learned, not its random moves.

Exploration matters differently for the two methods. SARSA learns the value of the ε-greedy policy, so it expects
some random moves. Q-learning learns the value of the greedy policy while it acts ε-greedily. In Tetris one random
move near the top of the board can end the game, so during high-ε training SARSA's values are more careful.

## 5. Experiments and comparisons

**Setup.** Every configuration is trained with 5 seeds (0 to 4), 300 training games per seed, weights starting at
zero. Every 25 training games the agent plays 5 test games without exploration. The test games use fixed seeds, so
every agent sees the same piece sequences. The metric is **lines cleared per test game**. The curves show the mean
over the 5 seeds and a ±1 standard deviation band.

Test games stop after 500 pieces. 500 pieces are 2000 cells, so the most an agent can clear is 200 lines. Good
agents reach about 195, so to separate them we also run a **long test**: the final weights of each seed play 10
games of up to 5000 pieces (at most 2000 lines), with no more training.

We change one factor at a time from the base setting (α = 0.01, γ = 0.9, game-over reward −20), and also test
γ = 0.99 together with the decaying α.

### Main comparison: Q-learning vs SARSA

![Q-learning vs SARSA with decaying step size](figures/main.png)

After 300 games both methods survive (almost) all 500 pieces in the test games. SARSA learns faster: it is above the heuristic after
75 games, while Q-learning is unstable for the first 200 games and has a wide band (some seeds clear 0 lines at
game 150). Both dip around game 150 to 200, where ε reaches its final value.

### Step size α

![Effect of the step size](figures/alpha.png)

- α = 0.001 learns, but does not stay good. Every seed reaches 193 to 197 lines in some test, but the mean over seeds
  goes up and down: SARSA is at 192.4 lines after 100 games, 40.1 after 200 and 68.2 at the end; Q-learning is at
  121.2 after 175 games and 49.6 at the end. So the problem is not only speed but a collapse after learning. A
  possible explanation is that ε reaches its final value at game 150 and the boards the agent sees change, and a
  small constant α is too slow to follow that change and too large to stop drifting; our data does not show which.
- α = 0.05 learns fast but does not settle: the mean stays between about 135 and 180 lines from game 25 to the end.
- α = 0.01 is a good start, but its result depends on where training stops.
- Decaying α from 0.01 to 0.001 makes the updates smaller at the end of training. The curves still dip in the middle,
  but the final agents are the most stable: 195.3 ± 1.3 (Q-learning) and 194.2 ± 2.6 (SARSA) lines at the 500-piece
  limit.

### Discount factor γ

![Effect of the discount factor](figures/gamma.png)

With γ = 0.99 the agent looks about 100 pieces ahead instead of 10, so the targets can be about ten times larger
($V \approx r/(1-\gamma)$). With constant α both methods learn, fall back between game 100 and 175 (SARSA from 192 to
44 lines, Q-learning from 181 to 29) and recover by the end (SARSA 190.7 ± 12.9, Q-learning 178.6 ± 15.9). With
decaying α both also fall back but do not recover (Q-learning 33.4, SARSA 70.3). A possible explanation is that α is
already too small to get out of the bad phase.

### Game-over penalty

![Effect of the game-over penalty](figures/reward.png)

Without the penalty both methods learn much later: the mean stays at about 0 lines for the first 125 training games
(SARSA until about game 150), while with the penalty both are above 170 lines after 50 games. This fits the reward
design: an agent that does not clear lines yet loses very little by dying. At the end the agents without the penalty
are still worse on average at the 500-piece limit (Q-learning 146.7 instead of 184.2, SARSA 156.7 instead of 176.2).
In the long test Q-learning drops from 926 to 273; for SARSA (687 to 563) the spread over seeds is too large to say.

## 6. Results

**Test games of up to 500 pieces** (at most 200 lines), final evaluation after 300 training games, mean ± std
over 5 seeds:

| Agent                | α                      | γ            | Game over      | Lines per game                  |
| -------------------- | ----------------------- | ------------- | -------------- | ------------------------------- |
| Random               |                         |               |                | 0.0 ± 0.0 (18 pieces per game) |
| Hand-tuned heuristic |                         | 0.9           | −20           | 182.9 ± 14.6                   |
| Q-learning           | 0.01                    | 0.9           | −20           | 184.2 ± 12.7                   |
| SARSA                | 0.01                    | 0.9           | −20           | 176.2 ± 19.4                   |
| Q-learning           | 0.001                   | 0.9           | −20           | 49.6 ± 39.7                    |
| SARSA                | 0.001                   | 0.9           | −20           | 68.2 ± 65.7                    |
| Q-learning           | 0.05                    | 0.9           | −20           | 165.2 ± 32.6                   |
| SARSA                | 0.05                    | 0.9           | −20           | 160.2 ± 32.9                   |
| Q-learning           | 0.01                    | 0.99          | −20           | 178.6 ± 15.9                   |
| SARSA                | 0.01                    | 0.99          | −20           | 190.7 ± 12.9                   |
| Q-learning           | 0.01                    | 0.9           | 0              | 146.7 ± 25.7                   |
| SARSA                | 0.01                    | 0.9           | 0              | 156.7 ± 27.0                   |
| **Q-learning** | **0.01 to 0.001** | **0.9** | **−20** | **195.3 ± 1.3**          |
| **SARSA**      | **0.01 to 0.001** | **0.9** | **−20** | **194.2 ± 2.6**          |
| Q-learning           | 0.01 to 0.001           | 0.99          | −20           | 33.4 ± 15.3                    |
| SARSA                | 0.01 to 0.001           | 0.99          | −20           | 70.3 ± 37.5                    |

**Long test, games of up to 5000 pieces** (at most 2000 lines), final weights, 10 games per seed:

![Long test](figures/long.png)

The figure shows a selection of the settings; the table has all of them.

| Agent                | α                      | γ            | Game over      | Lines per game        |
| -------------------- | ----------------------- | ------------- | -------------- | --------------------- |
| Random               |                         |               |                | 0                     |
| Hand-tuned heuristic |                         | 0.9           | −20           | 1432 ± 156           |
| Q-learning           | 0.01                    | 0.9           | −20           | 926 ± 525            |
| SARSA                | 0.01                    | 0.9           | −20           | 687 ± 408            |
| Q-learning           | 0.001                   | 0.9           | −20           | 61 ± 63              |
| SARSA                | 0.001                   | 0.9           | −20           | 333 ± 603            |
| Q-learning           | 0.05                    | 0.9           | −20           | 752 ± 597            |
| SARSA                | 0.05                    | 0.9           | −20           | 469 ± 467            |
| Q-learning           | 0.01                    | 0.99          | −20           | 784 ± 585            |
| SARSA                | 0.01                    | 0.99          | −20           | 1442 ± 308           |
| Q-learning           | 0.01                    | 0.9           | 0              | 273 ± 117            |
| SARSA                | 0.01                    | 0.9           | 0              | 563 ± 625            |
| **Q-learning** | **0.01 to 0.001** | **0.9** | **−20** | **1664 ± 167** |
| **SARSA**      | **0.01 to 0.001** | **0.9** | **−20** | **1528 ± 293** |
| Q-learning           | 0.01 to 0.001           | 0.99          | −20           | 33 ± 14              |
| SARSA                | 0.01 to 0.001           | 0.99          | −20           | 82 ± 54              |

Where the std is larger than the mean, one seed pulls the average up: with α = 0.001 one SARSA seed clears 1540
lines per game and the other four at most 47.

The long test separates agents that look the same at the 500-piece limit. With constant α the final weights are a
snapshot of a moving target, and the spread over seeds is large (Q-learning seeds range from 302 to 1564 lines).
With decaying α both learned agents are better than the hand-tuned heuristic on average, but not in every seed:
each beats the heuristic in 3 of the 5 seeds (same test games per seed). A paired t-test over the 5 seeds is not
significant (Q-learning t ≈ 1.48, SARSA t ≈ 0.49; the 5% threshold for 4 degrees of freedom is 2.78), so we can
only say that they are about as good as the heuristic or somewhat better.

**Compute.** One placement takes about 5 ms on a laptop CPU. A full run (5 seeds × 300 games) took 17 to 82 minutes
depending on how long the agent survives; we ran several runs in parallel. No GPU is used.

## 7. Videos

Each clip is one test game of training seed 1 on the same piece sequence. The agent chooses a placement at once;
the slide and fall of the piece are drawn only to make the video look like normal Tetris. The long games show
their first 150 pieces.

**Early training: Q-learning after 25 games.** It dies after 13 pieces without clearing a line.

https://github.com/user-attachments/assets/8d01eb28-9400-4a66-8d5b-8ea135ac1468

**Middle: Q-learning after 50 games.** It clears lines steadily but dies after 3615 pieces (1433 lines).

https://github.com/user-attachments/assets/6e147020-7bd5-47d8-b2b4-c186b427567f

**Final: Q-learning after 300 games (α 0.01 to 0.001).** It plays all 5000 pieces (1997 lines).

https://github.com/user-attachments/assets/5575be82-4ba7-4e00-9a23-b33a8ef8de71

**Baselines.** The random agent dies after 16 pieces. The hand-tuned heuristic also plays all 5000 pieces.

https://github.com/user-attachments/assets/044652a0-e150-425e-8464-77435a518e01

https://github.com/user-attachments/assets/ce5bbb25-b798-42c3-9efb-d02d44140fcf

**Failure case: γ = 0.99 with decaying α.** The agent stacks pieces and dies after 97 pieces (24 lines).

https://github.com/user-attachments/assets/83ed893d-d3c9-4f00-9c99-eec30c5b3f3f

The full games, one frame per piece, are in [`gifs/`](gifs/) as GIFs.

## 8. How to run

Needs Python 3.10 or newer and about 1 GB of disk space. No GPU.

**Install (once)**, in a terminal in this folder:

Windows:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**Train and evaluate.** Open [`train.py`](train.py) and set the settings block at the top (`METHOD`, `ALPHA`,
`ALPHA_END`, `GAMMA`, `GAME_OVER`, ...). Then run it with the venv's Python:

```
python train.py
```

(or double-click `start.bat` on Windows, `start.command` on macOS). It prints `PROGRESS i/n` while it trains and
the final result at the end. Every run writes a `.json` file with the settings and the learning curve of every
seed to `results/`, and one line to `results/log.tsv`. In the result files of this repository the `reward` of the
test games was computed before a small fix and misses the −20 when a game ends because the next piece cannot spawn;
the lines and pieces, which are the numbers in this report, are not affected.

**Reproduce the tables.** Each row of the results table is one run of `train.py` with the settings in that row and
everything else at its default (`SEEDS = [0, 1, 2, 3, 4]`, `EPISODES = 300`, `EPS_DECAY = 150`, `LINE_REWARD = 10`).
For the decaying step size set `ALPHA = 0.01` and `ALPHA_END = 0.001`. For the baselines set
`METHOD = "random"` or `"heuristic"`. The results of all our runs are in [`results/`](results/).

**Long test** of a finished run (games of up to 5000 pieces, no training):

```
python test_long.py results/<run>.json
```

**Figures and videos:**

```
python report_figures.py    # figures/*.png from results/
python make_gifs.py         # gifs/*.gif and gifs/*.mp4
python plot.py              # all learning curves in one plot: results/curves.png
```

**Files**

- `train.py`: the agents (Q-learning, SARSA, random, heuristic) and the training loop.
- `test_long.py`: long test of the final weights.
- `report_figures.py`, `plot.py`: plots from `results/`.
- `make_gifs.py`: the videos and GIFs.
- `results/`: the runs in this report (`log.tsv` lists them); `results/long/`: long-test results.

## 9. Discussion and failure cases

**Which method is better?** At the 500-piece limit the two are tied (195.3 vs 194.2). In the long test Q-learning
with decaying α is better on average (1664 vs 1528) and has a smaller spread, but the difference is smaller than
one standard deviation, so with 5 seeds we cannot call it significant. The clearer differences are in *how* they
learn:

- **SARSA learns faster early on.** After 25 games with α = 0.01, SARSA clears 147 lines and Q-learning 37, and SARSA
  is also ahead with every other α. A likely explanation: when ε is high, a random move can kill the agent. SARSA's
  target includes those random moves, so it learns early that high boards with holes are dangerous, while
  Q-learning's max target assumes perfect play afterwards. This is similar to the cliff-walking example in
  Sutton and Barto [1, Example 6.6].
- **Q-learning catches up once exploration is low.** At the end there is no clear winner in any setting.

The two final agents are also closer than the averages suggest. For seeds 0 and 4 Q-learning and SARSA play **exactly
the same** 10 long-test games, although their weights are different (see below why). So the long-test comparison
rests on the other three seeds: Q-learning is better in two of them and SARSA in one.

**Learned weights.** Final weights of the best runs (α 0.01 to 0.001, γ = 0.9) on the features
$[H/200,\ O/200,\ B/100,\ 1]$, next to the hand-picked heuristic weights. The last column is explained below.

| Agent      | Seed | Height | Holes  | Bumpiness | Bias  | Hole cost $\rho$ |
| ---------- | ---- | ------ | ------ | --------- | ----- | ------------------ |
| Q-learning | 0    | 2.49   | −2.83 | −0.02    | 47.02 | 7.1                |
| Q-learning | 1    | 2.29   | −3.18 | −0.07    | 48.37 | 6.2                |
| Q-learning | 2    | 2.26   | −3.22 | −0.11    | 46.47 | 4.5                |
| Q-learning | 3    | 1.06   | −3.25 | −0.27    | 46.39 | 4.1                |
| Q-learning | 4    | 2.23   | −3.02 | −0.07    | 47.74 | 5.6                |
| SARSA      | 0    | 1.55   | −3.84 | −0.16    | 47.64 | 7.0                |
| SARSA      | 1    | 1.77   | −3.61 | −0.19    | 47.69 | 4.9                |
| SARSA      | 2    | 2.51   | −3.86 | −0.03    | 51.17 | 22.8               |
| SARSA      | 3    | 1.60   | −3.96 | −0.17    | 48.31 | 6.8                |
| SARSA      | 4    | 1.54   | −3.66 | −0.18    | 49.09 | 6.0                |
| Heuristic  |      | −1    | −4    | −0.5     | 0     | 5.0                |

Holes and bumpiness get negative weights, as expected. The height weight is **positive in all 10 runs**, while the
heuristic uses −1. This looks wrong, but it hardly changes how the agent plays:

- All placements of one piece start from the same board. The height is the number of filled cells plus the holes, a
  piece adds 4 cells and a cleared line removes 10, so among the candidates $H = C + O - 10L$ with the same constant
  $C$ (the wrapper leaves out the top row, so this is off by a few cells when a piece touches it). The height weight
  therefore only adds to the hole weight and changes the value of a cleared line by about 0.1, while the reward for
  a line is at least 11.
- What is left is a simple rule: clear as many lines as possible, otherwise choose the board with the smallest
  $\rho\, O + B$, where $\rho = (w_H + w_O) / (2 w_B)$ says how many steps of bumpiness one hole is worth.

So the four weights come down to one number for the choice of a move. This explains two results. Agents with a similar
$\rho$ can play the same games (seeds 0 and 4), and most agents end near the $\rho = 5$ of our heuristic, so it is not
surprising that they are only slightly better than it. The one agent far away from it (SARSA seed 2, $\rho = 22.8$)
is also the weakest of the ten in the long test (1019 lines).

The sign of the height weight depends on the step size: with constant α = 0.01 it is negative at the end in all 10
runs (−2.5 to −10.3). With decaying α it is negative early in training and becomes positive around game 125 to 175. We did
not test why.

**The step size matters more than the method.** With constant α the weights never settle: the learning curves dip
and recover, and the final agent depends on where training stopped. At γ = 0.9 decaying α was the largest single
improvement for both methods (long test: Q-learning goes from 926 to 1664, SARSA from 687 to 1528).

**Where the agents fail.**

- *Early training* (video): with near-random weights the agent piles pieces up and dies after 13 pieces, like
  the random agent.
- *γ = 0.99 with decaying α* (video): performance falls in the middle of training and does not come back, and the
  final agent builds a tall stack.
- *Even the best agents eventually lose.* 19 of the 50 long-test games of the best Q-learning agent end before
  5000 pieces (the shortest after 223 lines). The four features do not see
  wells, row transitions or the next piece, so the agent cannot plan for awkward sequences such as several
  S and Z pieces in a row.

**Limitations.** Four hand-picked features and a linear model limit how good the agent can get; better Tetris agents
use more features (wells, row and column transitions) or neural networks. We used 5 seeds, so small differences are
not reliable. All hyperparameters except α, γ and the game-over penalty were fixed by hand, not tuned. The pieces
come from a 7-piece bag, so the next piece depends on which pieces of the current bag were already played; our state
(board and current piece) does not include this, so it is not fully Markov. The pieces left in the bag could be added
to the state.

## 10. Team contributions and AI use

**Team contributions.**

- Ege Gürtunca: Directed the implementation and the experiments, kept notes of the results and compared them with the log files, and prepared the videos and the repository.
- Efe Erel: Worked on the problem definition and the method, reviewed the reward design and the exploration, and checked the equations against the code.
- Ege Arda Tekin: Worked on the experiments, reviewed the results and the failure analysis, and checked the result tables against the log files.

**AI use declaration.**

|                                     |                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **AI tool(s) used**           | Claude Code (Anthropic) [7]                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **Purpose of use**            | We discussed and decided on the environment, the methods and the experiments as a group, directed the implementation, kept our own notes of the results and compared them with the log files, and checked the equations and the result tables (see the team contributions above). Under our direction, Claude Code was used to confirm our plan, write the training, plotting and video scripts, run and log the experiments, and draft this README, which we then reviewed. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work.                                                                                                                                                                                                                                                                          |
| **Students' full names**      | Ege Gürtunca, Efe Erel, Ege Arda Tekin                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| **Date**                      | 25 December 2026                                                                                                                                                                                                                                                                                                                                                                                                                                                             |

## 11. References

1. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition. MIT Press, 2018.
   Chapter 6 (Q-learning and SARSA, afterstates) and Chapter 9 (linear function approximation, semi-gradient TD).
2. C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8(3-4):279-292, 1992.
3. G. A. Rummery and M. Niranjan. *On-line Q-learning using connectionist systems*. Technical report
   CUED/F-INFENG/TR 166, Cambridge University Engineering Department, 1994. (The origin of SARSA.)
4. D. P. Bertsekas and J. N. Tsitsiklis. *Neuro-Dynamic Programming*. Athena Scientific, 1996.
   (Value functions that are linear in hand-picked features.)
5. M. Weichart and P. Hartl. Piece by Piece: Assembling a Modular Reinforcement Learning Environment for Tetris.
   EasyChair Preprint 13437, 2024. Code: https://github.com/Max-We/Tetris-Gymnasium (we use version 0.3.1).
6. CMP4501 Introduction to AI and Expert Systems, lecture slides, Bahçeşehir University, Fall 2026.
7. Anthropic. (2026). *Claude Code* [Large language model tool]. https://claude.com/claude-code
