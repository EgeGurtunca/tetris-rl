# Tetris with linear Q-learning and SARSA

CMP4501 Introduction to AI and Expert Systems, Fall 2026, course project, Group 15:
Ege Gürtunca, Efe Erel, Ege Arda Tekin.

## Abstract

We train two agents from the course, Q-learning and SARSA, to play Tetris. Both use the same linear value function
on four board features and the same reward. We compare them with a random agent and a hand-tuned heuristic, and run
experiments on the step size, the discount factor and the game-over penalty. Everything runs on a laptop CPU.

Both methods learn to clear lines for thousands of pieces. With a step size that decays from 0.01
to 0.001, Q-learning clears **1664 ± 167** lines per game and SARSA **1528 ± 293** in games of up to 5000 pieces
(5 seeds). The hand-tuned heuristic clears 1432 ± 157. The random agent clears 0. The difference between Q-learning
and SARSA is smaller than one standard deviation, so with 5 seeds we cannot call either method better. The step size
and the discount factor matter most: a fixed α of 0.001 learns too slowly, a fixed α of 0.05 is unstable, and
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

| | |
|---|---|
| State $s_t$ | the board (10 × 20 cells, filled or empty) and the current piece |
| Actions $a_t$ | 40 placements: 10 columns × 4 rotations. Placements that do not fit the board are masked out, so the agent only chooses among legal ones |
| Transition | the chosen placement is deterministic: the piece drops, full rows are cleared. Then the environment draws the next piece at random, so $s_{t+1}$ is random |
| Reward $r_t$ | our own reward, see [section 3](#3-reward-and-penalty-design). The environment's built-in reward is not used |
| Discount | $\gamma = 0.9$ (we also test 0.99) |
| Termination | the next piece has no space to spawn (game over). Training and test games are also cut after 500 pieces; the long test cuts them after 5000 |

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

| Method | Target $y_t$ |
|---|---|
| Q-learning (off-policy) | $\max_{a} Q_w(s_{t+1}, a)$, the best next placement |
| SARSA (on-policy) | $Q_w(s_{t+1}, a_{t+1})$, the next placement the ε-greedy agent actually takes |

If the next piece cannot spawn, $s'_t$ was a losing board and the target is the game-over reward:
$y_t = -20$. In code this is one `if` in `play()` in [`train.py`](train.py).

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
- **−20 for game over** makes losing clearly worse than any normal move. With $\gamma = 0.9$, the +1 survival
  rewards are worth at most $1/(1-\gamma) = 10$ in the future, so without the penalty, dying costs the agent at most
  about 10. The penalty doubles that. [Section 5](#5-experiments-and-comparisons) shows the effect of removing it.

The library's own reward is not used, because we wanted a reward we could explain and change in one line
(`LINE_REWARD` and `GAME_OVER` at the top of `train.py`).

## 4. Exploration

Both agents use ε-greedy exploration over the legal placements: with probability ε a random legal placement,
otherwise the greedy one. ε decays linearly with the training game number $k$:

$$
\varepsilon_k = \max\!\left(0.05,\ 1 - 0.95 \cdot \frac{k-1}{150}\right)
$$

So the first games are fully random, ε reaches 0.05 after 150 of the 300 training games and stays there. Test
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

We change one factor at a time from the base setting (α = 0.01, γ = 0.9, game-over reward −20).

### Main comparison: Q-learning vs SARSA

![Q-learning vs SARSA with decaying step size](figures/main.png)

Both methods end at the 500-piece limit after 300 games. SARSA learns faster: it is above the heuristic after
75 games, while Q-learning is unstable for the first 200 games and has a wide band (some seeds clear 0 lines at
game 150). Both dip around game 150 to 200, where ε reaches its final value.

### Step size α

![Effect of the step size](figures/alpha.png)

- α = 0.001 is too slow: after 300 games most seeds are still far below 200 lines.
- α = 0.05 learns fast but keeps jumping: the weights move too much after every bad game.
- α = 0.01 is a good start, but its result depends on where training stops.
- Decaying α from 0.01 to 0.001 keeps the fast start and then freezes the weights. It gives the most stable final
  agents: 195.3 ± 1.3 (Q-learning) and 194.2 ± 2.6 (SARSA) lines at the 500-piece limit.

### Discount factor γ

![Effect of the discount factor](figures/gamma.png)

With γ = 0.99 the targets are about ten times larger ($V \approx r/(1-\gamma)$) and the updates are noisier. With
constant α, SARSA still learns (190.7 ± 12.9) and Q-learning recovers late. With decaying α both collapse: the
weights are frozen during a bad phase after game 150 and α is too small to get out of it (Q-learning 33.4, SARSA
70.3).

### Game-over penalty

![Effect of the game-over penalty](figures/reward.png)

Setting the game-over reward to 0 makes both methods worse at the 500-piece limit (Q-learning drops from 184.2 to 146.7, SARSA
from 176.2 to 156.7) and much worse in the long test (Q-learning drops from 926 to 273). Without the penalty, losing costs the agent
only the survival rewards it will not get, which are small with γ = 0.9.

## 6. Results

**Test games of up to 500 pieces** (at most 200 lines), final evaluation after 300 training games, mean ± std
over 5 seeds:

| Agent | α | γ | Game over | Lines per game |
|---|---|---|---|---|
| Random | | | | 0.0 ± 0.0 (18 pieces per game) |
| Hand-tuned heuristic | | 0.9 | −20 | 182.9 ± 14.6 |
| Q-learning | 0.01 | 0.9 | −20 | 184.2 ± 12.7 |
| SARSA | 0.01 | 0.9 | −20 | 176.2 ± 19.4 |
| Q-learning | 0.001 | 0.9 | −20 | 49.6 ± 39.7 |
| SARSA | 0.001 | 0.9 | −20 | 68.2 ± 65.7 |
| Q-learning | 0.05 | 0.9 | −20 | 165.2 ± 32.6 |
| SARSA | 0.05 | 0.9 | −20 | 160.2 ± 32.9 |
| Q-learning | 0.01 | 0.99 | −20 | 178.6 ± 15.9 |
| SARSA | 0.01 | 0.99 | −20 | 190.7 ± 12.9 |
| Q-learning | 0.01 | 0.9 | 0 | 146.7 ± 25.7 |
| SARSA | 0.01 | 0.9 | 0 | 156.7 ± 27.0 |
| **Q-learning** | **0.01 to 0.001** | **0.9** | **−20** | **195.3 ± 1.3** |
| **SARSA** | **0.01 to 0.001** | **0.9** | **−20** | **194.2 ± 2.6** |
| Q-learning | 0.01 to 0.001 | 0.99 | −20 | 33.4 ± 15.3 |
| SARSA | 0.01 to 0.001 | 0.99 | −20 | 70.3 ± 37.5 |

**Long test, games of up to 5000 pieces** (at most 2000 lines), final weights, 10 games per seed:

![Long test](figures/long.png)

| Agent | Lines per game |
|---|---|
| Random | 0 |
| Hand-tuned heuristic | 1432 ± 157 |
| Q-learning, α 0.01 | 926 ± 526 |
| SARSA, α 0.01 | 687 ± 408 |
| SARSA, α 0.01, γ 0.99 | 1442 ± 309 |
| SARSA, α 0.01 to 0.001 | 1528 ± 293 |
| **Q-learning, α 0.01 to 0.001** | **1664 ± 167** |

The long test separates agents that look the same at the 500-piece limit. With constant α the final weights are a
snapshot of a moving target, and the spread over seeds is large (Q-learning seeds range from 302 to 1564 lines).
With decaying α both learned agents beat the hand-tuned heuristic on average.

**Compute.** One placement takes about 5 ms on a laptop CPU. A full run (5 seeds × 300 games) took 17 to 82 minutes
depending on how long the agent survives; we ran several runs in parallel. No GPU is used.

## 7. Videos

Each clip is one test game of training seed 1 on the same piece sequence. The agent chooses a placement at once;
the slide and fall of the piece are drawn only to make the video look like normal Tetris. The long games show
their first 150 pieces.

**Early training: Q-learning after 25 games.** It dies after 13 pieces without clearing a line.

https://github.com/user-attachments/assets/53013cab-e510-4a46-bc29-359e9bbe01b9

**Middle: Q-learning after 50 games.** It clears lines steadily but dies after 3615 pieces (1433 lines).

https://github.com/user-attachments/assets/36304bef-2dfe-4eda-a3fd-ef47748f9dcf

**Final: Q-learning after 300 games (α 0.01 to 0.001).** It plays all 5000 pieces (1997 lines).

https://github.com/user-attachments/assets/c5c5e5a8-5c06-49c1-ab8a-d2e46cd55e7b

**Baselines.** The random agent dies after 16 pieces. The hand-tuned heuristic also plays all 5000 pieces.

https://github.com/user-attachments/assets/bf2e5be7-ea0e-42d4-ac3c-22d727db6367

https://github.com/user-attachments/assets/cbd6bc99-6a4a-4b44-9e87-e2eba12d9304

**Failure case: γ = 0.99 with decaying α.** The agent stacks pieces and dies after 97 pieces (24 lines).

https://github.com/user-attachments/assets/5845ef7a-53ea-4da3-8bc8-993d7cfa60a8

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
seed to `results/`, and one line to `results/log.tsv`.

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
- `results/`: every run we made (`log.tsv` lists them); `results/long/`: long-test results.

## 9. Discussion and failure cases

**Which method is better?** At the 500-piece limit the two are tied (195.3 vs 194.2). In the long test Q-learning
with decaying α is better on average (1664 vs 1528) and has a smaller spread, but the difference is smaller than
one standard deviation, so with 5 seeds we cannot call it significant. The clearer differences are in *how* they
learn:

- **SARSA learns faster and more safely early on.** When ε is high, a random move can kill the agent. SARSA's
  target includes those random moves, so it learns that high, holey boards are dangerous under the policy it is
  actually following. Q-learning's max target assumes perfect play afterwards and learns the risk later. This is
  the cliff-walking effect from the lectures.
- **Q-learning ends better once exploration is low.** After ε reaches 0.05 and α decays, the greedy policy is what
  is tested, and that is what Q-learning learns the value of.

**The step size matters more than the method.** With constant α the weights never settle: the learning curves dip
and recover, and the final agent depends on where training stopped. Decaying α was the largest single improvement
for both methods (long test: Q-learning goes from 926 to 1664, SARSA from 687 to 1528).

**Where the agents fail.**
- *Early training* (video): with near-random weights the agent piles pieces up and dies after 13 pieces, like
  the random agent.
- *γ = 0.99 with decaying α* (video): the weights freeze during a bad phase and the agent builds a tall stack.
  Larger γ makes the targets about 10 times larger and the linear model cannot fit them as well.
- *Even the best agents eventually lose.* 19 of the 50 long-test games of the best Q-learning agent end before
  5000 pieces (the shortest after 223 lines). The four features do not see
  wells, row transitions or the next piece, so the agent cannot plan for awkward sequences such as several
  S and Z pieces in a row.

**Limitations.** Four hand-picked features and a linear model limit how good the agent can get; better Tetris agents
use more features (wells, row and column transitions) or neural networks. We used 5 seeds, so small differences are
not reliable. All hyperparameters except α, γ and the game-over penalty were fixed by hand, not tuned.

## 10. Team contributions and AI use

**Team contributions.**

<!-- TODO (group): one line per member -->
- Ege Gürtunca:
- Efe Erel:
- Ege Arda Tekin:

**AI use declaration.**

<!-- TODO (group): add any other AI tool a member used -->
| | |
|---|---|
| **AI tool(s) used** | Claude Code (Anthropic) [7] |
| **Purpose of use** | Writing and simplifying the training, plotting and video scripts, running and logging the experiments, and drafting this README. We chose the methods, features, reward and experiments and checked the numbers against the result files. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Ege Gürtunca, Efe Erel, Ege Arda Tekin |
| **Date** | 25 December 2026 |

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
