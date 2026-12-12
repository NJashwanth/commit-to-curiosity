# Day 034: tiny-cfr

**Date:** 2026-12-12

## What it does

`tiny-cfr` solves small poker games with counterfactual regret minimization (CFR), the algorithm family behind Libratus and Pluribus. It flattens a game into NumPy arrays once, then runs CFR, CFR+, linear CFR and discounted CFR as a few vectorized passes per iteration, plus external and outcome sampling Monte Carlo CFR. It measures how far a strategy is from a Nash equilibrium with an exact best response, checks Kuhn poker against the known theory, scores strategies against simple bots, and lets you play hands against the solution.

```
$ tcfr solve leduc --algo dcfr --iters 10000 --every 2000
leduc: 9,457 nodes, 936 infosets; dcfr, 10,000 iterations
 iteration  exploitability   value p0        visits  seconds
     2,000       3.602e-05   -0.08561    37,828,000     1.70
     4,000       1.756e-05   -0.08561    75,656,000     3.33
     6,000       1.605e-05   -0.08561   113,484,000     5.00
     8,000       1.415e-05   -0.08561   151,312,000     6.63
    10,000       1.067e-05   -0.08561   189,140,000     8.25
```

![Leduc convergence](docs/convergence-leduc.png)

## Why I built it

Poker was the game AI couldn't crack long after chess and Go fell, because you can't see the other player's cards. The answer turned out not to be search or a neural network but a surprisingly simple loop: play against yourself, keep track of how much you regret not having taken each action, and play more of what you regret. I wanted to see that loop find a real equilibrium, see bluffing come out of arithmetic, and find out why the modern variants (CFR+, DCFR) converge so much faster than the original.

## Tech used

- Python and NumPy (no other dependency in the solver)
- matplotlib for the figures
- pytest and pytest-cov
- OpenSpiel only in the optional oracle script

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

tcfr games                                   # tree sizes
tcfr solve leduc --algo dcfr --iters 10000 --out leduc.json
tcfr solve leduc --algo es --iters 1000000   # external sampling MCCFR
tcfr explain kuhn                            # strategy vs Kuhn's equilibrium family
tcfr explain leduc --strategy leduc.json --plot round1.png
tcfr explain leduc --strategy leduc.json --filter "Ks:Kh:"
tcfr match leduc --strategy leduc.json       # exact results against four bots
tcfr bench leduc --iters 10000 --mc-iters 1000000 --plot out/conv.png
tcfr play leduc --strategy leduc.json --hands 10

pytest --cov=tcfr

# optional: check everything against OpenSpiel (about 50 s)
pip install open_spiel
python scripts/oracle.py
```

Games are `kuhn`, `leduc`, `leducN` (N ranks, 2 suits), `leducNxS`, `rps` and `rpsB` (rock wins pay B). `--algo` is one of `cfr`, `cfr+`, `lcfr`, `dcfr`, `es`, `os`.

As a library:

```python
from tcfr.games import make
from tcfr.tree import build_tree
from tcfr.cfr import CFRSolver
from tcfr.evaluate import exploitability

tree = build_tree(make("leduc"))
solver = CFRSolver(tree, "dcfr")
for _ in range(1000):
    solver.iterate()
avg = solver.average()                  # one probability per (infoset, action)
exploitability(tree, avg)               # chips per hand a best response wins
```

## Layout

```
tcfr/
  games/      kuhn.py, leduc.py (any deck), rps.py, base.py (the State interface)
  tree.py     breadth-first flattening into arrays
  evaluate.py reach, values, best response, exploitability, regret matching
  cfr.py      CFR, CFR+, LCFR, DCFR on the flat tree
  mccfr.py    external and outcome sampling
  reference.py  slow recursive versions, used as the test oracle
  kuhn.py     Kuhn's equilibrium family
  bots.py, play.py, strategy.py, plots.py, cli.py
scripts/oracle.py   lockstep comparison with OpenSpiel
docs/               figures and the oracle output
```

## How tiny-cfr works

### The games

**Kuhn poker** has three cards (J, Q, K), one card each, one bet of 1. **Leduc hold'em** has six cards (J, Q, K in two suits), one private card each, a betting round, a public card and a second betting round, with bets of 2 then 4 and at most two raises per round. A pair with the board wins, otherwise the higher card. Both use OpenSpiel's encoding (card numbers, action ids, who acts first, fold only when facing a bet), so the trees can be compared node for node. `LeducHoldem(ranks, suits)` builds bigger decks: `leduc13` has 26 cards and 1.18 million nodes.

A game only has to say whose turn it is, which actions are legal, what chance can do, the payoff, and an **information set key**: a string of what the player to act knows, like `Ks:Jh:rc/r` (I hold the king of spades, the board is the jack of hearts, round one went raise-call, and I face a raise in round two). Histories with the same key are indistinguishable to the player, so they must share one strategy.

### Flattening the tree

`build_tree` walks the game once, breadth first, and keeps arrays: kind, player, parent, first child, number of children, chance probability of the edge in, payoff at terminals and infoset id. Breadth-first numbering gives three useful properties: a parent always comes before its children, a node's children are contiguous and in action order, and every depth is one contiguous slice. Strategies, regrets and averages are one flat vector with an entry per (infoset, action) pair, and every edge out of a decision node knows its index into that vector.

### One CFR iteration in NumPy

With those arrays, an iteration needs no recursion:

1. **Forward pass.** Copy each depth's reach probabilities from the parents (`r[:, lo:hi] = r[:, parent[lo:hi]]`), then multiply the row of whoever chose the edge by the edge's probability. Three rows: player 0's own reach, player 1's, and chance's.
2. **Backward pass.** From the deepest level up, each nonterminal parent's value is `np.add.reduceat` over its contiguous children, weighted by the edge probabilities.
3. **Regrets.** For every edge chosen by player i, the counterfactual regret is the opponent-and-chance reach of the parent times the value difference between that child and the parent. One `np.bincount` over the edges' (infoset, action) indices sums them into the cumulative regrets, so all histories in an infoset add up without a Python loop.
4. **Average.** Own reach times the current strategy goes into the average the same way.
5. **Regret matching.** The next strategy plays each action in proportion to its positive cumulative regret (uniform when none is positive), with `np.add.reduceat` for the per-infoset sums.

Updates alternate: player 0 updates, its new strategy is used for player 1's update. The average strategy, not the current one, is what converges to an equilibrium.

### The variants

They only differ in how regrets and averages evolve after each iteration t:

| variant | cumulative regrets | weight of iteration t in the average |
|---|---|---|
| CFR | kept | 1 |
| CFR+ | negatives reset to 0 | t |
| linear CFR | scaled by t/(t+1) | t |
| DCFR (1.5, 0, 2) | positives x t^1.5/(t^1.5+1), negatives x 1/2 | t^2 |

Clipping or discounting negative regret means an action that was bad early but became good later can come back quickly instead of digging out of a deep hole, and weighting later iterations more forgets the poor early strategies.

### Best response and exploitability

Exploitability is how much a perfect opponent who knows your strategy wins per hand, averaged over seats. It is 0 exactly at a Nash equilibrium. The best response is computed on the same arrays: a forward pass for the opponent's and chance's reach, then a backward pass where at each of the responder's infosets, Q(I, a) is the reach-weighted sum of child values over every history in I, the responder takes the argmax, and all those histories get the chosen child's value. This needs every history of an infoset at the same depth, which `build_tree` checks.

### Monte Carlo CFR

Full-width CFR touches all 9,457 Leduc nodes twice per iteration. **External sampling** samples chance and the opponent's actions and only explores every action of the player being updated, about 45 nodes per iteration on Leduc. **Outcome sampling** samples a single path and divides by the probability of having sampled it, with 60% uniform exploration so every action keeps being tried. Both estimates are unbiased, and a test checks that averaged over many samples they equal full-width CFR's regrets. They walk the tree with plain Python lists, and every algorithm counts node visits so they can be compared fairly.

### Checking it

- `reference.py` is a recursive, dictionary-based CFR and best response written the obvious way. The vectorized solver matches it to 1e-12 for CFR and CFR+, alternating and simultaneous, on Kuhn, Leduc and rock-paper-scissors.
- `kuhn.py` encodes Kuhn's 1950 solution: player 0 bets a jack with some alpha in [0, 1/3], a king with 3 alpha, calls with a queen alpha + 1/3, and the game is worth -1/18. The solver must land on that family.
- `scripts/oracle.py` walks OpenSpiel's `kuhn_poker` and `leduc_poker` in lockstep with our tree (same node kinds, actions, chance probabilities, payoffs and the same infoset partition), runs OpenSpiel's four CFR solvers next to ours, and scores our strategy with OpenSpiel's exploitability code.

## Results

### Leduc hold'em, 9,457 nodes (`tcfr bench leduc --iters 10000 --mc-iters 1000000`)

| algorithm | iterations | exploitability | node visits | seconds |
|---|---:|---:|---:|---:|
| CFR | 10,000 | 1.94e-3 | 189M | 7.6 |
| CFR+ | 10,000 | 8.81e-6 | 189M | 7.5 |
| linear CFR | 10,000 | 1.14e-3 | 189M | 7.7 |
| DCFR | 10,000 | 1.07e-5 | 189M | 7.7 |
| external sampling | 1,000,000 | 2.36e-2 | 45M | 39.1 |
| outcome sampling | 1,000,000 | 2.01e-1 | 16M | 14.9 |

CFR+ and DCFR are about 200 times closer to equilibrium than plain CFR after the same 10,000 iterations. The game value comes out as -0.0856 chips per hand for the first player, the published value. On a tree this small, full-width CFR+ wins at equal node visits: sampling saves work per iteration but adds noise.

### A 26-card Leduc, 1,179,777 nodes (`tcfr bench leduc13 --iters 200 --mc-iters 2000000`)

![26-card Leduc convergence](docs/convergence-leduc13.png)

| algorithm | iterations | exploitability | node visits | seconds |
|---|---:|---:|---:|---:|
| CFR | 200 | 4.02e-2 | 472M | 35.0 |
| CFR+ | 200 | 5.49e-3 | 472M | 26.3 |
| linear CFR | 200 | 8.62e-3 | 472M | 30.6 |
| DCFR | 200 | 1.23e-3 | 472M | 33.9 |
| external sampling | 2,000,000 | 3.13e-2 | 71M | 110.5 |
| outcome sampling | 2,000,000 | 2.45e-1 | 30M | 45.8 |

Here sampling pays off. At the same 71M node visits (30 full-width iterations), external sampling is at 0.031 while DCFR is at 0.054 and CFR+ at 0.109. Its curve leaves the starting plateau around 100,000 visits, before full-width CFR has finished its first iteration. Given more work, DCFR still pulls ahead.

### Kuhn poker (`tcfr explain kuhn --iters 10000`)

CFR+ reaches exploitability 9.6e-6 in under a second, worth -0.05556 to player 0 (theory -1/18). It settles on alpha = 0.2226 and every infoset is within 1e-4 of Kuhn's equilibrium for that alpha: it bets a king 66.8% of the time (3 alpha), bluffs a jack 22.3%, and as player 1 bluffs a jack exactly a third of the time after a check.

![Kuhn strategy](docs/kuhn-strategy.png)

### What Leduc's equilibrium does (`tcfr explain leduc`)

![Leduc first decisions](docs/leduc-round1.png)

Player 0 opens with a raise 74% of the time with a queen and 75% with a king, but bluff-raises a jack only 7%. Facing a raise with a jack, player 1 folds 82%, calls 13%, and re-raises as a bluff 5.5%. With a king facing a check it always raises. None of this was written in; it all comes from regret.

### Against simple bots (`tcfr match leduc`, exact expected values over every deal)

| opponent | DCFR solution wins per hand | a best response to the bot wins |
|---|---:|---:|
| random | +0.713 | +2.374 |
| always call | +0.645 | +1.467 |
| always raise | +0.344 | +2.367 |
| "honest" (raise pairs and kings, fold weak jacks) | +0.130 | +1.050 |
| best response | -0.00001 | |

An equilibrium never loses on average, but it is not built to punish: a best response to each bot wins 2 to 8 times more. That gap is the price of being unexploitable.

### OpenSpiel cross-check (`docs/oracle.txt`)

- Both trees match OpenSpiel's node for node: 58 and 9,457 nodes, the same payoffs and chance probabilities, and a one-to-one map between OpenSpiel's 12 and 936 information states and ours.
- CFR and CFR+ match OpenSpiel's solvers to within 4e-10 in every average-strategy probability through 1,000 Kuhn and 100 Leduc iterations, with exploitabilities equal to within 4e-12. LCFR and DCFR match to 4e-10 through 1,000 Kuhn iterations and through iteration 50 on Leduc; by iteration 100 on Leduc they differ by up to 7e-6 in a probability and 2.4e-7 in exploitability. My best guess is floating-point rounding: regret matching jumps when a cumulative regret crosses zero, so a tiny difference in summation order can switch an action on or off, and DCFR's discounting keeps many regrets near zero.
- 100 Leduc iterations take 0.14 s here and 8 to 9 s in OpenSpiel's Python solvers, about 60 times faster.
- OpenSpiel's own exploitability code scores our 10,000-iteration DCFR strategy at 1.067403e-05, the same as ours to 3e-17.

### Tests

79 tests at 100% line coverage: game rules, tree invariants, the vectorized evaluator against the recursive one, CFR against the reference solver, convergence on Kuhn to theory, unbiased MCCFR regrets, bots, the play loop and the CLI.

## What I learned

- CFR is a local rule with a global result. Each infoset just does regret matching on its own counterfactual values, yet the average over iterations is a Nash equilibrium of the whole game. The "counterfactual" part (weight by the chance the opponent and the cards brought you here, not by your own choices) is what makes that work.
- Bluffing falls out. Nothing in the code knows what a bluff is, but Kuhn's jack bets 22% of the time and Leduc's jack re-raises 5.5% of the time, because a player who never bluffs can be read.
- The modern variants are tiny changes. CFR+ is one `np.maximum(r, 0)` and a weight of t, and it took Leduc from 2e-3 to 9e-6 at the same cost. Forgetting early mistakes matters more than anything else.
- Breadth-first numbering made vectorization almost free. Contiguous children turn every backward step into one `reduceat`, and `bincount` handles the many-histories-per-infoset sum that makes CFR awkward to vectorize.
- Matching another implementation exactly is the best test. The lockstep walk found no bugs this time, but it pinned down every convention (alternating order, linear weights, when to clip) that would otherwise have been a guess.
- Sampling is a trade, not a free win. It is worse on a 9,000-node tree and better on a million-node one.

## Ideas to extend

- Card abstraction (bucket hands by strength) and a real hold'em subgame with one betting round
- CFR with a best-responder (CFR-BR) and depth-limited solving, as in Libratus's endgame solver
- Deep CFR: replace the regret table with a small network trained on sampled regrets
- Predictive CFR+ and the newer PCFR+ / DCFR+ hybrids
- Suit isomorphism to merge the identical spades and hearts infosets and halve the tree
- A browser table to play the Leduc solution with its probabilities shown after each hand

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
