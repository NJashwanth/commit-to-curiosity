"""tcfr: solve, inspect and play small poker games with CFR."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import bots as B
from . import kuhn as K
from . import plots
from . import strategy as S
from .cfr import VARIANTS, CFRSolver, log_checkpoints
from .evaluate import Plan, exploitability
from .games import make
from .mccfr import MCCFR
from .play import play
from .tree import build_tree

ALGOS = VARIANTS + ("es", "os")


def _solver(tree, algo: str, seed: int, plan: Plan):
    if algo == "es":
        return MCCFR(tree, "external", seed=seed, plan=plan)
    if algo == "os":
        return MCCFR(tree, "outcome", seed=seed, plan=plan)
    return CFRSolver(tree, algo, plan=plan)


def _default_iters(tree, algo: str) -> int:
    if algo in ("es", "os"):
        return 100_000 if tree.n_nodes < 20_000 else 20_000
    return 1000 if tree.n_nodes < 100_000 else 200


def _strategy(args, tree, plan, out=print):
    """Load --strategy, or solve with CFR+ on the spot."""
    if getattr(args, "strategy", None):
        strat, meta = S.load(args.strategy, tree)
        out(f"loaded {args.strategy} ({meta.get('algo', '?')}, {meta.get('iterations', '?')} iterations)")
        return strat
    iters = args.iters or _default_iters(tree, "cfr+")
    t0 = time.perf_counter()
    solver = CFRSolver(tree, "cfr+", plan=plan)
    for _ in range(iters):
        solver.iterate()
    strat = solver.average()
    out(f"solved {tree.game.name} with cfr+ in {iters} iterations ({time.perf_counter() - t0:.2f}s), "
        f"exploitability {exploitability(tree, strat, plan):.2e}")
    return strat


def cmd_games(args) -> int:
    names = args.names or ["rps", "kuhn", "leduc", "leduc4", "leduc5"]
    print(f"{'game':<10}{'nodes':>10}{'terminals':>11}{'infosets':>10}{'sa pairs':>10}{'build':>9}")
    for n in names:
        t0 = time.perf_counter()
        t = build_tree(make(n))
        s = t.summary()
        print(f"{n:<10}{s['nodes']:>10,}{s['terminals']:>11,}{s['infosets']:>10,}{s['sa_pairs']:>10,}"
              f"{time.perf_counter() - t0:>8.2f}s")
    return 0


def cmd_solve(args) -> int:
    tree = build_tree(make(args.game))
    plan = Plan(tree)
    iters = args.iters or _default_iters(tree, args.algo)
    every = args.every or max(1, iters // 10)
    solver = _solver(tree, args.algo, args.seed, plan)
    print(f"{tree.game.name}: {tree.n_nodes:,} nodes, {tree.n_infosets:,} infosets; {solver.name}, {iters:,} iterations")
    print(f"{'iteration':>10}{'exploitability':>16}{'value p0':>11}{'visits':>14}{'seconds':>9}")

    def show(cp):
        print(f"{cp.iteration:>10,}{cp.exploitability:>16.3e}{cp.value:>11.5f}{cp.visits:>14,}{cp.seconds:>9.2f}")

    hist = solver.run(iters, every=every, callback=show)
    if args.out:
        S.save(args.out, tree, solver.average(),
               {"algo": solver.name, "iterations": solver.iteration,
                "exploitability": hist.last.exploitability})
        print(f"saved {args.out}")
    return 0


def cmd_explain(args) -> int:
    tree = build_tree(make(args.game))
    plan = Plan(tree)
    strat = _strategy(args, tree, plan)
    if tree.game.name == "kuhn":
        chk = K.check(tree, strat)
        print(f"value to player 0: {plan.values(strat)[0]:+.5f} (theory {K.GAME_VALUE:+.5f})")
        print(f"alpha (how often player 0 bets a jack) = {chk['alpha']:.4f}, theory allows 0 to 1/3")
        print(f"{'infoset':<8}{'P(bet or call)':>16}{'theory':>9}{'error':>9}")
        for key, got, want, err in chk["rows"]:
            print(f"{key:<8}{got:>16.4f}{want:>9.4f}{err:>9.4f}")
        keys = [r[0] for r in chk["rows"]]
    else:
        flt = args.filter
        if flt:
            keys = [k for k in tree.keys if k.startswith(flt)]
        else:  # the first decision of each player, one suit (the others play the same)
            order = B._rank_order(tree)
            keys = [k for k in tree.keys if ":-:" in k and len(k.split(":")[2]) <= 1 and k[1] == "s"]
            keys.sort(key=lambda k: (tree.iset_player[tree.key_index[k]], k.split(":")[2], order.index(k[0])))
        if not keys:
            print(f"no infosets start with {flt!r}")
            return 1
        print(f"value to player 0: {plan.values(strat)[0]:+.5f}")
        for k in keys[: args.limit]:
            i = tree.key_index[k]
            probs = "  ".join(f"{n}={p:.3f}" for n, p in zip(tree.action_names(i), strat[tree.sa_slice(i)]))
            print(f"{k:<16} p{tree.iset_player[i]}  {probs}")
        if len(keys) > args.limit:
            print(f"... {len(keys) - args.limit} more (use --limit)")
        keys = keys[: args.limit]
    if args.plot:
        p = plots.strategy_table(tree, strat, keys, f"{tree.game.name}: average strategy (p0 first, then p1)", args.plot)
        print(f"wrote {p}")
    return 0


def cmd_match(args) -> int:
    tree = build_tree(make(args.game))
    plan = Plan(tree)
    strat = _strategy(args, tree, plan)
    print(f"exact expected winnings per hand, averaged over both seats ({tree.game.name})")
    print(f"{'opponent':<16}{'solution wins':>15}{'best response vs bot':>22}")
    for name in B.BOTS:
        b = B.bot(tree, name)
        print(f"{name:<16}{B.head_to_head(tree, strat, b, plan):>+15.4f}{B.best_response_win(tree, b, plan):>+22.4f}")
    print(f"{'best response':<16}{-B.best_response_win(tree, strat, plan):>+15.4f}")
    return 0


def cmd_bench(args) -> int:
    tree = build_tree(make(args.game))
    plan = Plan(tree)
    iters = args.iters
    mc = args.mc_iters
    hists = []
    print(f"{tree.game.name}: {tree.n_nodes:,} nodes")
    print(f"{'algorithm':<10}{'iterations':>11}{'exploitability':>16}{'visits':>15}{'seconds':>9}")
    for algo in ALGOS:
        n = mc if algo in ("es", "os") else iters
        if n <= 0:
            continue
        solver = _solver(tree, algo, args.seed, plan)
        h = solver.run(n, at=log_checkpoints(n, args.points))
        hists.append(h)
        c = h.last
        print(f"{h.algo:<10}{c.iteration:>11,}{c.exploitability:>16.3e}{c.visits:>15,}{c.seconds:>9.2f}")
    if args.plot:
        p = plots.convergence(hists, f"{tree.game.name}: exploitability of the average strategy", args.plot)
        print(f"wrote {p}")
    return 0


def cmd_play(args) -> int:
    tree = build_tree(make(args.game))
    plan = Plan(tree)
    strat = _strategy(args, tree, plan)
    total = play(tree, strat, hands=args.hands, seed=args.seed)
    print(f"\nafter {args.hands} hands you are {total:+g}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tcfr", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("games", help="tree sizes")
    g.add_argument("names", nargs="*")
    g.set_defaults(fn=cmd_games)

    s = sub.add_parser("solve", help="run a solver and print exploitability")
    s.add_argument("game")
    s.add_argument("--algo", choices=ALGOS, default="cfr+")
    s.add_argument("--iters", type=int, default=0)
    s.add_argument("--every", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_solve)

    for name, fn, hlp in (("explain", cmd_explain, "print a solved strategy"),
                          ("match", cmd_match, "exact results against simple bots"),
                          ("play", cmd_play, "play against the solver")):
        c = sub.add_parser(name, help=hlp)
        c.add_argument("game")
        c.add_argument("--strategy", help="a JSON file from `tcfr solve --out`")
        c.add_argument("--iters", type=int, default=0, help="CFR+ iterations when solving on the spot")
        c.add_argument("--seed", type=int, default=0)
        if name == "explain":
            c.add_argument("--filter", default="", help="only infosets whose key starts with this")
            c.add_argument("--limit", type=int, default=40)
            c.add_argument("--plot")
        if name == "play":
            c.add_argument("--hands", type=int, default=5)
        c.set_defaults(fn=fn)

    b = sub.add_parser("bench", help="compare all six solvers")
    b.add_argument("game", nargs="?", default="leduc")
    b.add_argument("--iters", type=int, default=1000)
    b.add_argument("--mc-iters", type=int, default=100_000)
    b.add_argument("--points", type=int, default=8, help="checkpoints per decade")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--plot")
    b.set_defaults(fn=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, KeyError, FileNotFoundError) as err:
        print(f"tcfr: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
