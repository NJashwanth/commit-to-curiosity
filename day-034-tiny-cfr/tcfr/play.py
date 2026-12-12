"""Play hands against a strategy in the terminal."""

from __future__ import annotations

import random

import numpy as np

from .tree import Tree


def _describe(state, me: int) -> str:
    game_name = type(state).__name__
    if game_name == "KuhnState":
        return f"your card {'JQK'[state.cards[me]]}, betting '{state.history or '-'}'"
    cfg = state.cfg
    board = cfg.card_name(state.cards[2]) if len(state.cards) == 3 else "not dealt"
    pot = sum(state.contrib)
    return (f"your card {cfg.card_name(state.cards[me])}, board {board}, pot {pot}, "
            f"betting '{'/'.join(state.rounds)}'")


def _reveal(state, opp: int) -> str:
    if type(state).__name__ == "KuhnState":
        return "JQK"[state.cards[opp]]
    return state.cfg.card_name(state.cards[opp])


LABELS = {"p": "pass", "b": "bet", "f": "fold", "c": "call", "r": "raise"}


def play(tree: Tree, strategy: np.ndarray, hands: int = 5, seed: int = 0,
         ask=None, say=print) -> float:
    """Play ``hands`` hands, swapping seats each hand. Returns the human's total."""
    ask = ask or input
    rng = random.Random(seed)
    game = tree.game
    total = 0.0
    for h in range(hands):
        me = h % 2
        s = game.initial_state()
        say(f"\nHand {h + 1}: you are player {me} ({'first' if me == 0 else 'second'} to act)")
        while not s.is_terminal():
            if s.is_chance():
                outs = s.chance_outcomes()
                s = s.child(rng.choices([a for a, _ in outs], [p for _, p in outs])[0])
                continue
            acts = list(s.legal_actions())
            names = [game.action_name(a) for a in acts]
            if s.player() == me:
                say("  " + _describe(s, me))
                opts = "/".join(f"{n}={LABELS.get(n, n)}" for n in names)
                while True:
                    try:
                        choice = ask(f"  your move ({opts}): ").strip().lower()[:1]
                    except EOFError:
                        say("\n  no more input, stopping")
                        return total
                    if choice in names:
                        break
                    say("  please type one of " + ", ".join(names))
                s = s.child(acts[names.index(choice)])
            else:
                i = tree.key_index[s.infoset_key()]
                probs = strategy[tree.sa_slice(i)]
                k = rng.choices(range(len(acts)), list(probs))[0]
                say(f"  bot: {LABELS.get(names[k], names[k])}")
                s = s.child(acts[k])
        won = s.payoff() if me == 0 else -s.payoff()
        total += won
        say(f"  bot had {_reveal(s, 1 - me)}. You {'won' if won > 0 else 'lost' if won < 0 else 'split'}"
            f" {abs(won):g}. Running total {total:+g}")
    return total
