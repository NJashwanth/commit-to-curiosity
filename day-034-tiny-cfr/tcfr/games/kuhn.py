"""Kuhn poker (Kuhn, 1950).

Three cards J < Q < K, each player antes 1 and gets one card. Player 0 checks
or bets 1; player 1 checks or bets after a check, or calls or folds after a
bet; after check-bet, player 0 calls or folds. Higher card wins at showdown.

Encoding follows OpenSpiel's ``kuhn_poker``: cards 0, 1, 2 and actions
0 = pass (check or fold) and 1 = bet (bet or call). The game value for
player 0 is -1/18.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import CHANCE

PASS, BET = 0, 1
RANKS = "JQK"


@dataclass(frozen=True, slots=True)
class KuhnState:
    cards: tuple[int, ...] = ()
    history: str = ""  # 'p' and 'b'

    def is_chance(self) -> bool:
        return len(self.cards) < 2

    def is_terminal(self) -> bool:
        h = self.history
        return h in ("pp", "bp", "bb", "pbp", "pbb")

    def player(self) -> int:
        if self.is_chance():
            return CHANCE
        return len(self.history) % 2

    def legal_actions(self) -> list[int]:
        return [PASS, BET]

    def chance_outcomes(self) -> list[tuple[int, float]]:
        left = [c for c in range(3) if c not in self.cards]
        return [(c, 1.0 / len(left)) for c in left]

    def child(self, action: int) -> "KuhnState":
        if self.is_chance():
            return KuhnState(self.cards + (action,), self.history)
        return KuhnState(self.cards, self.history + "pb"[action])

    def payoff(self) -> float:
        h = self.history
        if h == "bp":
            return 1.0  # player 1 folded
        if h == "pbp":
            return -1.0  # player 0 folded
        stake = 2.0 if "b" in h else 1.0
        return stake if self.cards[0] > self.cards[1] else -stake

    def infoset_key(self) -> str:
        return f"{RANKS[self.cards[self.player()]]}:{self.history}"


class KuhnPoker:
    name = "kuhn"

    def initial_state(self) -> KuhnState:
        return KuhnState()

    def action_name(self, action: int) -> str:
        return "pb"[action]

    def __repr__(self) -> str:
        return "KuhnPoker()"
