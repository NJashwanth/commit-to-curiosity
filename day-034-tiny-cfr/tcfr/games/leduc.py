"""Leduc hold'em (Southey et al., 2005) and larger variants.

The default deck has 3 ranks x 2 suits. Each player antes 1 and gets one
private card. A betting round follows, then one public card is dealt and a
second betting round follows. Bets are 2 in round 1 and 4 in round 2, with at
most 2 raises per round. A pair with the public card wins, otherwise the
higher card wins, and equal ranks split the pot.

Encoding follows OpenSpiel's ``leduc_poker``: card ``c`` has rank ``c //
suits``, actions are 0 = fold, 1 = call (or check), 2 = raise (or bet), fold
is only legal when facing a bet, and player 0 acts first in both rounds. With
the defaults the tree has 9,457 nodes, 5,520 terminals and 936 information
sets, the same as OpenSpiel's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .base import CHANCE

FOLD, CALL, RAISE = 0, 1, 2
RANK_NAMES = "23456789TJQKA"
SUIT_NAMES = "shdc"


@dataclass(frozen=True, slots=True)
class LeducConfig:
    ranks: int = 3
    suits: int = 2
    raises: int = 2
    bets: tuple[int, int] = (2, 4)
    ante: int = 1

    def __post_init__(self) -> None:
        if not 2 <= self.ranks <= 13 or not 1 <= self.suits <= 4:
            raise ValueError("ranks must be 2..13 and suits 1..4")
        if self.ranks * self.suits < 3:
            raise ValueError("the deck needs at least 3 cards")
        if self.raises < 0:
            raise ValueError("raises must be >= 0")

    def rank(self, card: int) -> int:
        return card // self.suits

    def card_name(self, card: int) -> str:
        # The top `ranks` ranks of a normal deck: 3 ranks are J, Q, K.
        offset = 12 - self.ranks if self.ranks <= 12 else 0
        return RANK_NAMES[offset + self.rank(card)] + SUIT_NAMES[card % self.suits]


@dataclass(frozen=True, slots=True)
class LeducState:
    cfg: LeducConfig = field(repr=False)
    cards: tuple[int, ...] = ()  # p0, p1, then the public card
    rounds: tuple[str, ...] = ("",)  # betting so far, one string per round: f c r
    contrib: tuple[int, int] = (1, 1)
    raises_left: int = 2
    to_act: int = 0
    folded: int = -1  # player who folded

    def is_terminal(self) -> bool:
        if self.folded >= 0:
            return True
        return len(self.rounds) == 2 and self._round_closed()

    def is_chance(self) -> bool:
        if self.is_terminal():
            return False
        if len(self.cards) < 2:
            return True
        return len(self.rounds) == 1 and self._round_closed()

    def _round_closed(self) -> bool:
        r = self.rounds[-1]
        return len(r) >= 2 and r[-1] == "c"

    def player(self) -> int:
        return CHANCE if self.is_chance() else self.to_act

    def legal_actions(self) -> list[int]:
        facing = self.contrib[1 - self.to_act] > self.contrib[self.to_act]
        acts = [FOLD] if facing else []
        acts.append(CALL)
        if self.raises_left > 0:
            acts.append(RAISE)
        return acts

    def chance_outcomes(self) -> list[tuple[int, float]]:
        n = self.cfg.ranks * self.cfg.suits
        left = [c for c in range(n) if c not in self.cards]
        return [(c, 1.0 / len(left)) for c in left]

    def child(self, action: int) -> "LeducState":
        cfg = self.cfg
        if self.is_chance():
            cards = self.cards + (action,)
            if len(cards) == 3:  # public card: start round 2, player 0 first
                return LeducState(cfg, cards, self.rounds + ("",), self.contrib, cfg.raises, 0)
            return LeducState(cfg, cards, self.rounds, self.contrib, self.raises_left, 0)
        p = self.to_act
        rounds = self.rounds[:-1] + (self.rounds[-1] + "fcr"[action],)
        contrib = list(self.contrib)
        raises_left = self.raises_left
        if action == FOLD:
            return LeducState(cfg, self.cards, rounds, self.contrib, raises_left, 1 - p, folded=p)
        contrib[p] = contrib[1 - p]  # call or check
        if action == RAISE:
            contrib[p] += cfg.bets[len(self.rounds) - 1]
            raises_left -= 1
        return LeducState(cfg, self.cards, rounds, (contrib[0], contrib[1]), raises_left, 1 - p)

    def payoff(self) -> float:
        if self.folded == 0:
            return -float(self.contrib[0])
        if self.folded == 1:
            return float(self.contrib[1])
        r0, r1, rb = (self.cfg.rank(c) for c in self.cards)
        s0 = (1, r0) if r0 == rb else (0, r0)
        s1 = (1, r1) if r1 == rb else (0, r1)
        if s0 == s1:
            return 0.0
        return float(self.contrib[1]) if s0 > s1 else -float(self.contrib[0])

    def infoset_key(self) -> str:
        cfg = self.cfg
        mine = cfg.card_name(self.cards[self.to_act])
        board = cfg.card_name(self.cards[2]) if len(self.cards) == 3 else "-"
        return f"{mine}:{board}:{'/'.join(self.rounds)}"


class LeducHoldem:
    def __init__(self, ranks: int = 3, suits: int = 2, raises: int = 2,
                 bets: tuple[int, int] = (2, 4), ante: int = 1) -> None:
        self.cfg = LeducConfig(ranks, suits, raises, tuple(bets), ante)
        default = (ranks, suits, raises, tuple(bets), ante) == (3, 2, 2, (2, 4), 1)
        self.name = "leduc" if default else f"leduc{ranks}x{suits}"

    def initial_state(self) -> LeducState:
        a = self.cfg.ante
        return LeducState(self.cfg, (), ("",), (a, a), self.cfg.raises, 0)

    def action_name(self, action: int) -> str:
        return "fcr"[action]

    def __repr__(self) -> str:
        c = self.cfg
        return f"LeducHoldem(ranks={c.ranks}, suits={c.suits}, raises={c.raises}, bets={c.bets})"
