"""Games: Kuhn poker, Leduc hold'em (and bigger decks), rock-paper-scissors."""

from __future__ import annotations

from .kuhn import KuhnPoker
from .leduc import LeducHoldem
from .rps import RockPaperScissors

__all__ = ["KuhnPoker", "LeducHoldem", "RockPaperScissors", "make", "GAME_NAMES"]

GAME_NAMES = ["kuhn", "leduc", "rps", "rps2", "leduc4", "leduc5", "leduc13"]


def make(name: str):
    """Build a game from a short name like ``kuhn``, ``leduc`` or ``leduc5``.

    ``leducN`` uses N ranks and 2 suits; ``leducNxS`` sets the suits too.
    ``rpsB`` pays B when rock wins.
    """
    name = name.strip().lower()
    if name == "kuhn":
        return KuhnPoker()
    if name.startswith("rps"):
        rest = name[3:]
        return RockPaperScissors(float(rest) if rest else 1.0)
    if name.startswith("leduc"):
        rest = name[5:]
        if not rest:
            return LeducHoldem()
        ranks, _, suits = rest.partition("x")
        try:
            return LeducHoldem(ranks=int(ranks), suits=int(suits) if suits else 2)
        except ValueError as err:
            raise ValueError(f"bad Leduc size in {name!r}: {err}") from None
    raise ValueError(f"unknown game {name!r}; try one of {', '.join(GAME_NAMES)}")
