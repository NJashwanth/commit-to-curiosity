"""Rock-paper-scissors as an extensive-form game.

Player 0 moves, then player 1 moves without seeing it: both of player 1's
decision nodes are in one information set. ``RockPaperScissors(bonus=2)``
pays double when rock wins, which moves the equilibrium off 1/3 each.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import CHANCE  # noqa: F401  (part of the interface)

ROCK, PAPER, SCISSORS = 0, 1, 2


@dataclass(frozen=True, slots=True)
class RPSState:
    moves: tuple[int, ...] = ()
    bonus: float = 1.0

    def is_terminal(self) -> bool:
        return len(self.moves) == 2

    def is_chance(self) -> bool:
        return False

    def player(self) -> int:
        return len(self.moves)

    def legal_actions(self) -> list[int]:
        return [ROCK, PAPER, SCISSORS]

    def chance_outcomes(self) -> list[tuple[int, float]]:
        return []

    def child(self, action: int) -> "RPSState":
        return RPSState(self.moves + (action,), self.bonus)

    def payoff(self) -> float:
        a, b = self.moves
        if a == b:
            return 0.0
        win = (a - b) % 3 == 1
        winner_move = a if win else b
        size = self.bonus if winner_move == ROCK else 1.0
        return size if win else -size

    def infoset_key(self) -> str:
        return f"p{self.player()}"


class RockPaperScissors:
    def __init__(self, bonus: float = 1.0) -> None:
        self.bonus = float(bonus)
        self.name = "rps" if self.bonus == 1.0 else f"rps{bonus:g}"

    def initial_state(self) -> RPSState:
        return RPSState((), self.bonus)

    def action_name(self, action: int) -> str:
        return "RPS"[action]
