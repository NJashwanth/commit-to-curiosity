"""The small interface every game implements.

A game is a two-player zero-sum extensive-form game with chance. States are
immutable: ``child(action)`` returns a new state. Payoffs are reported for
player 0; player 1 receives the negation.
"""

from __future__ import annotations

from typing import Protocol, Sequence

CHANCE = -1


class State(Protocol):
    def is_terminal(self) -> bool: ...

    def is_chance(self) -> bool: ...

    def player(self) -> int:
        """0 or 1 at decision nodes, CHANCE at chance nodes."""

    def legal_actions(self) -> Sequence[int]: ...

    def chance_outcomes(self) -> Sequence[tuple[int, float]]: ...

    def child(self, action: int) -> "State": ...

    def payoff(self) -> float:
        """Payoff to player 0 at a terminal state."""

    def infoset_key(self) -> str:
        """What the player to act knows, as a readable string."""


class Game(Protocol):
    name: str

    def initial_state(self) -> State: ...

    def action_name(self, action: int) -> str: ...
