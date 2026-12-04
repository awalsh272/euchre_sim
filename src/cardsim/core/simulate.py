"""Play hands between agents and collect results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["HandResult", "play_hand", "run_many"]


@dataclass(frozen=True)
class HandResult:
    """Outcome of one simulated hand.

    Parameters
    ----------
    seed : int
        Seed used to deal this hand.
    returns : tuple of float
        Points scored per seat.
    actions : tuple of int
        Every action taken, in order.
    summary : dict
        Game-specific summary (e.g. trump, caller, tricks won).
    """

    seed: int
    returns: tuple[float, ...]
    actions: tuple[int, ...]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a flat, JSON-serializable dict.

        Returns
        -------
        dict
            Hand result fields; ``summary`` keys are merged at top level.
        """
        out: dict[str, Any] = {"seed": self.seed}
        for i, r in enumerate(self.returns):
            out[f"points_p{i}"] = r
        out.update(self.summary)
        return out


def play_hand(game: Any, agents: Sequence[Any], seed: int) -> HandResult:
    """Deal one hand with ``seed`` and play it out.

    Parameters
    ----------
    game : Game
        Game to play.
    agents : Sequence[Agent]
        One agent per seat.
    seed : int
        Seed for the deal and for agents' randomness.

    Returns
    -------
    HandResult
        Outcome of the hand.
    """
    rng = np.random.default_rng(seed)
    state = game.new_state(rng)
    actions = []
    while not game.is_terminal(state):
        p = game.current_player(state)
        a = agents[p].act(game, state, rng)
        actions.append(a)
        state = game.apply(state, a)
    summary = game.summary(state) if hasattr(game, "summary") else {}
    return HandResult(seed, tuple(game.returns(state)), tuple(actions), summary)


def run_many(game: Any, agents: Sequence[Any], n: int, seed: int = 0) -> list[HandResult]:
    """Play ``n`` independent hands.

    Parameters
    ----------
    game : Game
        Game to play.
    agents : Sequence[Agent]
        One agent per seat.
    n : int
        Number of hands.
    seed : int, default 0
        Base seed; hand ``i`` uses ``seed + i`` so any hand is reproducible.

    Returns
    -------
    list of HandResult
        One result per hand.
    """
    return [play_hand(game, agents, seed + i) for i in range(n)]
