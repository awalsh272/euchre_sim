"""Generic agents that can play any :class:`~cardsim.core.game.Game`."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

__all__ = ["Agent", "HumanAgent", "RandomAgent"]


class Agent(Protocol):
    """Protocol for a player policy."""

    def act(self, game: Any, state: Any, rng: np.random.Generator) -> int:
        """Choose an action for the player to act in ``state``.

        Agents must only use information visible to that player (see
        :meth:`Game.observation`); the full state is passed for convenience.

        Parameters
        ----------
        game : Game
            The game being played.
        state : Any
            Current state.
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        int
            A legal action.
        """
        ...


class RandomAgent:
    """Choose uniformly among legal actions."""

    def act(self, game: Any, state: Any, rng: np.random.Generator) -> int:
        """Return a uniformly random legal action.

        Parameters
        ----------
        game : Game
            The game being played.
        state : Any
            Current state.
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        int
            A legal action.
        """
        actions = list(game.legal_actions(state))
        return actions[int(rng.integers(len(actions)))]


class HumanAgent:
    """Prompt on stdin for an action (for interactive play)."""

    def act(self, game: Any, state: Any, rng: np.random.Generator) -> int:
        """Print the observation and read an action index from stdin.

        Parameters
        ----------
        game : Game
            The game being played.
        state : Any
            Current state.
        rng : numpy.random.Generator
            Unused.

        Returns
        -------
        int
            The chosen legal action.
        """
        player = game.current_player(state)
        print(game.observation(state, player))
        actions = list(game.legal_actions(state))
        for i, a in enumerate(actions):
            print(f"  [{i}] {game.action_name(state, a)}")
        while True:
            raw = input("choice> ").strip()
            if raw.isdigit() and int(raw) < len(actions):
                return actions[int(raw)]
            print("invalid choice")
