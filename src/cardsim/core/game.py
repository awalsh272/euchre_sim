"""Abstract interface every simulated card game implements.

Solvers, agents and simulators only talk to games through :class:`Game`, so adding a new
game means implementing this protocol and registering it (see :mod:`cardsim.core.registry`).

States are treated as immutable values: :meth:`Game.apply` returns a new state.
Actions are plain ``int`` values whose meaning is game-defined; use
:meth:`Game.action_name` to render them.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

import numpy as np

__all__ = ["Game", "StateT"]

StateT = TypeVar("StateT")


@runtime_checkable
class Game(Protocol[StateT]):
    """Protocol for a turn-based, possibly imperfect-information card game.

    Attributes
    ----------
    name : str
        Registry name of the game.
    num_players : int
        Number of seats.
    """

    name: str
    num_players: int

    def new_state(self, rng: np.random.Generator) -> StateT:
        """Deal a fresh hand and return the initial state.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source used for shuffling.

        Returns
        -------
        StateT
            Initial state.
        """
        ...

    def current_player(self, state: StateT) -> int:
        """Return the seat to act, or ``-1`` if the state is terminal.

        Parameters
        ----------
        state : StateT
            Game state.

        Returns
        -------
        int
            Seat index.
        """
        ...

    def legal_actions(self, state: StateT) -> Sequence[int]:
        """Return the legal actions for the player to act.

        Parameters
        ----------
        state : StateT
            Game state.

        Returns
        -------
        Sequence[int]
            Legal actions.
        """
        ...

    def apply(self, state: StateT, action: int) -> StateT:
        """Return the state after ``action``.

        Parameters
        ----------
        state : StateT
            Game state.
        action : int
            A legal action.

        Returns
        -------
        StateT
            New state.
        """
        ...

    def is_terminal(self, state: StateT) -> bool:
        """Return whether the hand is over.

        Parameters
        ----------
        state : StateT
            Game state.

        Returns
        -------
        bool
            ``True`` if no more actions are possible.
        """
        ...

    def returns(self, state: StateT) -> tuple[float, ...]:
        """Return the points scored by each seat in a terminal state.

        Parameters
        ----------
        state : StateT
            Terminal state.

        Returns
        -------
        tuple of float
            Points per seat.
        """
        ...

    def observation(self, state: StateT, player: int) -> Any:
        """Return everything ``player`` can legitimately see.

        Parameters
        ----------
        state : StateT
            Game state.
        player : int
            Observing seat.

        Returns
        -------
        Any
            Game-defined observation object.
        """
        ...

    def determinize(self, state: StateT, player: int, rng: np.random.Generator) -> StateT:
        """Sample a full state consistent with ``player``'s observation.

        Parameters
        ----------
        state : StateT
            True state (only the parts ``player`` can observe are used).
        player : int
            Observing seat.
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        StateT
            A state indistinguishable from ``state`` to ``player``.
        """
        ...

    def state_key(self, state: StateT) -> Hashable:
        """Return a hashable key identifying ``state`` for transposition tables.

        Parameters
        ----------
        state : StateT
            Game state.

        Returns
        -------
        Hashable
            Key such that equal keys imply equal future play.
        """
        ...

    def action_name(self, state: StateT, action: int) -> str:
        """Render an action for humans.

        Parameters
        ----------
        state : StateT
            Game state (some games need context to name actions).
        action : int
            Action.

        Returns
        -------
        str
            Human-readable action label.
        """
        ...
