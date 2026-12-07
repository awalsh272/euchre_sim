"""Generic alpha-beta minimax for two-sided, zero-sum, perfect-information games.

This solver works on any :class:`cardsim.core.game.Game` through its public protocol.
It is slow compared with a game-specific solver, and it is meant as a reference
implementation for tests and for new games that do not have a fast solver yet.

Seat 0 maximizes and seat 1 minimizes the value given by ``value_fn``. A game with more
than two seats must give a ``side(seat)`` method (0 or 1) for its partnerships: side 0
maximizes and side 1 minimizes.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Any

from cardsim.core.game import Game

__all__ = ["Minimax", "net_returns"]

_EXACT, _LOWER, _UPPER = 0, 1, 2


def net_returns(game: Game, state: Any) -> float:
    """Return seat 0's points minus seat 1's points in a terminal state.

    Parameters
    ----------
    game : Game
        Game.
    state : Any
        Terminal state.

    Returns
    -------
    float
        Net value for seat 0.
    """
    r = game.returns(state)
    return float(r[0] - r[1])


class Minimax:
    """Alpha-beta search with a transposition table.

    Parameters
    ----------
    game : Game
        A two-player game, or a partnership game with a ``side(seat)`` method. Every
        state passed in must be fully known.
    value_fn : callable, optional
        ``value_fn(game, state) -> float`` giving seat 0's value of a terminal state.
        Defaults to :func:`net_returns`.

    Notes
    -----
    The transposition table is keyed by :meth:`Game.state_key` and persists between
    calls, so reuse one instance for many queries on the same game tree.
    """

    def __init__(
        self,
        game: Game,
        value_fn: Callable[[Game, Any], float] | None = None,
    ) -> None:
        side = getattr(game, "side", None)
        if game.num_players != 2 and side is None:
            raise ValueError("minimax needs a two-player game or a game with side()")
        self.game = game
        self._side = side if side is not None else (lambda seat: seat)
        self.value_fn = value_fn or net_returns
        self._tt: dict[Hashable, tuple[float, int]] = {}
        self.nodes = 0

    def value(self, state: Any) -> float:
        """Return the minimax value of ``state`` for seat 0.

        Parameters
        ----------
        state : Any
            Fully known game state.

        Returns
        -------
        float
            Minimax value.
        """
        return self._search(state, float("-inf"), float("inf"))

    def action_values(self, state: Any) -> dict[int, float]:
        """Return the minimax value for seat 0 after each legal action.

        Parameters
        ----------
        state : Any
            Fully known, non-terminal game state.

        Returns
        -------
        dict of int to float
            Action to the minimax value of the resulting state.
        """
        g = self.game
        return {a: self.value(g.apply(state, a)) for a in g.legal_actions(state)}

    def _search(self, state: Any, alpha: float, beta: float) -> float:
        g = self.game
        if g.is_terminal(state):
            return self.value_fn(g, state)
        key = g.state_key(state)
        entry = self._tt.get(key)
        if entry is not None:
            v, flag = entry
            if flag == _EXACT:
                return v
            if flag == _LOWER and v >= beta:
                return v
            if flag == _UPPER and v <= alpha:
                return v
        self.nodes += 1
        a0, b0 = alpha, beta
        maximizing = self._side(g.current_player(state)) == 0
        best = float("-inf") if maximizing else float("inf")
        for action in g.legal_actions(state):
            v = self._search(g.apply(state, action), alpha, beta)
            if maximizing:
                best = max(best, v)
                alpha = max(alpha, v)
            else:
                best = min(best, v)
                beta = min(beta, v)
            if alpha >= beta:
                break
        if best <= a0:
            flag = _UPPER
        elif best >= b0:
            flag = _LOWER
        else:
            flag = _EXACT
        self._tt[key] = (best, flag)
        return best
