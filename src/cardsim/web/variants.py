"""One match per variant in a browser session, switched by the page's variant menu.

:class:`VariantGames` wraps one game per registered variant (see
:mod:`cardsim.variants`) and passes every call to the game of the current variant, so
:mod:`cardsim.web.server` serves it like a single game. Switching keeps each match where
it was: going back to a variant resumes its hand.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from cardsim.variants import DEFAULT_VARIANT, get_variant

__all__ = ["VariantGames"]


class VariantGames:
    """A session's games, one per variant, built on first use.

    Parameters
    ----------
    factories : dict of str to callable
        Variant name -> a function building that variant's web game, in menu order.
    default : str, optional
        The variant shown first (default :data:`~cardsim.variants.DEFAULT_VARIANT` if
        it has a factory, else the first).

    Notes
    -----
    Attributes not defined here (``session``, ``results_dir``, ``last_chat_cost`` ...)
    are read from the current variant's game. :attr:`lock` is shared by all of them, so
    a switch cannot happen in the middle of a request.
    """

    def __init__(self, factories: dict[str, Callable[[], Any]], default: str | None = None) -> None:
        if not factories:
            raise ValueError("need at least one variant")
        for name in factories:
            get_variant(name)  # unknown names fail early
        self.factories = dict(factories)
        if default is None:
            default = DEFAULT_VARIANT if DEFAULT_VARIANT in factories else next(iter(factories))
        if default not in factories:
            raise ValueError(f"no factory for the default variant {default!r}")
        self.variant = default
        self.games: dict[str, Any] = {}
        self.lock = threading.Lock()
        self.current  # build the default game now, like a plain game  # noqa: B018

    @property
    def current(self) -> Any:
        """The current variant's game (built on first use)."""
        g = self.games.get(self.variant)
        if g is None:
            g = self.games[self.variant] = self.factories[self.variant]()
            player = self.__dict__.get("player")
            if player is not None and hasattr(g, "set_player"):
                g.set_player(player)
        return g

    def set_variant(self, name: str) -> None:
        """Switch to another variant's match (its hand resumes where it was).

        Parameters
        ----------
        name : str
            A variant with a factory.

        Raises
        ------
        ValueError
            If there is no game for that variant.
        """
        if name not in self.factories:
            raise ValueError(f"unknown variant {name!r}; choose from {', '.join(self.factories)}")
        self.variant = name
        self.current  # noqa: B018

    def view(self) -> dict[str, Any]:
        """Return the current game's view plus ``variant`` and ``variants`` (name -> label).

        Returns
        -------
        dict
            The view.
        """
        v = self.current.view()
        v["variant"] = self.variant
        v["variants"] = {n: get_variant(n).label for n in self.factories}
        return v

    def set_player(self, name: str) -> None:
        """Set who is playing on every game built so far and every later one.

        Parameters
        ----------
        name : str
            The invite name (for the hand log).
        """
        self.player = name
        for g in self.games.values():
            g.set_player(name)

    def close_hand_log(self) -> None:
        """Log each variant's unfinished match hand as abandoned (the session ends)."""
        for g in self.games.values():
            g.close_hand_log()

    def __getattr__(self, name: str) -> Any:
        if name in ("games", "variant", "factories", "player"):  # not set yet: avoid recursion
            raise AttributeError(name)
        return getattr(self.current, name)
