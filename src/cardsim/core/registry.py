"""Registry mapping game names to config classes and game factories.

New games register themselves at import time::

    register_game("two_handed_euchre", TwoHandedEuchreConfig, TwoHandedEuchre)

and are then constructible from a TOML config via :func:`cardsim.core.config.load_game`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["GameEntry", "available_games", "get_game_entry", "register_game"]


@dataclass(frozen=True)
class GameEntry:
    """A registered game.

    Parameters
    ----------
    name : str
        Registry name (matches the ``game`` key in config files).
    config_cls : type
        Dataclass holding the game's rule options.
    factory : Callable
        Callable ``factory(config) -> Game``.
    """

    name: str
    config_cls: type
    factory: Callable[[Any], Any]


_REGISTRY: dict[str, GameEntry] = {}


def register_game(name: str, config_cls: type, factory: Callable[[Any], Any]) -> None:
    """Register a game under ``name``.

    Parameters
    ----------
    name : str
        Registry name.
    config_cls : type
        Rule-options dataclass.
    factory : Callable
        ``factory(config) -> Game``.
    """
    _REGISTRY[name] = GameEntry(name, config_cls, factory)


def _ensure_builtin_games() -> None:
    # Importing the package registers built-in games.
    import cardsim.games  # noqa: F401


def get_game_entry(name: str) -> GameEntry:
    """Look up a registered game.

    Parameters
    ----------
    name : str
        Registry name.

    Returns
    -------
    GameEntry
        The registered entry.

    Raises
    ------
    KeyError
        If no game is registered under ``name``.
    """
    _ensure_builtin_games()
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown game {name!r}; available: {sorted(_REGISTRY)}") from exc


def available_games() -> list[str]:
    """List registered game names.

    Returns
    -------
    list of str
        Sorted game names.
    """
    _ensure_builtin_games()
    return sorted(_REGISTRY)
