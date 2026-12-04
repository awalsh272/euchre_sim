"""Load game rule configs from TOML files.

A config file names its game and lists rule options in a ``[rules]`` table::

    game = "two_handed_euchre"

    [rules]
    tricks_to_make = 7

Unknown keys raise an error so typos never silently fall back to defaults.
"""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path
from typing import Any

from cardsim.core.registry import get_game_entry

__all__ = ["config_from_dict", "config_to_dict", "load_config", "load_game"]


def config_from_dict(game: str, rules: dict[str, Any]) -> Any:
    """Build a game's config dataclass from a dict of rule options.

    Parameters
    ----------
    game : str
        Registry name of the game.
    rules : dict
        Rule options; keys must be fields of the game's config class.

    Returns
    -------
    Any
        Instance of the game's config dataclass.

    Raises
    ------
    ValueError
        If ``rules`` contains keys the config class does not define.
    """
    cls = get_game_entry(game).config_cls
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(rules) - names
    if unknown:
        raise ValueError(f"unknown rule option(s) for {game}: {sorted(unknown)}")
    return cls(**rules)


def config_to_dict(config: Any) -> dict[str, Any]:
    """Convert a config dataclass to a plain dict.

    Parameters
    ----------
    config : Any
        Config dataclass instance.

    Returns
    -------
    dict
        Field name to value.
    """
    return dataclasses.asdict(config)


def load_config(path: str | Path) -> tuple[str, Any]:
    """Read a TOML config file.

    Parameters
    ----------
    path : str or Path
        Path to the TOML file.

    Returns
    -------
    tuple of (str, Any)
        Game name and its config dataclass instance.
    """
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    game = data["game"]
    return game, config_from_dict(game, data.get("rules", {}))


def load_game(path: str | Path) -> Any:
    """Construct a game object from a TOML config file.

    Parameters
    ----------
    path : str or Path
        Path to the TOML file.

    Returns
    -------
    Any
        A :class:`cardsim.core.game.Game` implementation.
    """
    game, config = load_config(path)
    return get_game_entry(game).factory(config)
