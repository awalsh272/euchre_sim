"""Euchre family of games."""

from cardsim.core.registry import register_game
from cardsim.games.euchre.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed import TwoHandedEuchre

register_game("two_handed_euchre", TwoHandedEuchreConfig, TwoHandedEuchre)

__all__ = ["TwoHandedEuchre", "TwoHandedEuchreConfig"]
