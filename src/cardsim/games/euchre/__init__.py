"""Euchre family of games.

Shared rules live in :mod:`cardsim.games.euchre.rules`; each variant has its own
subpackage (:mod:`cardsim.games.euchre.two_handed`,
:mod:`cardsim.games.euchre.four_handed`).
"""

from cardsim.core.registry import register_game
from cardsim.games.euchre.four_handed import FourHandedEuchre, FourHandedEuchreConfig
from cardsim.games.euchre.two_handed import TwoHandedEuchre, TwoHandedEuchreConfig

register_game("two_handed_euchre", TwoHandedEuchreConfig, TwoHandedEuchre)
register_game("four_handed_euchre", FourHandedEuchreConfig, FourHandedEuchre)

__all__ = [
    "FourHandedEuchre",
    "FourHandedEuchreConfig",
    "TwoHandedEuchre",
    "TwoHandedEuchreConfig",
]
