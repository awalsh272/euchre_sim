"""Registry of the playable euchre variants.

Shared code (the web shell, CLI, study runner and dashboard) looks a variant up here by
name instead of importing a variant package, so shared modules never import from a
variant package directly. Each :class:`Variant` names its parts by dotted path
(``"module:attribute"``) and :meth:`Variant.load` imports one on first use, which keeps
this module free of import cycles.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_VARIANT",
    "VARIANTS",
    "Variant",
    "get_variant",
    "register_variant",
    "variant_for_game",
]


@dataclass(frozen=True)
class Variant:
    """One playable variant and where its parts live.

    Parameters
    ----------
    name : str
        Registry key, e.g. ``"two_handed"``.
    label : str
        Human-readable name for menus, e.g. ``"Two-handed euchre"``.
    game : str
        Name of the game in :mod:`cardsim.core.registry`.
    parts : dict of str to str
        Part name -> ``"module:attribute"``. Known parts: ``game_cls``, ``agents`` (bot
        name -> factory), ``tracker``, ``advise``, ``review``, ``web_game``,
        ``warm_up``, ``deal_from_record`` (a hand log's true deal back to a state, see
        :mod:`cardsim.web.hand_log`), ``coach_tools`` (the coach line's tool specs) and
        ``coach_session`` (the coach's session class); for bid studies other than
        two-handed, ``study_records`` (the per-deal worker), ``study_manifest`` (extra
        manifest fields) and ``dashboard_data`` (the variant's dashboard summary).
    coach_line : str
        Folder of the variant's coach configs under ``assistant/coach_configs``.
    coach_prompt : str
        Name of the variant's Langfuse prompt (the coach registry).
    roles : tuple of str
        Decision roles in the variant's bid studies, in dashboard order.
    """

    name: str
    label: str
    game: str
    parts: dict[str, str] = field(default_factory=dict)
    coach_line: str = ""
    coach_prompt: str = ""
    roles: tuple[str, ...] = ()

    def load(self, part: str) -> Any:
        """Import and return one part of the variant.

        Parameters
        ----------
        part : str
            A key of :attr:`parts`.

        Returns
        -------
        Any
            The named attribute of its module.
        """
        try:
            target = self.parts[part]
        except KeyError:
            raise KeyError(f"variant {self.name!r} has no part {part!r}") from None
        module, _, attr = target.partition(":")
        return getattr(importlib.import_module(module), attr)


VARIANTS: dict[str, Variant] = {}
"""dict: variant name -> :class:`Variant`, in menu order."""


def register_variant(variant: Variant) -> Variant:
    """Add a variant to :data:`VARIANTS` (replacing one of the same name).

    Parameters
    ----------
    variant : Variant
        The variant.

    Returns
    -------
    Variant
        The same variant.
    """
    VARIANTS[variant.name] = variant
    return variant


def get_variant(name: str) -> Variant:
    """Return a registered variant by name.

    Parameters
    ----------
    name : str
        Variant name.

    Returns
    -------
    Variant
        The variant.

    Raises
    ------
    KeyError
        If no variant of that name is registered.
    """
    try:
        return VARIANTS[name]
    except KeyError:
        raise KeyError(f"unknown variant {name!r}; known: {sorted(VARIANTS)}") from None


register_variant(
    Variant(
        name="two_handed",
        label="Two-handed euchre",
        game="two_handed_euchre",
        parts={
            "game_cls": "cardsim.games.euchre.two_handed.game:TwoHandedEuchre",
            "agents": "cardsim.cli:_AGENTS",
            "tracker": "cardsim.games.euchre.two_handed.tracker:TableTracker",
            "advise": "cardsim.analysis.two_handed.advice:advise",
            "review": "cardsim.analysis.two_handed.review:review_hand",
            "web_game": "cardsim.web.two_handed:WebGame",
            "warm_up": "cardsim.web.two_handed:warm_up",
            "deal_from_record": "cardsim.web.two_handed:deal_from_record",
            "coach_tools": "cardsim.assistant.two_handed.tools:TOOL_SPECS",
            "coach_session": "cardsim.assistant.two_handed.tools:TableSession",
        },
        coach_line="two_handed",
        coach_prompt="coach",
        roles=("non_dealer", "dealer_stuck"),
    )
)

register_variant(
    Variant(
        name="four_handed",
        label="Four-handed euchre",
        game="four_handed_euchre",
        parts={
            "game_cls": "cardsim.games.euchre.four_handed.game:FourHandedEuchre",
            "agents": "cardsim.games.euchre.four_handed.agents:AGENTS",
            "tracker": "cardsim.games.euchre.four_handed.tracker:FourHandedTracker",
            "advise": "cardsim.analysis.four_handed.advice:advise",
            "review": "cardsim.analysis.four_handed.review:review_hand",
            "web_game": "cardsim.web.four_handed:FourHandedWebGame",
            "warm_up": "cardsim.web.four_handed:warm_up",
            "deal_from_record": "cardsim.web.four_handed:deal_from_record",
            "study_records": "cardsim.analysis.four_handed.study:deal_records",
            "study_manifest": "cardsim.analysis.four_handed.study:manifest_extras",
            "dashboard_data": "cardsim.analysis.four_handed.dashboard:dashboard_data",
            "coach_tools": "cardsim.assistant.four_handed.tools:TOOL_SPECS",
            "coach_session": "cardsim.assistant.four_handed.tools:FourHandedSession",
        },
        coach_line="four_handed",
        coach_prompt="coach-4h",
        roles=(
            "r1_seat1",
            "r1_seat2",
            "r1_seat3",
            "r1_dealer",
            "r2_seat1",
            "r2_seat2",
            "r2_seat3",
            "r2_dealer_stuck",
        ),
    )
)

DEFAULT_VARIANT = "two_handed"
"""str: the variant a new session starts with."""


def variant_for_game(game_name: str) -> Variant:
    """Return the variant whose registry game is ``game_name``.

    Parameters
    ----------
    game_name : str
        Name in :mod:`cardsim.core.registry`, e.g. ``"four_handed_euchre"``.

    Returns
    -------
    Variant
        The variant.

    Raises
    ------
    KeyError
        If no variant plays that game.
    """
    for v in VARIANTS.values():
        if v.game == game_name:
            return v
    raise KeyError(f"no variant plays {game_name!r}")
