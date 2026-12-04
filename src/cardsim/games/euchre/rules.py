"""Core euchre rules shared by every euchre variant.

Card layout uses :data:`EUCHRE_SPEC`: suits ``C D H S`` (indices 0-3) and ranks
``9 T J Q K A`` (indices 0-5). Same-colour suits are ``s`` and ``3 - s``
(clubs/spades, diamonds/hearts).

Trump ranking, highest first: right bower (jack of trump), left bower (jack of the
same colour, which *is* a trump card for all purposes), then A K Q T 9 of trump.
Off-suit cards rank A K Q J T 9.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from cardsim.core.cards import DeckSpec

__all__ = [
    "EUCHRE_SPEC",
    "JACK",
    "SUIT_NAMES",
    "TrumpTables",
    "legal_follow_mask",
    "same_color",
    "trump_tables",
]

EUCHRE_SPEC = DeckSpec(suits=("C", "D", "H", "S"), ranks=("9", "T", "J", "Q", "K", "A"))
"""DeckSpec: the 24-card euchre deck."""

SUIT_NAMES = ("clubs", "diamonds", "hearts", "spades")
"""tuple of str: Long suit names by index."""

JACK = 2
"""int: Rank index of the jack."""

_N_RANKS = 6


def same_color(suit: int) -> int:
    """Return the other suit of the same colour.

    Parameters
    ----------
    suit : int
        Suit index (0-3).

    Returns
    -------
    int
        Same-colour suit index.
    """
    return 3 - suit


@dataclass(frozen=True)
class TrumpTables:
    """Precomputed lookup tables for one trump suit.

    Parameters
    ----------
    trump : int
        Trump suit index.
    eff_suit : tuple of int
        Effective suit of each card (the left bower maps to ``trump``).
    strength : tuple of int
        Comparable strength of each card within its effective suit; trump cards are
        all stronger than any non-trump card.
    suit_masks : tuple of int
        Bitmask of the cards in each effective suit.
    """

    trump: int
    eff_suit: tuple[int, ...]
    strength: tuple[int, ...]
    suit_masks: tuple[int, ...]

    @property
    def right_bower(self) -> int:
        """int: Card id of the right bower."""
        return EUCHRE_SPEC.card(self.trump, JACK)

    @property
    def left_bower(self) -> int:
        """int: Card id of the left bower."""
        return EUCHRE_SPEC.card(same_color(self.trump), JACK)

    @property
    def trump_mask(self) -> int:
        """int: Bitmask of all seven trump cards."""
        return self.suit_masks[self.trump]

    def beats(self, lead: int, other: int) -> bool:
        """Return whether ``other`` beats ``lead`` when played to a trick ``lead`` started.

        Parameters
        ----------
        lead : int
            Card that led the trick.
        other : int
            Card played second.

        Returns
        -------
        bool
            ``True`` if ``other`` wins the trick.
        """
        le, oe = self.eff_suit[lead], self.eff_suit[other]
        if oe == le:
            return self.strength[other] > self.strength[lead]
        return oe == self.trump


@cache
def trump_tables(trump: int) -> TrumpTables:
    """Return (cached) lookup tables for ``trump``.

    Parameters
    ----------
    trump : int
        Trump suit index.

    Returns
    -------
    TrumpTables
        Lookup tables.
    """
    left = EUCHRE_SPEC.card(same_color(trump), JACK)
    right = EUCHRE_SPEC.card(trump, JACK)
    eff, strength = [], []
    masks = [0, 0, 0, 0]
    for c in range(EUCHRE_SPEC.size):
        s, r = EUCHRE_SPEC.suit(c), EUCHRE_SPEC.rank(c)
        if c == right:
            e, st = trump, 100 + 20
        elif c == left:
            e, st = trump, 100 + 19
        elif s == trump:
            e, st = trump, 100 + r
        else:
            e, st = s, r
        eff.append(e)
        strength.append(st)
        masks[e] |= 1 << c
    return TrumpTables(trump, tuple(eff), tuple(strength), tuple(masks))


def legal_follow_mask(available: int, lead: int, tables: TrumpTables) -> int:
    """Return the cards that may legally be played to a trick led by ``lead``.

    Parameters
    ----------
    available : int
        Bitmask of the cards the player could play.
    lead : int
        Card that led the trick.
    tables : TrumpTables
        Tables for the current trump suit.

    Returns
    -------
    int
        ``available`` restricted to the led effective suit, or all of
        ``available`` if the player cannot follow.
    """
    follow = available & tables.suit_masks[tables.eff_suit[lead]]
    return follow if follow else available
