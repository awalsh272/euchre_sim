"""Generic playing-card primitives.

Cards are represented as small integers ``0 .. N-1`` defined by a :class:`DeckSpec`.
A card's suit and rank are recovered arithmetically, which keeps hot loops (solvers,
simulators) fast and lets sets of cards be stored as integer bitmasks.

Examples
--------
>>> spec = DeckSpec(suits=("C", "D", "H", "S"), ranks=("9", "T", "J", "Q", "K", "A"))
>>> spec.size
24
>>> spec.name(spec.card(suit=2, rank=2))
'JH'
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Deck",
    "DeckSpec",
    "bit",
    "iter_bits",
    "mask_of",
    "popcount",
]


def bit(card: int) -> int:
    """Return the single-bit mask for ``card``.

    Parameters
    ----------
    card : int
        Card id.

    Returns
    -------
    int
        ``1 << card``.
    """
    return 1 << card


def mask_of(cards: Iterable[int]) -> int:
    """Build a bitmask from an iterable of card ids.

    Parameters
    ----------
    cards : Iterable[int]
        Card ids.

    Returns
    -------
    int
        Bitmask with one bit set per card.
    """
    m = 0
    for c in cards:
        m |= 1 << c
    return m


def iter_bits(mask: int) -> Iterator[int]:
    """Yield the card ids contained in ``mask`` in ascending order.

    Parameters
    ----------
    mask : int
        Bitmask of cards.

    Yields
    ------
    int
        Card id for each set bit.
    """
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def popcount(mask: int) -> int:
    """Count the cards in ``mask``.

    Parameters
    ----------
    mask : int
        Bitmask of cards.

    Returns
    -------
    int
        Number of set bits.
    """
    return mask.bit_count()


@dataclass(frozen=True)
class DeckSpec:
    """Description of a deck: its suits, ranks and number of copies.

    Card ids are laid out suit-major: ``card = copy * (S * R) + suit * R + rank``
    where ``S`` and ``R`` are the number of suits and ranks.

    Parameters
    ----------
    suits : tuple of str
        Single-character suit labels, e.g. ``("C", "D", "H", "S")``.
    ranks : tuple of str
        Rank labels from lowest to highest natural order, e.g. ``("9", "T", ..., "A")``.
    copies : int, default 1
        Number of copies of each card (2 for pinochle-style decks).
    """

    suits: tuple[str, ...]
    ranks: tuple[str, ...]
    copies: int = 1
    _index: dict[str, int] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        index = {}
        for c in range(self.size):
            index.setdefault(self.name(c), c)
        object.__setattr__(self, "_index", index)

    @property
    def n_suits(self) -> int:
        """int: Number of suits."""
        return len(self.suits)

    @property
    def n_ranks(self) -> int:
        """int: Number of ranks."""
        return len(self.ranks)

    @property
    def size(self) -> int:
        """int: Total number of cards in the deck."""
        return self.n_suits * self.n_ranks * self.copies

    @property
    def full_mask(self) -> int:
        """int: Bitmask containing every card."""
        return (1 << self.size) - 1

    def card(self, suit: int, rank: int, copy: int = 0) -> int:
        """Return the card id for a suit/rank/copy triple.

        Parameters
        ----------
        suit : int
            Suit index.
        rank : int
            Rank index.
        copy : int, default 0
            Copy index for multi-copy decks.

        Returns
        -------
        int
            Card id.
        """
        return copy * self.n_suits * self.n_ranks + suit * self.n_ranks + rank

    def suit(self, card: int) -> int:
        """Return the natural suit index of ``card``.

        Parameters
        ----------
        card : int
            Card id.

        Returns
        -------
        int
            Suit index.
        """
        return (card % (self.n_suits * self.n_ranks)) // self.n_ranks

    def rank(self, card: int) -> int:
        """Return the natural rank index of ``card``.

        Parameters
        ----------
        card : int
            Card id.

        Returns
        -------
        int
            Rank index.
        """
        return card % self.n_ranks

    def name(self, card: int) -> str:
        """Return a short human-readable name like ``"JH"``.

        Parameters
        ----------
        card : int
            Card id.

        Returns
        -------
        str
            Rank label followed by suit label.
        """
        return f"{self.ranks[self.rank(card)]}{self.suits[self.suit(card)]}"

    def names(self, cards: Iterable[int] | int) -> list[str]:
        """Return names for several cards.

        Parameters
        ----------
        cards : Iterable[int] or int
            Card ids, or a bitmask.

        Returns
        -------
        list of str
            Card names.
        """
        it = iter_bits(cards) if isinstance(cards, int) else cards
        return [self.name(c) for c in it]

    def parse(self, name: str) -> int:
        """Parse a card name (case-insensitive, ``10`` accepted for ``T``).

        Parameters
        ----------
        name : str
            Card name such as ``"JH"``, ``"10s"`` or ``"as"``.

        Returns
        -------
        int
            Card id (first copy).

        Raises
        ------
        KeyError
            If the name is not a card in this deck.
        """
        key = name.strip().upper().replace("10", "T")
        return self._index[key]

    def suit_mask(self, suit: int) -> int:
        """Return the bitmask of all cards of a natural suit.

        Parameters
        ----------
        suit : int
            Suit index.

        Returns
        -------
        int
            Bitmask.
        """
        return mask_of(c for c in range(self.size) if self.suit(c) == suit)


@dataclass
class Deck:
    """A shuffleable deck built from a :class:`DeckSpec`.

    Parameters
    ----------
    spec : DeckSpec
        The deck description.
    """

    spec: DeckSpec

    def shuffled(self, rng: np.random.Generator) -> list[int]:
        """Return all card ids in a random order.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        list of int
            A permutation of ``range(spec.size)``.
        """
        return [int(c) for c in rng.permutation(self.spec.size)]

    def deal(self, rng: np.random.Generator, sizes: Sequence[int]) -> list[list[int]]:
        """Shuffle and split the deck into consecutive packets.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source.
        sizes : Sequence[int]
            Packet sizes; their sum must not exceed the deck size.

        Returns
        -------
        list of list of int
            One list of card ids per requested packet.

        Raises
        ------
        ValueError
            If more cards are requested than the deck holds.
        """
        if sum(sizes) > self.spec.size:
            raise ValueError("requested more cards than the deck contains")
        order = self.shuffled(rng)
        out, i = [], 0
        for n in sizes:
            out.append(order[i : i + n])
            i += n
        return out
