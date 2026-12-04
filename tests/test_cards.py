import numpy as np
import pytest

from cardsim.core.cards import Deck, DeckSpec, iter_bits, mask_of, popcount

SPEC = DeckSpec(suits=("C", "D", "H", "S"), ranks=("9", "T", "J", "Q", "K", "A"))


def test_spec_size_and_names():
    assert SPEC.size == 24
    names = SPEC.names(range(24))
    assert len(set(names)) == 24
    assert SPEC.parse("10s") == SPEC.parse("TS")
    assert SPEC.name(SPEC.parse("jh")) == "JH"


def test_suit_rank_roundtrip():
    for c in range(SPEC.size):
        assert SPEC.card(SPEC.suit(c), SPEC.rank(c)) == c


def test_bitmask_helpers():
    m = mask_of([0, 5, 23])
    assert list(iter_bits(m)) == [0, 5, 23]
    assert popcount(m) == 3


def test_multi_copy_deck():
    spec = DeckSpec(suits=("C",), ranks=("A",), copies=2)
    assert spec.size == 2
    assert spec.name(0) == spec.name(1) == "AC"


def test_deal_partitions_deck():
    packets = Deck(SPEC).deal(np.random.default_rng(1), [12, 12])
    assert sorted(packets[0] + packets[1]) == list(range(24))
    with pytest.raises(ValueError):
        Deck(SPEC).deal(np.random.default_rng(1), [25])
