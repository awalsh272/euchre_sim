import pytest

from cardsim.core.registry import get_game_entry
from cardsim.variants import DEFAULT_VARIANT, VARIANTS, get_variant


def test_every_part_of_every_variant_loads():
    for v in VARIANTS.values():
        for part in v.parts:
            assert v.load(part) is not None


def test_default_variant_and_unknown_names():
    assert get_variant(DEFAULT_VARIANT).label == "Two-handed euchre"
    with pytest.raises(KeyError):
        get_variant("nope")
    with pytest.raises(KeyError):
        get_variant(DEFAULT_VARIANT).load("nope")


def test_variant_game_is_registered():
    for v in VARIANTS.values():
        e = get_game_entry(v.game)
        assert isinstance(e.factory(e.config_cls()), v.load("game_cls"))
