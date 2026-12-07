import pytest

from cardsim.core.cards import mask_of
from cardsim.games.euchre.rules import EUCHRE_SPEC as S
from cardsim.games.euchre.rules import legal_follow_mask, trump_tables
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig

HEARTS, DIAMONDS = 2, 1


def c(name):
    return S.parse(name)


def test_bowers_rank_above_ace():
    t = trump_tables(HEARTS)
    assert t.right_bower == c("JH")
    assert t.left_bower == c("JD")
    assert t.strength[c("JH")] > t.strength[c("JD")] > t.strength[c("AH")]
    assert t.eff_suit[c("JD")] == HEARTS
    assert popcount_suit(t, HEARTS) == 7
    assert popcount_suit(t, DIAMONDS) == 5


def popcount_suit(t, s):
    return t.suit_masks[s].bit_count()


def test_trick_winner():
    t = trump_tables(HEARTS)
    assert t.beats(c("AS"), c("9H"))  # trump beats off-suit
    assert not t.beats(c("AS"), c("KC"))  # off-suit does not win
    assert t.beats(c("AH"), c("JD"))  # left bower beats trump ace
    assert not t.beats(c("JH"), c("JD"))
    assert t.beats(c("AD"), c("JD"))  # left bower is trump, so it trumps a diamond lead
    assert t.beats(c("KS"), c("AS"))


def test_left_bower_follows_trump_not_its_suit():
    t = trump_tables(HEARTS)
    avail = mask_of([c("JD"), c("AD"), c("9C")])
    # diamonds led: JD is trump so only AD is a legal follow
    assert legal_follow_mask(avail, c("KD"), t) == mask_of([c("AD")])
    # hearts led: JD must be played
    assert legal_follow_mask(avail, c("9H"), t) == mask_of([c("JD")])
    # spades led: void, anything goes
    assert legal_follow_mask(avail, c("9S"), t) == avail


@pytest.mark.parametrize(
    ("tricks", "expected"), [(0, (0, 2)), (6, (0, 2)), (7, (1, 0)), (11, (1, 0)), (12, (2, 0))]
)
def test_standard_scoring(tricks, expected):
    assert TwoHandedEuchreConfig().score(tricks) == expected


def test_per_trick_scoring():
    cfg = TwoHandedEuchreConfig(scoring="per_trick")
    assert cfg.score(8) == (8, 4)
    assert cfg.score(6) == (0, 12)


def test_config_validation():
    with pytest.raises(ValueError):
        TwoHandedEuchreConfig(first_lead="nobody")
