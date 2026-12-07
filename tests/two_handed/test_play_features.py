from math import comb

import numpy as np
import pytest

from cardsim.analysis.two_handed.play_features import (
    candidate_features,
    card_class,
    card_source,
    decision_features,
    opponent_trump_odds,
)
from cardsim.games.euchre import TwoHandedEuchre
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.games.euchre.two_handed.game import CALL_BASE


def cards(s: str) -> list[int]:
    return [EUCHRE_SPEC.parse(c) for c in s.split()]


@pytest.fixture
def game() -> TwoHandedEuchre:
    return TwoHandedEuchre()


@pytest.fixture
def hearts(game):
    # seat 1 (non-dealer) holds the right bower in hand and calls hearts
    st = game.state_from_cards(
        0,
        (cards("9C TC QC KC"), cards("JH AH 9S TS")),
        (cards("AC JC 9D TD"), cards("KH QS KS AS")),
        (cards("JD QD KD AD"), cards("9H TH QH JS")),
    )
    return game.apply(st, CALL_BASE + 2)


def test_sources_and_classes(hearts):
    p = 1
    assert card_source(hearts, p, cards("JH")[0]) == "hand"
    assert card_source(hearts, p, cards("KH")[0]) == "covered"
    with pytest.raises(ValueError):
        card_source(hearts, p, cards("AC")[0])
    assert card_class(hearts, p, cards("JH")[0]) == "trump_boss"
    # left bower JD is out (seat 0's face-down card), so AH is not boss
    assert card_class(hearts, p, cards("AH")[0]) == "trump"
    assert card_class(hearts, p, cards("AS")[0]) == "off_boss"
    assert card_class(hearts, p, cards("9S")[0]) == "off_low"


def test_decision_features(hearts):
    f = decision_features(hearts)
    assert f["trick"] == 1 and f["leading"] == 1 and f["role"] == "caller"
    assert f["my_trumps"] == 3 and f["my_trumps_hand"] == 2 and f["my_trumps_up"] == 1
    assert f["my_boss_trumps"] == 1  # JH only: JD is outstanding
    assert f["need"] == 7 and f["my_covered"] == 4 and f["opp_up_trumps"] == 0
    # unseen to seat 1: seat 0's hand (4) + all 8 face-down cards
    assert f["unseen"] == 12
    assert f["unseen_trumps"] == 4  # JD, 9H, TH, QH


def test_opponent_odds_and_shown_out(game, hearts):
    o = opponent_trump_odds(hearts, 1)
    assert o["p_opp_trump"] == pytest.approx(1 - comb(8, 4) / comb(12, 4))
    assert o["exp_opp_trumps"] == pytest.approx(4 * 4 / 12)
    assert (o["opp_allowed"], o["opp_allowed_trumps"]) == (12, 4)
    # seat 1 leads JH; seat 0 has no trump in hand or up, so plays off and shows out
    s = game.apply(hearts, cards("JH")[0])
    s = game.apply(s, game.legal_actions(s)[0])
    assert s.shown_out[0] >> 2 & 1
    assert opponent_trump_odds(s, 1)["p_opp_trump"] == 0.0


def test_candidate_features_follow(game, hearts):
    s = game.apply(hearts, cards("AS")[0])  # seat 1 leads the AS
    legal = game.legal_actions(s)
    feats = {EUCHRE_SPEC.name(c): candidate_features(s, 0, c) for c in legal}
    assert all(f["wins"] == 0 for f in feats.values())  # seat 0 has no spade or trump
    rng = np.random.default_rng(0)
    assert decision_features(game.determinize(s, 0, rng), 0)["led"] == "AS"
