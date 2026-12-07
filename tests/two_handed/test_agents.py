import numpy as np
import pytest

from cardsim.analysis.query import hand_state
from cardsim.analysis.two_handed.features import OPTION_NAMES
from cardsim.analysis.two_handed.guides import FEATURES, _suit_row
from cardsim.games.euchre import TwoHandedEuchre
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.two_handed.agents import (
    SUIT_RULE_WEIGHTS,
    HeuristicAgent,
    call_count,
    pick_suit,
    suit_features,
    suit_strength,
    suit_value,
)
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS

DIAMONDS = OPTION_NAMES.index("diamonds")


def test_call_count_known_hand():
    # Diamonds: JD JH AD QD 9D are 5 trumps (15), right bower (+2), no hearts left (+2,
    # JH counts as a diamond), clubs and spades present; the bot shows no diamond.
    st = hand_state({"hand": "JD JH AD KS", "up": "QD 9D TC AC", "opp_up": "AS KH 9S QC"})
    assert call_count(st, st.to_act, DIAMONDS) == 19
    hearts = OPTION_NAMES.index("hearts")
    # Hearts: JH right, JD left = 2 trumps (6) + right (2) + no voids; KH face up (-2).
    assert call_count(st, st.to_act, hearts) == 6


def test_count_rule_decides_call_or_pass():
    game, rng = TwoHandedEuchre(), np.random.default_rng(0)
    for seed in range(200):
        st = game.new_state(np.random.default_rng(seed))
        p = st.to_act
        lin = max(range(4), key=lambda s: (suit_value(st, p, s), -s))
        want = CALL_BASE + lin if call_count(st, p, lin) >= 11 else PASS
        assert HeuristicAgent().act(game, st, rng) == want
        best = max(range(4), key=lambda s: suit_strength(st, p, s))
        want = CALL_BASE + best if call_count(st, p, best) >= 11 else PASS
        assert HeuristicAgent(suit_rule="strength").act(game, st, rng) == want
        old = CALL_BASE + best if suit_strength(st, p, best) >= 6.0 else PASS
        agent = HeuristicAgent(call_rule="strength", suit_rule="strength")
        assert agent.act(game, st, rng) == old


def _cards(mask: int) -> list[str]:
    return [EUCHRE_SPEC.name(c) for c in range(24) if mask >> c & 1]


def test_suit_features_match_the_study_features():
    game = TwoHandedEuchre()
    for seed in range(100):
        st = game.new_state(np.random.default_rng(seed))
        p = st.to_act
        hand, up = _cards(st.hands[p]), _cards(st.up_mask(p))
        opp = _cards(st.up_mask(1 - p))
        for s, name in enumerate(SUIT_NAMES):
            want = _suit_row(hand, up, opp, name[0].upper())
            assert suit_features(st, p, s) == want
    assert list(SUIT_RULE_WEIGHTS["non_dealer"]) == FEATURES == list(SUIT_RULE_WEIGHTS["dealer"])


def test_linear_rule_known_hand_and_roles():
    # Diamonds holds both bowers, AD QD 9D; nothing else comes close.
    st = hand_state({"hand": "JD JH AD KS", "up": "QD 9D TC AC", "opp_up": "AS KH 9S QC"})
    assert pick_suit(st, st.to_act, "non_dealer") == DIAMONDS
    assert pick_suit(st, st.to_act, "non_dealer", "strength") == DIAMONDS
    # The stuck dealer uses its own weights: find a deal where the two fits disagree.
    game, rng = TwoHandedEuchre(), np.random.default_rng(0)
    for seed in range(2000):
        st = game.apply(game.new_state(np.random.default_rng(seed)), PASS)
        d = st.to_act
        if pick_suit(st, d, "dealer") != pick_suit(st, d, "non_dealer"):
            assert HeuristicAgent().act(game, st, rng) == CALL_BASE + pick_suit(st, d, "dealer")
            break
    else:
        pytest.fail("the dealer and non-dealer fits never disagree")
    with pytest.raises(ValueError, match="suit rule"):
        pick_suit(st, d, "dealer", "vibes")


def test_stuck_dealer_always_calls_and_bad_rule_rejected():
    game, rng = TwoHandedEuchre(), np.random.default_rng(0)
    st = game.apply(game.new_state(np.random.default_rng(3)), PASS)
    assert HeuristicAgent(count_threshold=99).act(game, st, rng) >= CALL_BASE
    assert HeuristicAgent().rule_name == "count>=11 in the linear suit"
    assert HeuristicAgent(suit_rule="strength").rule_name == "count>=11 in the suit_strength suit"
    with pytest.raises(ValueError):
        HeuristicAgent(call_rule="vibes")
    with pytest.raises(ValueError):
        HeuristicAgent(suit_rule="vibes")
