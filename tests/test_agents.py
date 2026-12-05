import numpy as np
import pytest

from cardsim.analysis.features import OPTION_NAMES
from cardsim.analysis.query import hand_state
from cardsim.games.euchre import TwoHandedEuchre
from cardsim.games.euchre.agents import HeuristicAgent, call_count, suit_strength
from cardsim.games.euchre.two_handed import CALL_BASE, PASS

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
        best = max(range(4), key=lambda s: suit_strength(st, p, s))
        want = CALL_BASE + best if call_count(st, p, best) >= 11 else PASS
        assert HeuristicAgent().act(game, st, rng) == want
        old = CALL_BASE + best if suit_strength(st, p, best) >= 6.0 else PASS
        assert HeuristicAgent(call_rule="strength").act(game, st, rng) == old


def test_stuck_dealer_always_calls_and_bad_rule_rejected():
    game, rng = TwoHandedEuchre(), np.random.default_rng(0)
    st = game.apply(game.new_state(np.random.default_rng(3)), PASS)
    assert HeuristicAgent(count_threshold=99).act(game, st, rng) >= CALL_BASE
    assert HeuristicAgent().rule_name == "count>=11 in the suit_strength suit"
    with pytest.raises(ValueError):
        HeuristicAgent(call_rule="vibes")
