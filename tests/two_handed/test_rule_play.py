import numpy as np
import pytest

from cardsim.games.euchre import TwoHandedEuchre
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables
from cardsim.games.euchre.two_handed.agents import (
    DEFAULT_PLAY_RULES,
    HeuristicAgent,
    PlayView,
    RulePlayAgent,
    rule_caller_leads_trump,
    rule_lead_off_suit,
    rule_pull_trump,
)
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS

HEARTS = CALL_BASE + 2


def cards(s: str) -> list[int]:
    return [EUCHRE_SPEC.parse(c) for c in s.split()]


def name(card: int) -> str:
    return EUCHRE_SPEC.name(card)


@pytest.fixture
def game() -> TwoHandedEuchre:
    return TwoHandedEuchre()


def deal(game, seat1_hand: str, seat0_down: str, *, dealer_calls: bool = False):
    """Seat 0 deals; seat 1 (non-dealer) leads first. Hearts is called."""
    st = game.state_from_cards(
        0,
        (cards("JC QC TD QS"), cards(seat1_hand)),
        (cards("AC KD TS 9D"), cards("KH QD KS TC")),
        (cards(seat0_down), cards("9H TH QH JS")),
    )
    if dealer_calls:
        st = game.apply(st, PASS)
    return game.apply(st, HEARTS)


def view(game, st, source="covered") -> PlayView:
    from cardsim.games.euchre.two_handed.agents import SOURCE_ORDERS

    return PlayView(st, st.to_act, tuple(game.legal_actions(st)), SOURCE_ORDERS[source])


def test_caller_leads_trump_with_the_top_trump(game):
    st = deal(game, "JH AH 9C 9S", "KC JD AD AS")
    v = view(game, st)
    assert st.caller == 1 and st.to_act == 1
    # JH is the only boss trump (the left bower JD is unseen), so no pull_trump
    assert rule_pull_trump(v) is None
    assert name(rule_caller_leads_trump(v)) == "JH"
    card, rule = RulePlayAgent().choose(st, game.legal_actions(st))
    assert (name(card), rule) == ("JH", "caller_leads_trump")


def test_pull_trump_applies_to_a_defender_with_two_bosses(game):
    st = deal(game, "JH JD 9C 9S", "KC AH AD AS", dealer_calls=True)
    v = view(game, st)
    assert st.caller == 0 and st.to_act == 1
    assert rule_caller_leads_trump(v) is None
    assert name(rule_pull_trump(v)) == "JH"


def test_lead_off_suit_avoids_the_opponents_higher_face_up_cards(game):
    st = deal(game, "JH AH 9C 9S", "KC JD AD AS")
    v = view(game, st)
    # opponent shows AC, KD, TS, 9D: only KS has no higher face-up card against it
    assert name(rule_lead_off_suit(v)) == "KS"
    agent = RulePlayAgent(rules=("lead_off_suit",))
    assert name(agent.choose(st, game.legal_actions(st))[0]) == "KS"


def test_source_breaks_ties(game):
    st = deal(game, "JH AH 9C 9S", "KC JD AD AS")
    v = view(game, st, source="hand")
    # every off-suit card runs into a higher face-up card except KS; with hand first,
    # KS is still the only safe one
    assert name(rule_lead_off_suit(v)) == "KS"
    assert v.source_rank(EUCHRE_SPEC.parse("9C")) == 0
    assert view(game, st).source_rank(EUCHRE_SPEC.parse("KS")) == 0


def test_no_rules_plays_like_the_heuristic(game):
    agent, heur = RulePlayAgent(rules=()), HeuristicAgent()
    rng = np.random.default_rng(0)
    for seed in range(30):
        st = game.new_state(np.random.default_rng(seed))
        while st.trump < 0 and not game.is_terminal(st):
            st = game.apply(st, heur.act(game, st, rng))
        while not game.is_terminal(st):
            legal = game.legal_actions(st)
            a, b = agent.choose(st, legal)[0], heur._play(st, legal)
            # same card, or an equal-strength card the source tie-break preferred
            t = trump_tables(st.trump)
            assert a == b or t.strength[a] == t.strength[b]
            st = game.apply(st, b)


def test_rule_agent_plays_full_hands_legally(game):
    rng = np.random.default_rng(1)
    for seed in range(50):
        st = game.new_state(np.random.default_rng(seed))
        agents = [RulePlayAgent(), HeuristicAgent()]
        if seed % 2:
            agents.reverse()
        while not game.is_terminal(st):
            st = game.apply(st, agents[st.to_act].act(game, st, rng))


def test_bad_arguments():
    assert DEFAULT_PLAY_RULES == ("pull_trump", "caller_leads_trump", "lead_off_suit")
    with pytest.raises(ValueError):
        RulePlayAgent(rules=("nope",))
    with pytest.raises(ValueError):
        RulePlayAgent(source="table")


def test_web_rules_bot_plays_a_hand():
    from cardsim.web.two_handed import WebGame

    g = WebGame(seed=3, bot="rules")
    assert isinstance(g.bot, RulePlayAgent) and g.view()["bot"] == "rules"
    while g.result is None:
        g.act(g.view()["legal_moves"][0])
