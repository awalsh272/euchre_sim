import random
from math import comb

import numpy as np
import pytest

from cardsim.analysis.two_handed.play_features import (
    TRUMP_WEIGHTS,
    opponent_bid,
    opponent_trump_odds,
    weighted_trump_odds,
)
from cardsim.assistant import Assistant, ScriptedBackend, TableSession, run_tool
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.two_handed.explain import cost_in_words
from cardsim.assistant.two_handed.explain_play import (
    GUIDE_RULES,
    card_facts,
    contrast_cards,
    equal_cards,
    explain_play,
    guide_pick,
    read_opponent,
)
from cardsim.games.euchre import TwoHandedEuchre
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, RulePlayAgent
from cardsim.games.euchre.two_handed.tracker import TableTracker, parse_card

SETUP = {"seat": 0, "dealer": 1, "hand": "JH JD AH 9C", "up": "KH QS TD AC",
         "opp_up": "AS KS 9H JC"}  # fmt: skip


def _hearts():
    t = TableTracker.new(**SETUP)
    t.bid("hearts")
    return t


def _analysis(best, ranked, ev=None, se=0.05, p_make=0.8):
    ev = ev or {c: 1.0 - 0.1 * i for i, c in enumerate(ranked)}
    opts = {c: {"ev": ev[c], "ev_se": se, "p_make": p_make, "p_march": 0.0,
                "p_euchred": 1 - p_make, "caller_tricks": 8.0} for c in ranked}  # fmt: skip
    return {"decision": "play", "best": best, "ranked": ranked, "options": opts}


def test_weighted_odds_match_the_uniform_model_and_the_guide_table():
    # w = 1 is the uniform model.
    for hand, allowed, trumps in ((4, 12, 1), (4, 12, 3), (2, 6, 1), (1, 4, 1), (4, 8, 2)):
        p, _ = weighted_trump_odds(hand, allowed, trumps, 1.0)

        assert p == pytest.approx(1 - comb(allowed - trumps, hand) / comb(allowed, hand))
    # The play guide's table (docs/play_guide.md, "Reading the opponent").
    called, never = TRUMP_WEIGHTS["called"], TRUMP_WEIGHTS["never bid"]
    assert weighted_trump_odds(4, 12, 1, called)[0] == pytest.approx(0.58, abs=0.01)
    assert weighted_trump_odds(4, 12, 2, called)[0] == pytest.approx(0.83, abs=0.01)
    assert weighted_trump_odds(4, 8, 2, called)[0] == pytest.approx(0.94, abs=0.01)
    assert weighted_trump_odds(4, 12, 1, never)[0] == pytest.approx(0.30, abs=0.01)
    assert weighted_trump_odds(4, 12, 0, called) == (0.0, 0.0)
    assert weighted_trump_odds(0, 12, 3, called) == (0.0, 0.0)


def test_opponent_bid_covers_the_four_cases():
    t = _hearts()  # seat 0, non-dealer, called
    assert opponent_bid(t.state, 0) == "never bid" and opponent_bid(t.state, 1) == "called"
    t = TableTracker.new(**SETUP)
    t.bid("pass")
    t.bid("clubs")  # the dealer is stuck
    assert opponent_bid(t.state, 0) == "stuck" and opponent_bid(t.state, 1) == "passed"


def test_read_opponent_corrects_the_uniform_odds_for_the_bid():
    t = _hearts()
    r = read_opponent(t.state, 0)
    u = opponent_trump_odds(t.state, 0)
    assert r["their_bid"] == "never bid" and r["face_up_trumps"] == ["9H"]
    assert r["uniform"] == pytest.approx(u["p_opp_trump"], abs=1e-3)
    assert r["p_trump_in_hand"] < r["uniform"]  # never bid: read the odds as slightly high
    assert r["in_words"] and "slightly high" in r["habit"]


def test_card_facts_and_equal_cards():
    t = _hearts()
    s = t.state
    legal = [parse_card(c) for c in ("JH", "JD", "AH", "9C", "KH", "QS", "TD", "AC")]
    f = card_facts(s, legal)
    assert f["AC"] == [
        "off-suit (clubs)",
        "a boss: no card left outside your own beats it",
        "from a covered stack: playing it turns up the card under it",
    ]
    assert "leads into a higher face-up card of the opponent's" in f["QS"]
    assert "KS AS face up" in f["QS"][1]
    assert f["JH"][:2] == ["trump", "a boss: no card left outside your own beats it"]
    # JH JD AH KH are all yours, so nothing you cannot see ranks between them.
    assert equal_cards(s, parse_card("JH"), parse_card("KH"))
    assert not equal_cards(s, parse_card("JH"), parse_card("AC"))
    assert not equal_cards(s, parse_card("TD"), parse_card("QS"))
    assert contrast_cards(f, "AC", "QS")[0] == "AC: off-suit (clubs)"


def test_following_facts_name_the_cheapest_winner():
    t = _hearts()
    t.play("9C")  # you lead; the opponent wins with JC from stack 3
    t.play("JC")
    t.reveal(1, 3, "9D")  # the card under JC turns up
    t.play("9D")  # and the opponent leads it
    s = t.state
    legal = [parse_card(c) for c in t.summary()["legal_moves"]]
    f = card_facts(s, legal)
    assert list(f) == ["TD"] and f["TD"][-1] == "wins the trick, your cheapest winner"
    card, rule = guide_pick(s, legal)
    assert rule == "follow_win_cheaply" and card == parse_card("TD")


def test_guide_pick_matches_the_rule_bot_on_random_hands():
    game = TwoHandedEuchre()
    rng = np.random.default_rng(0)
    bot, bidder = RulePlayAgent(), HeuristicAgent()
    seen = set()
    for _ in range(30):
        s = game.new_state(rng)
        while not game.is_terminal(s):
            legal = game.legal_actions(s)
            if s.trump < 0:
                a = bidder.act(game, s, rng)
            else:
                a, rule = bot.choose(s, legal)
                card, name = guide_pick(s, legal)
                assert card == a and name in GUIDE_RULES
                if rule != "fallback":
                    assert name == rule
                seen.add(name)
            s = game.apply(s, a)
    assert {"lead_off_suit", "follow_win_cheaply", "throw_lowest", "trump_in"} <= seen


def test_explain_play_agreement_equal_cards_and_disagreement():
    t = _hearts()
    ranked = ["JH", "JD", "AH", "KH", "AC", "TD", "QS", "9C"]
    e = explain_play(t, _analysis("JH", ranked))
    assert e["you_lead"] and e["agree"] and e["guide"]["rule"] == "pull_trump"
    assert "beyond_the_guide" not in e and "equal_cards" not in e
    assert e["tricks"] == {"caller": "you", "you_have": 0, "opponent_has": 0,
                           "caller_needs": 7, "defender_needs": 6}  # fmt: skip
    assert list(e["cards"]) == ranked and e["opponent"]["their_bid"] == "never bid"
    # An equal card counts as agreeing.
    e = explain_play(t, _analysis("JD", ["JD", *[c for c in ranked if c != "JD"]]))
    assert e["agree"] and "JH and JD are equal" in e["equal_cards"]
    # A different card: how the two differ, and what the guide's card costs.
    order = ["AC", *[c for c in ranked if c != "AC"]]
    e = explain_play(t, _analysis("AC", order, se=0.01))
    assert not e["agree"] and e["guide"]["says"] == "JH"
    assert "AC: off-suit (clubs)" in e["beyond_the_guide"]
    assert "JH: trump" in e["beyond_the_guide"]
    assert e["guide_costs"] == cost_in_words(0.1) and "half of all leads" in e["how_often"]
    e = explain_play(t, _analysis("AC", order, se=0.2))
    assert e["guide_costs"].endswith("within the analysis's margin of error")


def test_tools_add_play_explain_only_when_asked():
    s = TableSession(samples=8, explain=True)
    run_tool(s, "start_hand", SETUP)
    run_tool(s, "record_bid", {"bid": "hearts"})
    assert "explain" not in run_tool(s, "get_advice", {})  # 1.2.0: bids only
    s.explain_play = True
    a = run_tool(s, "get_advice", {})
    assert a["explain"]["analysis_says"] == a["best"]
    run_tool(s, "record_play", {"card": "9C"})
    r = run_tool(s, "review_play", {})
    e = r["explain"]
    assert e["cost_in_words"] == cost_in_words(r["ev_lost"])
    assert e["your_card_was_guide"] is False and e["your_card_facts"] == e["cards"]["9C"]
    if not r["your_play_was_best"]:
        assert e["your_card_vs_best"][0].startswith("9C: ")
    # Play explanations alone leave bids as they were.
    b = TableSession(samples=8, explain_play=True)
    run_tool(b, "start_hand", SETUP)
    assert "explain" not in run_tool(b, "get_advice", {})


def test_coach_version_sets_explain_play():
    for version, want in (("1.2.0", False), ("1.3.0", True)):
        session = TableSession()
        Assistant(session, ScriptedBackend(["ok"]), coach=CoachConfig.load(version))
        assert session.explain_play is want and session.explain


def test_random_positions_explain_without_errors():
    rng = random.Random(1)
    deck = [r + s for s in "CDHS" for r in "9TJQKA"]
    for _ in range(20):
        c = rng.sample(deck, 12)
        t = TableTracker.new(0, 1, " ".join(c[:4]), " ".join(c[4:8]), " ".join(c[8:12]))
        t.bid(rng.choice(["clubs", "diamonds", "hearts", "spades"]))
        legal = t.summary()["legal_moves"]
        e = explain_play(t, _analysis(legal[0], legal))
        assert e["guide"]["says"] in legal and set(e["cards"]) == set(legal)
