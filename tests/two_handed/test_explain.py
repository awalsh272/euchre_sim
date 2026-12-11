import random

import pytest

from cardsim.assistant import Assistant, ScriptedBackend, TableSession, run_tool
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.two_handed.explain import (
    COUNT_BANDS,
    cost_in_words,
    count_parts,
    explain_bid,
    odds_in_words,
)
from cardsim.games.euchre.rules import SUIT_NAMES
from cardsim.games.euchre.two_handed.agents import call_count, pick_suit
from cardsim.games.euchre.two_handed.tracker import TableTracker

SETUP = {"seat": 0, "dealer": 1, "hand": "JH JD AH 9C", "up": "KH QS TD AC",
         "opp_up": "AS KS 9H JC"}  # fmt: skip
DECK = [r + s for s in "CDHS" for r in "9TJQKA"]


def _random_tracker(rng, seat=0, dealer=1):
    cards = rng.sample(DECK, 12)
    return TableTracker.new(seat, dealer, " ".join(cards[:4]), " ".join(cards[4:8]),
                            " ".join(cards[8:12]))  # fmt: skip


def _analysis(best, ranked, p_make=0.75, p_euchred=0.25, dealer_euchred=0.3):
    opts = {o: {"ev": 0.0, "ev_se": 0.05, "p_make": p_make, "p_march": 0.0,
                "p_euchred": p_euchred, "caller_tricks": 7.5} for o in ranked}  # fmt: skip
    if "pass" in opts:
        opts["pass"]["p_euchred"] = dealer_euchred
    return {"decision": "bid", "best": best, "ranked": ranked, "options": opts}


def test_odds_and_cost_in_words():
    assert odds_in_words(0.75) == "about 3 times in 4"
    assert odds_in_words(0.67) == "about 2 times in 3"
    assert odds_in_words(0.5) == "about half the time"
    assert odds_in_words(0.0333) == "about 1 time in 30"
    assert odds_in_words(0.9667) == "about 29 times in 30"
    assert odds_in_words(0.999) == "almost always" and odds_in_words(0.0) == "almost never"
    assert cost_in_words(0.01) == "next to nothing"
    assert cost_in_words(0.1) == "about 1 point every 10 hands like this"
    assert cost_in_words(1.6) == "about 2 points a hand"
    assert cost_in_words(0.675) == "about 2 points every 3 hands like this"
    assert cost_in_words(0.5) == "about 1 point every 2 hands like this"


def test_count_parts_add_up_to_the_agents_count():
    rng = random.Random(0)
    for _ in range(200):
        t = _random_tracker(rng)
        for trump in range(4):
            d = count_parts(t.state, t.seat, trump)
            assert d["count"] == call_count(t.state, t.seat, trump)
            assert sum(int(p.rsplit(": ", 1)[1]) for p in d["parts"]) == d["count"]


def test_count_parts_spell_out_the_setup_hand():
    t = TableTracker.new(**SETUP)
    hearts = count_parts(t.state, 0, SUIT_NAMES.index("hearts"))
    assert hearts["count"] == 12
    assert hearts["parts"] == ["4 trumps (JD JH KH AH): +12", "right bower (JH): +2",
                               "opponent's face-up trump (9H): -2"]  # fmt: skip
    facts = [lo["fact"] for lo in hearts["left_out"]]
    assert facts == ["1 off-suit ace (AC)", "the left bower (JD)", "the ace of trump (AH)"]
    clubs = count_parts(t.state, 0, SUIT_NAMES.index("clubs"))
    assert any("bower face up (JC)" in lo["fact"] for lo in clubs["left_out"])


def test_explain_bid_agreement_and_reasons():
    t = TableTracker.new(**SETUP)  # non-dealer; hearts counts 12, diamonds 11
    e = explain_bid(t, _analysis("hearts", ["hearts", "diamonds", "pass", "clubs", "spades"]))
    assert e["count_says"] == "hearts" and e["agree"] and "beyond_the_count" not in e
    assert "count_tie" not in e
    assert e["hands_like_this"]["count"] == 12 and e["hands_like_this"]["verdict"] == "call"
    assert e["odds"]["make_in_words"] == "about 3 times in 4"
    assert e["pass"]["in_words"] == "about 3 times in 10"
    assert e["call_needs"]["p_make"] == pytest.approx(0.633, abs=1e-3)
    # The analysis picks another suit: the reasons compare the two suits.
    e = explain_bid(t, _analysis("diamonds", ["diamonds", "hearts", "pass", "clubs", "spades"]))
    assert not e["agree"] and e["beyond_the_count"]
    assert any("points to diamonds" in r for r in e["beyond_the_count"])
    assert not any("close zone" in r for r in e["beyond_the_count"])
    assert any("nearly level" in r for r in e["beyond_the_count"])  # 3.22 against 3.17
    # The analysis passes where the count calls: the aces argue for passing too.
    e = explain_bid(t, _analysis("pass", ["pass", "hearts", "diamonds", "clubs", "spades"]))
    assert not e["agree"] and e["odds"]["call"] == "hearts"
    assert any("after a pass too" in r for r in e["beyond_the_count"])


def test_explain_bid_for_the_stuck_dealer_has_no_pass():
    t2 = TableTracker.new(1, 1, "9S TS QD KC", "JS AD 9H QC", "JC AS KD TH")
    t2.bid("pass")
    e = explain_bid(t2, _analysis("spades", ["spades", "diamonds", "clubs", "hearts"]))
    assert "pass" not in e and "call_needs" not in e and "hands_like_this" not in e
    assert "must call" in e["count_rule"] and "suit value picks the suit" in e["count_rule"]
    # Clubs and spades both count 7; the dealer's suit value breaks it (1.72 vs 1.69).
    assert e["count_suit"] == "clubs" and "count_tie" not in e and "suit_choice" not in e
    assert [d["suit"] for d in e["suits"]][:2] == ["clubs", "spades"]
    assert any("nearly level" in r for r in e["beyond_the_count"])


def test_explain_bid_names_the_bots_suit_and_why():
    rng = random.Random(1)
    seen = 0
    for _ in range(300):
        t = _random_tracker(rng)
        e = explain_bid(t, _analysis("pass", ["pass", "clubs", "diamonds", "hearts", "spades"]))
        pick = SUIT_NAMES[pick_suit(t.state, t.seat, "non_dealer")]
        assert e["count_suit"] == e["suits"][0]["suit"] == pick
        assert "highest suit value" in e["suit_rule"]
        values = [d["value"] for d in e["suits"][1:]]
        assert values == sorted(values, reverse=True) and e["suits"][0]["value"] >= values[0]
        if "suit_choice" in e:
            seen += 1
            most = max(e["suits"], key=lambda d: d["count"])
            assert e["suit_choice"].startswith(f"{most['suit']} has the higher count")
            assert f"so the bots pick {pick}" in e["suit_choice"]
    assert seen


def test_count_bands_cover_the_findings_table():
    assert COUNT_BANDS[11] == (0.55, 1244, "close") and COUNT_BANDS[12][2] == "call"


def test_tools_add_explain_only_when_asked():
    plain = TableSession(samples=8)
    run_tool(plain, "start_hand", SETUP)
    assert "explain" not in run_tool(plain, "get_advice", {})
    s = TableSession(samples=8, explain=True)
    run_tool(s, "start_hand", SETUP)
    a = run_tool(s, "get_advice", {})
    assert a["explain"]["analysis_says"] == a["best"]
    run_tool(s, "record_bid", {"bid": "hearts"})
    r = run_tool(s, "review_bid", {"samples": 8})
    assert r["explain"]["cost_in_words"] == cost_in_words(r["ev_lost"])
    assert "explain" not in run_tool(s, "get_advice", {"samples": 8})  # card play: none yet


def test_coach_version_sets_explain():
    for version, want in (("1.1.0", False), ("1.2.0", True)):
        session = TableSession()
        Assistant(session, ScriptedBackend(["ok"]), coach=CoachConfig.load(version))
        assert session.explain is want
