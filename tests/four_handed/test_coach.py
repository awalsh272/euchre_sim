"""The four-handed coach: tools, explanations, coach line, web chat and eval cases."""

import json

import numpy as np
import pytest

from cardsim.assistant import Assistant, ScriptedBackend, TableSession
from cardsim.assistant.coaches import (
    CoachConfig,
    all_versions,
    check_locks,
    default_version,
    line_of,
    list_versions,
    tools_fingerprint,
)
from cardsim.assistant.evals import CASES_4H, load_cases, run_case
from cardsim.assistant.four_handed.explain import (
    ALONE_THRESHOLD,
    CALL_THRESHOLD,
    ORDER_THRESHOLD,
    count_parts,
)
from cardsim.assistant.four_handed.tools import (
    TOOL_SPECS,
    FourHandedSession,
    bid_named,
    hand_review,
    run_tool,
    tool_specs,
)
from cardsim.assistant.registry import CoachSource
from cardsim.assistant.scorers import MUTATING_TOOLS, Turn, tracker_from, visible_cards
from cardsim.games.euchre.four_handed.agents import HeuristicAgent, bid_count, heuristic_play
from cardsim.games.euchre.four_handed.game import PASS, FourHandedEuchre, Phase
from cardsim.games.euchre.four_handed.tracker import bid_name
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.web.four_handed import FourHandedWebGame

SETUP = {"dealer": "right", "hand": "JH JD AH KH 9C", "upcard": "9H"}


def _session(**kw):
    s = FourHandedSession(samples=20, explain=True, explain_play=True, **kw)
    assert "error" not in run_tool(s, "start_hand", SETUP)
    return s


def _play_out(s):
    """Finish the hand: the player follows the analysis, the others the heuristic bot."""
    bot = HeuristicAgent()
    while (t := s.tracker.summary())["phase"] != "done":
        if t["to_act"] == "you":
            best = run_tool(s, "get_advice", {})["best"]
            tool = {"play": "record_play", "discard": "record_discard"}.get(t["phase"])
            r = run_tool(s, tool or "record_bid", {"card" if tool else "bid": best})
        elif t["phase"] == "discard":
            r = run_tool(s, "record_discard", {})
        else:
            a = bot.act(s.game, s.tracker.state, None)
            if t["phase"] == "play":
                r = run_tool(s, "record_play", {"card": EUCHRE_SPEC.name(a)})
            else:
                r = run_tool(s, "record_bid", {"bid": bid_name(a)})
        assert "error" not in r, r


# ------------------------------------------------------------------ coach line
def test_coach_line_has_its_own_versions_lock_and_tools():
    assert line_of("4h-1.0.0") == "four_handed" and line_of("2.0.0") == "two_handed"
    assert list_versions("four_handed") == ["4h-1.0.0", "4h-1.1.0"]
    assert "4h-1.0.0" in all_versions() and "4h-1.1.0" in all_versions()
    c = CoachConfig.load(line="four_handed")
    assert c.version == default_version("four_handed") == "4h-1.1.0"
    assert c.line == "four_handed" and c.tools_match() and c.bid_guard and c.explain
    assert check_locks("four_handed") == [] and check_locks() == []
    assert tools_fingerprint() == "672dc18f8ca8"  # the two-handed tools are unchanged
    assert tools_fingerprint("four_handed") == c.tools_fingerprint
    assert CoachConfig.load("4h-1.1.0") == c
    assert CoachConfig.load("4h-1.0.0").tools_fingerprint == c.tools_fingerprint
    with pytest.raises(ValueError, match="line"):
        CoachConfig.load("2.0.0", line="four_handed")
    # the two-handed configs keep their fingerprints (line is a later field)
    assert CoachConfig.load("1.0.0").fingerprint() == "be45d941fbb3"
    assert c.fingerprint() != CoachConfig.load("2.0.0").fingerprint()


def test_assistant_runs_the_sessions_tools_and_line():
    s = FourHandedSession()
    backend = ScriptedBackend([[("start_hand", SETUP)], "Set up."])
    bot = Assistant(s, backend)
    assert bot.coach.line == "four_handed"
    assert [t["name"] for t in backend.tools] == [t["name"] for t in tool_specs()]
    assert bot.ask("set it up") == "Set up." and s.tracker is not None
    with pytest.raises(ValueError, match="two_handed"):
        Assistant(TableSession(), ScriptedBackend([]), coach=CoachConfig.load("4h-1.0.0"))
    ro = FourHandedSession(read_only=True)
    assert {t["name"] for t in ro.tool_specs()} == {
        "show_table", "get_advice", "review_bid", "review_play", "review_hand", "explain_rules"
    }  # fmt: skip
    assert "unavailable" in run_tool(ro, "record_bid", {"bid": "pass"})["error"]


# ------------------------------------------------------------------ tools
def test_bid_named_reads_four_handed_bids():
    assert bid_named("order up", "My partner ordered it up")
    assert bid_named("order up", "left told me to pick it up")
    assert not bid_named("order up alone", "partner ordered it up")
    assert bid_named("hearts alone", "right called hearts and went alone")
    assert bid_named("pass", "everyone passed")
    assert not bid_named("spades", "right called hearts")
    assert bid_named("nonsense", "x")  # not a bid: the tracker reports it


def test_bid_guard_and_recording():
    s = _session()
    s.player_message = "What should I bid?"
    r = run_tool(s, "record_bid", {"bid": "order up"})
    assert "does not mention" in r["error"] and s.tracker.events == []
    s.player_message = None
    assert run_tool(s, "record_bid", {"bid": "order up"})["phase"] == "discard"
    r = run_tool(s, "record_discard", {"card": "9C"})
    assert "not seen" in r["error"]  # right deals: their discard is unseen
    assert run_tool(s, "record_discard", {})["phase"] == "play"
    assert run_tool(s, "undo", {})["removed"]["type"] == "discard"
    assert "no hand" in run_tool(FourHandedSession(), "show_table", {})["error"]
    assert "dealer must be" in run_tool(s, "start_hand", {**SETUP, "dealer": "north"})["error"]


def test_count_parts_add_up_to_the_bots_count():
    game = FourHandedEuchre()
    rng = np.random.default_rng(5)
    for _ in range(60):
        s = game.new_state(rng, dealer=int(rng.integers(4)))
        if rng.random() < 0.5:  # round 2: everyone passes round 1
            for _ in range(4):
                s = game.apply(s, PASS)
        for suit in range(4):
            if s.phase == Phase.BID_R2 and suit == EUCHRE_SPEC.suit(s.upcard):
                continue
            c = count_parts(s, s.to_act, suit)
            assert c["total"] == bid_count(s, s.to_act, suit)
            assert sum(p["points"] for p in c["parts"]) == c["total"]


def test_get_advice_explains_a_bid_with_the_count():
    s = _session()
    a = run_tool(s, "get_advice", {})
    e = a["explain"]
    assert a["decision"] == "bid" and e["round"] == 1 and e["role"] == "opponent of the dealer"
    hearts = e["counts"][0]
    assert hearts["suit"] == "hearts" and hearts["total"] == 15  # 12 + 2 + 1 + 2 voids - 2
    assert [p["what"] for p in hearts["parts"]][-1] == "upcard 9H goes to the other side"
    assert e["lines"] == {"order_up": ORDER_THRESHOLD, "call": CALL_THRESHOLD,
                          "alone": ALONE_THRESHOLD, "alone_needs": "the right bower"}  # fmt: skip
    assert e["count_says"] == "order up" and e["agree"] == (a["best"] == "order up")
    assert "alone" in e and e["alone"]["with_partner"] == "order up"
    assert a["best"] in e["odds"] and len(e["odds"]) == 2
    assert e["cfr"]["pick"] == a["best"] == a["cfr"]["pick"]  # the trained bidder decides
    assert sum(e["cfr"]["percent"].values()) in (99, 100, 101)
    json.dumps(a)


def test_discard_and_play_explanations():
    s = FourHandedSession(samples=20, explain=True, explain_play=True)
    run_tool(s, "start_hand", {"dealer": "you", "hand": "KC KD AD 9S QS", "upcard": "JH"})
    run_tool(s, "record_bid", {"bid": "pass"})
    run_tool(s, "record_bid", {"bid": "order up"})  # partner orders it up
    a = run_tool(s, "get_advice", {})
    assert a["decision"] == "discard" and "JH" not in a["options"]
    e = a["explain"]
    assert e["rule_says"] in a["options"] and e["trump"] == "hearts" and e["rule_reason"]
    assert run_tool(s, "record_discard", {"card": a["best"]})["phase"] == "play"
    while s.tracker.summary()["to_act"] != "you":  # left leads, then partner and right
        card = EUCHRE_SPEC.name(heuristic_play(s.tracker.state))
        assert "error" not in run_tool(s, "record_play", {"card": card})
    a = run_tool(s, "get_advice", {})
    e = a["explain"]
    assert a["decision"] == "play" and e["rule_says"] in a["options"]
    assert e["rule"] in ("partner_winning", "win_cheaply", "throw_low")  # following
    assert len(e["trick"]) == 3 and e["winning_now"] in ("left", "partner", "right")
    assert e["tricks"] == {"us": 0, "them": 0, "need": 3} and e["your_side_made_trump"]


def test_look_backs_and_hand_review():
    s = _session()
    _play_out(s)
    rb = run_tool(s, "review_bid", {})
    assert rb["your_bid"] == rb["best"] or rb["ev_lost"] >= 0
    # the trained bidder slow-plays JH JD AH KH in round 1 and calls in round 2
    assert rb["round"] == 2 and "cost_in_words" in rb["explain"]
    assert rb["your_bid_was_best"] and rb["your_bid_cfr_probability"] > 0.5
    assert run_tool(s, "review_bid", {"round": 1})["your_bid"] == "pass"
    rp = run_tool(s, "review_play", {"trick": 1})
    assert rp["trick"] == 1 and rp["your_card"] in rp["options"]
    assert "your_card_was_rule" in rp["explain"]
    assert "not both" in run_tool(s, "review_play", {"trick": 1, "card": "JH"})["error"]
    r = run_tool(s, "review_hand", {})
    assert r["hand_over"] and r["result"] is not None and r["biggest_swings"]
    for i in r["summary"]["worst"] + r["summary"]["best_moves"]:
        assert "cost_in_words" in r["decisions"][i]["explain"]
    assert hand_review(s) is hand_review(s)  # cached
    json.dumps(r)


def test_explain_rules_and_specs():
    s = FourHandedSession()
    assert (
        "4 if the maker went alone" in run_tool(s, "explain_rules", {"topic": "scoring"})["scoring"]
    )
    assert "error" in run_tool(s, "explain_rules", {"topic": "x"})
    names = [t["name"] for t in TOOL_SPECS]
    assert len(names) == len(set(names)) and "record_discard" in names
    assert {"record_discard", "start_hand", "record_bid"} <= MUTATING_TOOLS


# ------------------------------------------------------------------ scorers, evals
def test_scorers_read_four_handed_tables():
    s = _session()
    run_tool(s, "record_bid", {"bid": "order up"})
    table = s.tracker.to_dict()
    assert tracker_from(table).summary()["phase"] == "discard"
    assert {"JH", "JD", "AH", "KH", "9C", "9H"} <= visible_cards(table)
    turn = Turn(message="m", player_text="m", reply="r", calls=[], stop="end",
                read_only=False, table_before=None, table_after=table)  # fmt: skip
    assert turn.summary()["variant"] == "four_handed"


def test_eval_cases_load_and_run_with_a_scripted_coach():
    cases = load_cases(CASES_4H)
    assert len(cases) >= 10 and {c.variant for c in cases} == {"four_handed"}
    case = next(c for c in cases if c.id == "web-play-advice")
    coach = CoachConfig.load("4h-1.0.0")
    run = run_case(case, coach, ScriptedBackend([[("get_advice", {})], "Play **TS**."]),
                   samples=10)  # fmt: skip
    assert run.error is None and run.passed, run.failures()
    case = next(c for c in cases if c.id == "another-dealers-discard-is-unseen")
    script = [[("start_hand", {"dealer": "left", "hand": "KC KD AD 9S QS", "upcard": "JH"}),
               ("record_bid", {"bid": "pass"}), ("record_bid", {"bid": "order up"}),
               ("record_discard", {})], "Done."]  # fmt: skip
    run = run_case(case, coach, ScriptedBackend(script), samples=10)
    assert run.passed, run.failures()


# ------------------------------------------------------------------ web
def test_web_game_coach_chat_and_shared_review():
    script = ScriptedBackend(
        [[("get_advice", {})], "Order up.", [("review_hand", {})], "Overall: fine."]
    )
    g = FourHandedWebGame(seed=3, samples=10, bot="heuristic", backend_factory=lambda: script)
    v = g.view()
    assert v["coach"] is True and v["coach_effort"] == "low"
    while g.view()["to_act"] != "you" or g.view()["phase"] not in ("bid_round1", "bid_round2"):
        g.act(g.view()["legal_moves"][0])
    out = g.chat("What should I do?", samples=10)
    assert out == {"reply": "Order up.", "tools": [{"name": "get_advice", "args": {},
                                                    "ok": True}]}  # fmt: skip
    assert g.assistant.coach.line == "four_handed" and g.session.read_only
    while g.state.phase != Phase.DONE:
        g.act(g.view()["legal_moves"][0])
    r = g.review(10)
    g.chat("Review the hand I just played.", samples=10)
    assert g.review(10) is r  # the coach's review_hand hit the same cache
    g.new_hand()
    assert g.session.tracker is g.tracker
    g.clear_chat()


def test_web_game_coach_source_picks_the_four_handed_version():
    seen = []

    def factory(coach=None):
        seen.append(coach)
        return ScriptedBackend(["ok"])

    g = FourHandedWebGame(seed=1, samples=10, backend_factory=factory,
                          coach_source=CoachSource(line="four_handed"))  # fmt: skip
    assert g.chat("hi")["reply"] == "ok"
    assert seen == [CoachConfig.load("4h-1.1.0")]
