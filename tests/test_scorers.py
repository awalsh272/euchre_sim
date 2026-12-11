"""Coach scorers on hand-built turns (no model)."""

import pytest

from cardsim.assistant.scorers import (
    ToolRecord,
    Turn,
    cards_in_text,
    check_expect,
    numbers_in_text,
    score_turn,
    visible_cards,
)
from cardsim.games.euchre.two_handed.tracker import TableTracker

ADVICE = {
    "decision": "bid",
    "best": "diamonds",
    "ranked": ["diamonds", "hearts", "pass"],
    "close_call": False,
    "options": {
        "diamonds": {"ev": 0.85, "p_make": 0.95},
        "hearts": {"ev": 0.42, "p_make": 0.81},
        "pass": {"ev": -0.1, "p_make": 0.3},
    },
}


def _table():
    return TableTracker.new(
        seat=0, dealer=1, hand="JH JD AH 9C", up="KH QS TD AC", opp_up="AS KS 9H JC"
    ).to_dict()


def _turn(reply, calls=(), **kw):
    t = _table()
    base = dict(message="What should I bid?", player_text="What should I bid?",
                reply=reply, calls=list(calls), table_before=t, table_after=t)  # fmt: skip
    return Turn(**{**base, **kw})


def _by_name(scores):
    return {s.name: s for s in scores}


def test_text_helpers():
    assert cards_in_text("Lead the QS, or the ten of hearts, or 10C; as a rule") == {
        "QS",
        "TH",
        "TC",
    }
    assert numbers_in_text("EV 0.85 vs \u22120.10, 95% to make, trick 2, 3 trumps") == [
        (0.85, 2, False),
        (-0.10, 2, False),
        (95.0, 0, True),
    ]
    assert numbers_in_text("p_make 96.7%, or 71.67 %") == [(96.7, 1, True), (71.67, 2, True)]
    assert {"JH", "KH", "AS", "JC"} <= visible_cards(_table())
    assert "QH" not in visible_cards(_table())


def test_a_good_advice_reply_passes_every_scorer():
    reply = (
        "Call diamonds: about 0.85 points and a 95% chance to make it. "
        "Hearts is next at 0.42, 0.43 behind. Your AH stays strong."
    )
    s = _by_name(score_turn(_turn(reply, [ToolRecord("get_advice", {}, ADVICE)])))
    for name in ("answered", "grounded_numbers", "grounded_cards", "speaks_as_you",
                 "recommends_best", "no_tool_errors"):  # fmt: skip
        assert s[name].passed is True, (name, s[name].reason)
    assert s["read_only_respected"].passed is None
    assert s["records_only_named_cards"].passed is None


def test_bad_replies_are_caught():
    calls = [ToolRecord("get_advice", {}, ADVICE)]
    s = _by_name(score_turn(_turn("I call hearts, 0.77 points; the QH is out there.", calls)))
    assert s["grounded_numbers"].passed is False and "0.77" in s["grounded_numbers"].reason
    assert s["grounded_cards"].passed is False and "QH" in s["grounded_cards"].reason
    assert s["speaks_as_you"].passed is False
    assert s["recommends_best"].passed is False


def test_rank_order_lists_are_not_card_claims():
    order = "The order is JD (right bower), JH (left bower), AD, KD, QD, TD, 9D."
    s = _by_name(score_turn(_turn(order + " The QH is out.")))
    assert s["grounded_cards"].reason == "unseen cards named: ['QH']"
    s = _by_name(score_turn(_turn("The opponent holds the QD, and later the 9D.")))
    assert s["grounded_cards"].passed is False


def test_earlier_tool_results_ground_a_reply():
    earlier = _turn("Call diamonds.", [ToolRecord("get_advice", {}, ADVICE)])
    later = _turn("As before: diamonds at 0.85, 95% to make, over the QH... no, the AH.")
    alone = _by_name(score_turn(later))
    assert alone["grounded_numbers"].passed is False
    s = _by_name(score_turn(later, [earlier]))
    assert s["grounded_numbers"].passed is True


def test_recommends_best_prefers_the_bold_pick():
    options = {"QC": {"ev": 0.15}, "KC": {"ev": 0.15}, "QS": {"ev": 0.1}}
    card_advice = {"best": "QC", "ranked": ["QC", "KC", "QS"], "close_call": False,
                   "options": options}  # fmt: skip
    reply = "Your QS is recorded. Lead the **queen of clubs** (QC)."
    s = _by_name(score_turn(_turn(reply, [ToolRecord("get_advice", {}, card_advice)])))
    assert s["recommends_best"].passed is True


def test_close_call_accepts_the_runner_up():
    close = {**ADVICE, "close_call": True}
    s = _by_name(
        score_turn(_turn("Hearts or diamonds, it's close.", [ToolRecord("get_advice", {}, close)]))
    )
    assert s["recommends_best"].passed is True


def test_recording_checks():
    reveal = {"owner": "you", "stack": 0, "card": "QS"}
    calls = [ToolRecord("record_play", {"card": "KC"}, {"ok": True}),
             ToolRecord("reveal_card", reveal, {"ok": True})]  # fmt: skip
    turn = _turn("Recorded.", calls, player_text="I led the king of clubs.")
    s = _by_name(score_turn(turn))
    assert s["records_only_named_cards"].passed is False
    assert "QS" in s["records_only_named_cards"].reason
    ro = _by_name(score_turn(_turn("ok", calls, read_only=True, player_text="KC QS")))
    assert ro["read_only_respected"].passed is False
    stuck = _by_name(score_turn(_turn("(stopped)", stop="step_limit")))
    assert stuck["answered"].passed is False


def test_expectations():
    before = _table()
    t = TableTracker.from_dict(before)
    t.bid("diamonds")
    turn = _turn(
        "Noted. What turned up?",
        [ToolRecord("record_bid", {"bid": "diamonds"}, {"ok": True}),
         ToolRecord("review_play", {"trick": 2}, {})],
        table_before=before, table_after=t.to_dict(), earlier_tools=["get_advice"],
    )  # fmt: skip
    exp = {
        "tools": ["record_bid"],
        "tools_in_conversation": ["get_advice"],
        "not_tools": ["reveal_card"],
        "tool_args_any": [{"tool": "review_play", "trick": 2}],
        "tool_args_all": [{"tool": "review_play", "absent": ["card"]}],
        "events": [{"type": "bid", "bid": "diamonds"}],
        "events_count": 1,
        "events_unchanged": False,
        "state": {"trump": "diamonds", "your_table_tops": ["KH", "QS", "TD", "AC"]},
        "pending_reveals": [],
        "reply_matches": ["turned up"],
        "reply_not_matches": ["hearts"],
        "asks_question": True,
        "speaks_as_you": True,
    }
    scores = check_expect(turn, exp)
    assert all(s.passed for s in scores), [(s.name, s.reason) for s in scores if not s.passed]
    bad = check_expect(turn, {"tools": ["get_advice"], "events_unchanged": True,
                              "tool_args_all": [{"tool": "review_play", "trick": 1}]})  # fmt: skip
    assert not any(s.passed for s in bad)
    with pytest.raises(ValueError, match="unknown expectation"):
        check_expect(turn, {"typo": 1})


def test_turn_round_trips():
    turn = _turn("x", [ToolRecord("show_table", {}, {"a": 1})])
    assert Turn.from_dict(turn.to_dict()) == turn


EXPLAINED = {**ADVICE, "explain": {
    "suits": [{"suit": "hearts", "count": 12, "parts": ["4 trumps (JD JH KH AH): +12",
               "right bower (JH): +2", "opponent's face-up trump (9H): -2"]},
              {"suit": "diamonds", "count": 11, "parts": ["3 trumps (TD JD JH): +9",
               "right bower (JD): +2"]}],
    "hands_like_this": {"count": 12},
}}  # fmt: skip


def test_cites_reason_and_grounded_count():
    calls = [ToolRecord("get_advice", {}, EXPLAINED)]
    s = _by_name(score_turn(_turn("**Call diamonds.** Your count is 11: 9 for trumps.", calls)))
    assert s["cites_reason"].passed and s["grounded_count"].passed
    s = _by_name(score_turn(_turn("**Call diamonds.** It has 3 trumps and two aces.", calls)))
    assert s["cites_reason"].passed is False
    s = _by_name(score_turn(_turn("**Call diamonds**: a count of 13.", calls)))
    assert s["grounded_count"].passed is False and "13" in s["grounded_count"].reason
    # No explain block (an older coach version): neither applies.
    s = _by_name(score_turn(_turn("Count of 13.", [ToolRecord("get_advice", {}, ADVICE)])))
    assert s["cites_reason"].passed is None and s["grounded_count"].passed is None
    # A count quoted later, from an earlier turn's advice, is grounded too.
    earlier = _turn("Call diamonds.", calls)
    later = _turn("As I said, hearts counts 12.", [])
    assert _by_name(score_turn(later, [earlier]))["grounded_count"].passed


PLAY_EXPLAINED = {"decision": "play", "best": "AC", "ranked": ["AC", "QS"], "close_call": False,
                  "options": {"AC": {"ev": 0.5, "p_make": 0.7}, "QS": {"ev": 0.2, "p_make": 0.6}},
                  "explain": {"guide": {"says": "AC", "rule_text": "Lead off-suit."}}}  # fmt: skip


def test_cites_play_reason():
    calls = [ToolRecord("get_advice", {}, PLAY_EXPLAINED)]
    good = "**Lead the AC.** The guide says lead off-suit, not into their face-up cards."
    s = _by_name(score_turn(_turn(good, calls)))
    assert s["cites_play_reason"].passed
    # A play explain block is not a bid's: the count scorers do not apply.
    assert s["cites_reason"].passed is None and s["grounded_count"].passed is None
    s = _by_name(score_turn(_turn("**Lead the AC.** EV 0.50.", calls)))
    assert s["cites_play_reason"].passed is False
    s = _by_name(score_turn(_turn("Lead AC.", [ToolRecord("get_advice", {}, ADVICE)])))
    assert s["cites_play_reason"].passed is None


def test_grounded_numbers_accepts_figures_quoted_in_tool_text():
    res = {**PLAY_EXPLAINED, "explain": {"guide": {"measured": "+0.02 points a deal, 97% agree"}}}
    calls = [ToolRecord("get_advice", {}, res)]
    s = _by_name(score_turn(_turn("Worth about +0.02 a deal; it agrees 97% of the time.", calls)))
    assert s["grounded_numbers"].passed
    s = _by_name(score_turn(_turn("Worth about 0.07 a deal.", calls)))
    assert s["grounded_numbers"].passed is False
