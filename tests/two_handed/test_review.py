import json
import threading
import urllib.error
import urllib.request

import pytest

from cardsim.analysis.two_handed.advice import advise
from cardsim.analysis.two_handed.review import replay, review_hand, win_chance
from cardsim.assistant import ScriptedBackend
from cardsim.assistant.two_handed.tools import TableSession, hand_review, run_tool
from cardsim.games.euchre.two_handed.game import Phase
from cardsim.web.server import make_server
from cardsim.web.two_handed import WebGame


def _played(seed, human=0, pick=-1):
    """A finished hand in which the human always plays legal_moves[pick]."""
    g = WebGame(seed=seed, human=human, samples=10, bot="rules")
    while g.state.phase != Phase.DONE:
        g.act(g.view()["legal_moves"][pick])
    return g


@pytest.mark.parametrize("seed", range(4))
def test_review_grades_every_decision_and_ends_on_the_result(seed):
    g = _played(seed, human=seed % 2)
    r = review_hand(g.tracker, n_samples=10, win_samples=10)
    mine = len(g.history)  # one undo point per human decision
    assert len(r["decisions"]) == mine
    assert r["hand_over"] and r["result"]["you_won"] == (g.result["points"]["you"] > 0)
    tl = r["timeline"]
    assert tl[-1]["win"] == (1.0 if r["result"]["you_won"] else 0.0)
    assert all(0 <= p["win"] <= 1 for p in tl)
    assert [p["step"] for p in tl] == sorted(p["step"] for p in tl)
    # Every one of the player's moves is on the chart, linked to its decision.
    linked = [p["decision"] for p in tl if p["decision"] is not None]
    assert linked == [d["index"] for d in r["decisions"]][-len(linked) :]
    assert all(p["who"] in ("you", "bot", "deal") for p in tl)
    for d in r["decisions"]:
        assert d["ev_lost"] >= 0 and d["move"] and d["best"]
        assert (d["grade"] == "forced") == d["forced"]
        if d["ev_lost"] == 0 and not d["forced"]:
            assert d["grade"] == "best"
    s = r["summary"]
    assert s["decisions"] == mine and sum(s["grades"].values()) == mine
    worst = [r["decisions"][i] for i in s["worst"]]
    assert all(d["grade"] in ("inaccuracy", "mistake", "blunder") for d in worst)
    assert [d["ev_lost"] for d in worst] == sorted((d["ev_lost"] for d in worst), reverse=True)
    assert all(r["decisions"][i]["grade"] == "best" for i in s["best_moves"])
    json.dumps(r)


def test_review_judges_only_what_was_visible():
    # The analysis of each decision is the hint the player could have asked for then.
    g = _played(3)
    r = review_hand(g.tracker, n_samples=10, win_samples=10)
    snaps = replay(g.tracker)
    mine = [k for k, e in enumerate(g.tracker.events)
            if e["type"] != "reveal" and snaps[k].state.to_act == g.human]  # fmt: skip
    for d, k in zip(r["decisions"], mine, strict=True):
        a = advise(snaps[k], n_samples=10)
        assert d["best"] == a["best"] and d["ev_best"] == a["options"][a["best"]]["ev"]


def test_win_chance_only_in_play_and_exact_at_the_end():
    g = WebGame(seed=1, samples=10)
    assert win_chance(g.tracker) is None  # bidding
    g.act(g.view()["legal_moves"][0])
    while g.state.phase != Phase.DONE:
        p = win_chance(g.tracker, n_samples=10)
        assert p is None or 0 <= p <= 1
        g.act(g.view()["legal_moves"][0])
    assert win_chance(g.tracker) in (0.0, 1.0)


def test_review_needs_a_decision():
    g = WebGame(seed=0, samples=10)  # a new hand: the bot may have bid, the player has not
    with pytest.raises(ValueError, match="not made a decision"):
        review_hand(g.tracker, n_samples=10)
    assert "not made a decision" in run_tool(g.session, "review_hand", {})["error"]


def test_tool_is_cached_explains_and_matches_the_page():
    g = _played(2, pick=0)
    session = TableSession(tracker=g.tracker, samples=10, read_only=True, explain=True,
                           explain_play=True)  # fmt: skip
    full = hand_review(session)
    assert hand_review(session) is full  # cached for the same position and settings
    out = run_tool(session, "review_hand", {})
    assert "error" not in out and out["hand_over"]
    assert "timeline" not in out and len(out["biggest_swings"]) <= 3
    assert out["summary"] == full["summary"]
    for i in set(out["summary"]["worst"]) | set(out["summary"]["best_moves"]):
        assert "explain" in out["decisions"][i]
    for i in (
        set(range(len(out["decisions"])))
        - set(out["summary"]["worst"])
        - set(out["summary"]["best_moves"])
    ):
        assert "explain" not in out["decisions"][i]
    json.dumps(out)
    session.samples = 12  # other settings: analyzed again
    assert hand_review(session) is not full


def test_web_review_and_coach_share_the_analysis():
    script = ScriptedBackend([[("review_hand", {})], "Overall: fine."])
    g = WebGame(seed=2, samples=10, bot="rules", backend_factory=lambda: script)
    while g.state.phase != Phase.DONE:
        g.act(g.view()["legal_moves"][0])
    r = g.review(12)
    assert g.session.samples == 12 and r["timeline"]
    out = g.chat("Review the hand I just played.", samples=12)
    assert out["tools"] == [{"name": "review_hand", "args": {}, "ok": True}]
    assert g.review(12) is r  # the coach's call hit the same cache
    g.undo()
    assert g.review(12) is not r  # a different position


def test_review_over_http():
    srv = make_server(WebGame(seed=1, samples=10, bot="rules"), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:

        def post(path, body):
            req = urllib.request.Request(url + path, json.dumps(body).encode(), method="POST")
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        state = json.loads(urllib.request.urlopen(url + "/api/state").read())
        status, body = post("/api/review", {"samples": 10})
        assert status == 400 and "not made a decision" in body["error"]
        while state["phase"] != "done":
            state = post("/api/act", {"move": state["legal_moves"][0]})[1]["state"]
        status, body = post("/api/review", {"samples": 10})
        assert status == 200 and body["review"]["hand_over"] and body["review"]["timeline"]
    finally:
        srv.shutdown()
        srv.server_close()
