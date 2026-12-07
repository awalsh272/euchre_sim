import json
from types import SimpleNamespace as NS

import pytest

from cardsim.analysis.study import StudySpec, run_study
from cardsim.assistant import Assistant, ScriptedBackend, TableSession, run_tool, tool_specs
from cardsim.assistant.agent import SYSTEM_PROMPT
from cardsim.assistant.backends import AnthropicBackend, OpenAICompatBackend, make_backend
from cardsim.cli import main
from cardsim.games.euchre import TwoHandedEuchre

VIEW = {"seat": 1, "dealer": 0, "hand": "JH JD AH 9C", "up": "KH TS QD 9S",
        "opp_up": "AS KC 9H TD"}  # fmt: skip


def test_tool_specs_are_valid_and_read_only_hides_mutators():
    full = {s["name"] for s in tool_specs()}
    ro = {s["name"] for s in tool_specs(read_only=True)}
    assert {"record_bid", "record_play", "reveal_card", "start_hand", "undo"} <= full - ro
    assert {"show_table", "get_advice", "review_bid", "review_play", "lookup_study_stats",
            "explain_rules"} <= ro  # fmt: skip
    for s in tool_specs():
        assert set(s) == {"name", "description", "parameters"}
        assert s["parameters"]["type"] == "object"
        json.dumps(s)
    session = TableSession(read_only=True)
    assert "error" in run_tool(session, "record_bid", {"bid": "pass"})


def test_tools_track_a_hand(tmp_path):
    path = tmp_path / "t.json"
    s = TableSession(path=path, samples=8)
    assert "error" in run_tool(s, "show_table", {})  # nothing tracked yet
    out = run_tool(s, "start_hand", VIEW)
    assert out["phase"] == "bid_non_dealer" and path.exists()
    a = run_tool(s, "get_advice", {"samples": 8})
    assert a["decision"] == "bid" and isinstance(a["close_call"], bool)
    assert run_tool(s, "record_bid", {"bid": "pass"})["phase"] == "bid_dealer"
    assert run_tool(s, "record_bid", {"bid": "hearts"})["trump"] == "hearts"
    assert "error" in run_tool(s, "record_play", {"card": "XX"})
    run_tool(s, "record_play", {"card": "KH"})
    out = run_tool(s, "record_play", {"card": "9H"})
    assert {(r["seat"], r["stack"]) for r in out["pending_reveals"]} == {(1, 0), (0, 2)}
    assert "error" in run_tool(s, "get_advice", {})  # reveal pending
    run_tool(s, "reveal_card", {"owner": "you", "stack": 0, "card": "QH"})
    out = run_tool(s, "reveal_card", {"owner": "opponent", "stack": 2, "card": "9D"})
    assert out["pending_reveals"] == [] and out["your_table"][0] == "QH"
    u = run_tool(s, "undo", {})
    assert u["removed"]["type"] == "reveal" and len(u["table"]["pending_reveals"]) == 1
    saved = TableSession.from_file(path)
    assert saved.tracker.summary() == s.tracker.summary()
    assert "error" in run_tool(s, "reveal_card", {"owner": "me", "stack": 2, "card": "9D"})
    assert "error" in run_tool(s, "start_hand", {"seat": 1})  # missing arguments
    assert "error" in run_tool(s, "nope", {})
    assert run_tool(s, "explain_rules", {"topic": "scoring"})["scoring"]
    assert "error" in run_tool(s, "explain_rules", {"topic": "poker"})


def test_review_bid_judges_the_players_own_bid_as_it_stood():
    s = TableSession(samples=8, read_only=True)
    assert "error" in run_tool(s, "review_bid", {})  # nothing tracked
    full = TableSession(samples=8)
    run_tool(full, "start_hand", VIEW)  # player is seat 1, non-dealer
    assert "error" in run_tool(full, "review_bid", {})  # not bid yet
    run_tool(full, "record_bid", {"bid": "pass"})
    run_tool(full, "record_bid", {"bid": "hearts"})
    run_tool(full, "record_play", {"card": "KH"})
    run_tool(full, "record_play", {"card": "9H"})
    run_tool(full, "reveal_card", {"owner": "you", "stack": 0, "card": "QH"})
    before = full.tracker.summary()
    r = run_tool(full, "review_bid", {"samples": 8})
    assert r["decision"] == "bid" and r["your_bid"] == "pass"
    assert set(r["options"]) >= {"pass", "hearts"}
    assert r["your_bid_was_best"] == (r["best"] == "pass") and r["ev_lost"] >= 0
    assert r["seen_at_bid"]["phase"] == "bid_non_dealer"
    assert r["seen_at_bid"]["your_table"][0] == "KH/??"  # QH, revealed later, is unseen
    assert full.tracker.summary() == before  # tracked hand unchanged
    # As dealer, after the opponent called, there is no bid of the player's to review.
    dealer = TableSession(samples=8)
    run_tool(dealer, "start_hand", {**VIEW, "dealer": 1})
    run_tool(dealer, "record_bid", {"bid": "spades"})
    assert "did not bid" in run_tool(dealer, "review_bid", {})["error"]


def test_review_play_judges_a_past_card_as_it_stood():
    s = TableSession(samples=8)
    run_tool(s, "start_hand", VIEW)  # player is seat 1, non-dealer, leads
    run_tool(s, "record_bid", {"bid": "pass"})
    assert "not played" in run_tool(s, "review_play", {})["error"]
    run_tool(s, "record_bid", {"bid": "hearts"})
    run_tool(s, "record_play", {"card": "KH"})  # trick 1, from your stack 0
    run_tool(s, "record_play", {"card": "9H"})
    run_tool(s, "reveal_card", {"owner": "you", "stack": 0, "card": "QH"})
    run_tool(s, "reveal_card", {"owner": "opponent", "stack": 2, "card": "9D"})
    run_tool(s, "record_play", {"card": "JH"})  # trick 2, you won trick 1
    run_tool(s, "record_play", {"card": "9D"})
    before = s.tracker.summary()

    last = run_tool(s, "review_play", {"samples": 8})
    assert last["decision"] == "play" and (last["trick"], last["your_card"]) == (2, "JH")
    assert last["you_led"] and not last["forced"] and "JH" in last["options"]
    assert last["ev_lost"] >= 0 and isinstance(last["close_call"], bool)
    assert last["your_play_was_best"] == (last["ev_lost"] <= 0)
    assert last["seen_at_play"]["your_table"][0].startswith("QH")
    first = run_tool(s, "review_play", {"trick": 1, "samples": 8})
    assert first["your_card"] == "KH" and first["trick"] == 1
    assert first["seen_at_play"]["your_table"][0] == "KH/??"  # QH was not visible yet
    assert first["seen_at_play"]["trick"] == []
    by_card = run_tool(s, "review_play", {"card": "kh", "samples": 8})
    assert by_card["trick"] == 1 and by_card["options"] == first["options"]
    assert "not 5" in run_tool(s, "review_play", {"trick": 5})["error"]
    assert "not played AS" in run_tool(s, "review_play", {"card": "AS"})["error"]
    assert "error" in run_tool(s, "review_play", {"trick": 1, "card": "KH"})
    assert s.tracker.summary() == before  # tracked hand unchanged
    ro = TableSession(samples=8, read_only=True, tracker=s.tracker)
    assert run_tool(ro, "review_play", {"trick": 1, "samples": 8})["your_card"] == "KH"


def test_bid_advice_adds_a_strong_dealer_view_where_it_helps(monkeypatch):
    import cardsim.assistant.two_handed.tools as tools

    calls = []
    ev = {"heuristic": {"pass": 0.3, "hearts": 0.1}, "omniscient": {"pass": -0.2, "hearts": 0.1}}

    def fake_advise(tracker, *, n_samples, pass_mode):
        calls.append(pass_mode)
        opts = {k: {"ev": v, "ev_se": 0.05} for k, v in ev[pass_mode].items()}
        ranked = sorted(opts, key=lambda k: -opts[k]["ev"])
        return {"decision": "bid", "best": ranked[0], "ranked": ranked, "options": opts,
                "margin_in_se": 4.0}  # fmt: skip

    monkeypatch.setattr(tools, "advise", fake_advise)
    s = TableSession(samples=8)
    run_tool(s, "start_hand", VIEW)  # non-dealer to bid
    a = run_tool(s, "get_advice", {})  # passing is best
    assert calls == ["heuristic", "omniscient"] and a["best"] == "pass"
    assert a["strong_dealer"]["best"] == "hearts" and a["strong_dealer"]["pass"]["ev"] == -0.2
    calls.clear()
    ev["heuristic"] = {"pass": 0.05, "hearts": 0.1}  # pass within 2 SE of the best call
    assert "strong_dealer" in run_tool(s, "get_advice", {})
    calls.clear()
    ev["heuristic"] = {"pass": -0.5, "hearts": 0.1}  # calling clearly ahead
    assert "strong_dealer" not in run_tool(s, "get_advice", {}) and calls == ["heuristic"]
    calls.clear()
    s.pass_mode = "omniscient"  # already the harsh view: nothing to add
    assert "strong_dealer" not in run_tool(s, "get_advice", {}) and calls == ["omniscient"]
    s.pass_mode = "heuristic"
    ev["heuristic"] = {"pass": 0.0, "hearts": 0.1}  # the stuck dealer's pass voids the hand
    run_tool(s, "record_bid", {"bid": "pass"})
    calls.clear()
    assert "strong_dealer" not in run_tool(s, "get_advice", {}) and calls == ["heuristic"]


def test_strong_dealer_view_on_a_real_bid():
    s = TableSession(samples=8)
    run_tool(s, "start_hand", VIEW)
    a = run_tool(s, "get_advice", {})
    best, pass_ = a["options"][a["best"]], a["options"]["pass"]
    assert ("strong_dealer" in a) == (best["ev"] - pass_["ev"] < 2 * best["ev_se"])
    if "strong_dealer" in a:
        assert a["strong_dealer"]["pass"]["ev"] <= a["options"]["pass"]["ev"] + 1e-9


def test_lookup_study_stats(tmp_path):
    game = TwoHandedEuchre()
    run_study(game, StudySpec(n_deals=4, n_samples=5, seed=3), tmp_path, run_id="r1", workers=1)
    s = TableSession(results_dir=str(tmp_path))
    run_tool(s, "start_hand", VIEW)
    feats = run_tool(s, "current_hand_features", {})
    assert feats["decision_role"] == "non_dealer" and "trumps_hearts" in feats
    out = run_tool(s, "lookup_study_stats", {"filters": {"decision_role": "non_dealer"}})
    assert out["n"] == 4 and out["run"]["run_id"] == "r1"
    rng = {"trumps_hearts": {"min": 0, "max": 8}}
    out = run_tool(s, "lookup_study_stats", {"option": "hearts", "filters": rng})
    assert out["n"] == 8
    assert "error" in run_tool(s, "lookup_study_stats", {"filters": {"nope": 1}})
    assert "error" in run_tool(s, "lookup_study_stats", {"filters": {"trumps_hearts": {"lo": 1}}})
    empty = TableSession(results_dir=str(tmp_path / "none"))
    assert "error" in run_tool(empty, "lookup_study_stats", {})


def test_assistant_loop_with_scripted_backend(tmp_path):
    seen = []
    backend = ScriptedBackend([
        [("start_hand", VIEW), ("get_advice", {"samples": 8})],
        "Call hearts.",
        [("record_bid", {"bid": "nonsense"})],
        "That bid was not valid.",
    ])  # fmt: skip
    s = TableSession(path=tmp_path / "t.json", samples=8)
    bot = Assistant(s, backend, on_tool=lambda n, a, r: seen.append((n, "error" in r)))
    assert bot.ask("I'm seat 1 ...") == "Call hearts."
    assert seen == [("start_hand", False), ("get_advice", False)]
    assert bot.ask("record bid nonsense") == "That bid was not valid."
    assert seen[-1] == ("record_bid", True)
    results = [x for kind, x in backend.transcript if kind == "result"]
    assert results[1][1]["decision"] == "bid" and results[-1][2] is True
    assert "euchre coach" in backend.system and "record_bid" in {t["name"] for t in backend.tools}


def test_assistant_stops_runaway_loops():
    backend = ScriptedBackend([[("explain_rules", {})]] * 5)
    bot = Assistant(TableSession(), backend, max_steps=3)
    assert "too many tool calls" in bot.ask("?")


def test_read_only_assistant_prompt():
    backend = ScriptedBackend([])
    Assistant(TableSession(read_only=True), backend)
    assert "cannot record events" in backend.system
    assert "record_bid" not in {t["name"] for t in backend.tools}
    assert "{extra}" not in SYSTEM_PROMPT.format(extra="")


class FakeAnthropic:
    """Mimics client.messages.create with canned responses; records requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=lambda o: o.__dict__)))
        return self.responses.pop(0)


def test_anthropic_backend_tool_loop():
    first = NS(
        stop_reason="tool_use",
        content=[NS(type="thinking", thinking="", signature="sig"),
                 NS(type="tool_use", id="tu_1", name="explain_rules", input={"topic": "scoring"})],
    )  # fmt: skip
    second = NS(stop_reason="end_turn", content=[NS(type="text", text="7 tricks to make.")])
    client = FakeAnthropic([first, second])
    backend = AnthropicBackend(client=client)
    bot = Assistant(TableSession(), backend)
    assert bot.ask("how is it scored?") == "7 tricks to make."
    req = client.requests[1]
    assert req["model"] == "claude-haiku-5-5"
    assert req["output_config"] == {"effort": "low"}
    assert "temperature" not in req
    assert req["tools"][0].keys() == {"name", "description", "input_schema"}
    assistant_turn, results = req["messages"][1], req["messages"][2]
    assert [b["type"] for b in assistant_turn["content"]] == ["thinking", "tool_use"]
    (tr,) = results["content"]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "tu_1"
    assert tr["is_error"] is False and "scoring" in json.loads(tr["content"])


def test_anthropic_backend_refusal_and_cutoff():
    client = FakeAnthropic([NS(stop_reason="refusal", content=[]),
                            NS(stop_reason="max_tokens", content=[])])  # fmt: skip
    bot = Assistant(TableSession(), AnthropicBackend(client=client))
    assert "declined" in bot.ask("x")
    assert "cut off" in bot.ask("y")


class FakeOpenAI:
    def __init__(self, messages):
        self.queue = list(messages)
        self.requests = []
        self.chat = NS(completions=self)

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw)))
        return NS(choices=[NS(message=self.queue.pop(0))])


def tc(id_, name, args):
    return NS(id=id_, function=NS(name=name, arguments=args))


def test_openai_backend_tool_loop_and_bad_json():
    client = FakeOpenAI([
        NS(content=None, tool_calls=[tc("c1", "explain_rules", '{"topic": "ranking"}'),
                                     tc("c2", "explain_rules", "{not json")]),
        NS(content="Right bower is highest.", tool_calls=None),
    ])  # fmt: skip
    backend = OpenAICompatBackend(model="m", client=client)
    seen = []
    bot = Assistant(TableSession(), backend, on_tool=lambda n, a, r: seen.append(r))
    assert bot.ask("ranking?") == "Right bower is highest."
    assert "ranking" in seen[0] and "error" in seen[1]
    msgs = client.requests[1]["messages"]
    assert msgs[0]["role"] == "system" and msgs[2]["tool_calls"][1]["id"] == "c2"
    assert [m["tool_call_id"] for m in msgs[3:5]] == ["c1", "c2"]
    assert client.requests[0]["tools"][0]["type"] == "function"


def test_make_backend_effort(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=lambda: None))
    assert make_backend("anthropic").effort == "low"
    assert make_backend("anthropic", effort="high").effort == "high"
    with pytest.raises(ValueError):
        make_backend("anthropic", effort="extreme")


def test_make_backend_rejects_unknown():
    with pytest.raises(ValueError):
        make_backend("nope")


def test_cli_assistant_one_shot(monkeypatch, tmp_path, capsys):
    table = tmp_path / "t.json"
    script = ScriptedBackend([[("start_hand", VIEW)], "Tracking it.", "Bye."])
    monkeypatch.setattr("cardsim.cli.make_backend", lambda *a, **k: script)
    main(["assistant", "--table", str(table), "--ask", "new hand", "--ask", "thanks"])
    out = capsys.readouterr()
    assert out.out.splitlines() == ["Tracking it.", "Bye."]
    assert "[start_hand(" in out.err and table.exists()


def test_cli_assistant_repl(monkeypatch, tmp_path, capsys):
    class Boom(ScriptedBackend):
        def complete(self):
            if self.script and self.script[0] == "boom":
                self.script.pop(0)
                raise ConnectionError("offline")
            return super().complete()

    script = Boom(["Hello.", "boom"])
    monkeypatch.setattr("cardsim.cli.make_backend", lambda *a, **k: script)
    lines = iter(["/table", "", "hi", "/reset", "again", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(lines))
    main(["assistant", "--table", str(tmp_path / "t.json")])
    out = capsys.readouterr()
    assert "(no hand)" in out.out and "coach> Hello." in out.out
    assert "(conversation cleared)" in out.out and "model call failed" in out.err
