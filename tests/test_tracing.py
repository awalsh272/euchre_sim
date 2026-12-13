import json
import logging
from datetime import UTC, datetime, timedelta

import pytest
from fake_langfuse import FakeLangfuse, fake_propagate

from cardsim.assistant import ScriptedBackend
from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import Usage
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.registry import CoachSource
from cardsim.assistant.tracing import (
    CombinedTracer,
    JsonlTracer,
    LangfuseTracer,
    NullTracer,
    Tracer,
    hash_player,
    langfuse_environment,
    load_salt,
    make_tracer,
)
from cardsim.assistant.two_handed.tools import TableSession
from cardsim.games.euchre.two_handed.tracker import TableTracker
from cardsim.web.coach import REVIEW_PROMPT
from cardsim.web.two_handed import WebGame

SETUP = {"seat": 0, "dealer": 1, "hand": "JH JD AH 9C", "up": "KH QS TD AC",
         "opp_up": "AS KS 9H JC"}  # fmt: skip


def _assistant(tracer, script=None, usage=None):
    session = TableSession(tracker=TableTracker.new(**SETUP), samples=10)
    backend = ScriptedBackend(
        script or [[("show_table", {})], "Call diamonds."],
        usage_per_call=usage or Usage(1000, 100, calls=1),
        model="claude-haiku-5-5",
    )
    a = Assistant(session, backend, tracer=tracer)
    a.trace_context.update(player="alice", conversation="c1", hand=3)
    return a


def _records(folder):
    return [json.loads(line) for f in sorted(folder.glob("*.jsonl"))
            for line in f.read_text().splitlines()]  # fmt: skip


def test_jsonl_record_holds_the_whole_question(tmp_path):
    tracer = JsonlTracer(tmp_path, salt="s")
    a = _assistant(tracer)
    assert a.ask("what now?") == "Call diamonds."
    (rec,) = _records(tmp_path)
    assert rec["id"] == a.last_trace_id and len(rec["id"]) == 32
    assert rec["coach_version"] == a.coach.version and rec["fingerprint"] == a.fingerprint()
    assert rec["model"] == "claude-haiku-5-5" and rec["read_only"] is False
    assert rec["player"] == hash_player("alice", "s") and "alice" not in json.dumps(rec)
    assert rec["session"] == f"{rec['player']}-c1" and rec["hand"] == 3
    assert rec["table_before"] == a.session.tracker.to_dict()
    assert rec["message"] == "what now?" and rec["reply"] == "Call diamonds."
    assert rec["kind"] == "question"
    assert rec["stop"] == "end" and rec["error"] is None
    assert [c["tool_calls"] for c in rec["model_calls"]] == [
        [{"name": "show_table", "args": {}}], []]  # fmt: skip
    assert rec["model_calls"][0]["usage"]["input"] == 1000
    assert rec["cost_usd"] == pytest.approx(2 * Usage(1000, 100).cost("claude-haiku-5-5"))
    (tool,) = rec["tool_calls"]
    assert tool["name"] == "show_table" and tool["error"] is None and tool["result"]


def test_jsonl_records_a_failed_question_and_reraises(tmp_path):
    class Boom(ScriptedBackend):
        def complete(self):
            raise ConnectionError("down")

    tracer = JsonlTracer(tmp_path)
    a = _assistant(tracer)
    a.backend = Boom([])
    with pytest.raises(ConnectionError):
        a.ask("hi")
    (rec,) = _records(tmp_path)
    assert rec["stop"] == "error" and "ConnectionError: down" in rec["error"]


def test_jsonl_prunes_old_files(tmp_path):
    tracer = JsonlTracer(tmp_path, retention_days=90)
    old = tmp_path / "2020-01-01.jsonl"
    old.write_text("{}\n")
    keep = tmp_path / f"{datetime.now(UTC):%Y-%m-%d}.jsonl"
    keep.write_text("{}\n")
    (tmp_path / "notes.jsonl").write_text("")
    assert tracer.prune() == [old]
    assert keep.exists() and (tmp_path / "notes.jsonl").exists()
    assert tracer.prune(datetime.now(UTC) + timedelta(days=91)) == [keep]


def test_a_failing_tracer_never_breaks_the_coach(caplog):
    class BadSink:
        def __getattr__(self, name):
            def fail(*a):
                raise OSError("disk full")

            return fail

    class BadTracer(Tracer):
        def _open(self, info):
            return BadSink()

    class BadOpen(Tracer):
        def _open(self, info):
            raise OSError("cannot open")

    for tracer in (BadTracer(), BadOpen()):
        a = _assistant(tracer)
        with caplog.at_level(logging.WARNING):
            assert a.ask("what now?") == "Call diamonds."
    assert "disk full" in caplog.text and "cannot open" in caplog.text


def test_null_tracer_and_make_tracer(tmp_path):
    a = _assistant(None)
    assert isinstance(a.tracer, NullTracer)
    assert a.ask("x") == "Call diamonds." and a.last_trace_id == ""
    assert isinstance(make_tracer("off"), NullTracer)
    assert isinstance(make_tracer("jsonl", folder=tmp_path), JsonlTracer)
    with pytest.raises(ValueError):
        make_tracer("jsonl")
    with pytest.raises(ValueError):
        make_tracer("loud")


def test_load_salt_persists(tmp_path, monkeypatch):
    monkeypatch.delenv("CARDSIM_TRACE_SALT", raising=False)
    s = load_salt(tmp_path)
    assert s == load_salt(tmp_path) and len(s) == 32
    assert (tmp_path / "trace_salt").stat().st_mode & 0o077 == 0
    monkeypatch.setenv("CARDSIM_TRACE_SALT", "fixed")
    assert load_salt(tmp_path) == "fixed"
    assert hash_player("a", "x") != hash_player("a", "y") != hash_player("b", "y")


def test_langfuse_tracer_structure():
    client = FakeLangfuse()
    fake_propagate.calls.clear()
    tracer = LangfuseTracer(client, salt="s", propagate=fake_propagate)
    a = _assistant(tracer)
    a.trace_context["prompt"] = {"name": "coach", "version": 4}
    a.ask("what now?")
    (root,) = client.roots
    assert root.ended and root.kw["as_type"] == "agent"
    assert root.trace_id == a.last_trace_id
    assert root.merged()["output"] == {"reply": "Call diamonds."}
    gens = [c for c in root.children if c.kw["as_type"] == "generation"]
    tools = [c for c in root.children if c.kw["as_type"] == "tool"]
    assert len(gens) == 2 and len(tools) == 1 and all(c.ended for c in root.children)
    g = gens[0].merged()
    assert g["model"] == "claude-haiku-5-5" and g["usage_details"]["input"] == 1000
    assert g["cost_details"]["total"] > 0
    assert tools[0].name == "show_table" and tools[0].merged()["output"]
    (attrs,) = fake_propagate.calls
    assert attrs["session_id"] == f"{hash_player('alice', 's')}-c1"
    assert attrs["user_id"] == hash_player("alice", "s")
    assert f"coach_version:{a.coach.version}" in attrs["tags"] and "recording" in attrs["tags"]
    assert attrs["prompt"] == {"name": "coach", "version": 4}
    assert attrs["metadata"]["fingerprint"] == a.fingerprint()
    assert root.name == attrs["trace_name"] == "coach question" and "kind:question" in attrs["tags"]
    assert attrs["metadata"]["kind"] == "question"


def test_review_write_up_is_its_own_trace_kind(tmp_path):
    client = FakeLangfuse()
    fake_propagate.calls.clear()
    jsonl = JsonlTracer(tmp_path, salt="s")
    tracer = CombinedTracer([jsonl, LangfuseTracer(client, salt="s", propagate=fake_propagate)])
    a = _assistant(tracer)
    a.trace_context["kind"] = "review"
    a.ask("Review the hand I just played.")
    (rec,) = _records(tmp_path)
    assert rec["kind"] == "review"
    (root,) = client.roots
    (attrs,) = fake_propagate.calls
    assert root.name == attrs["trace_name"] == "coach review"
    assert "kind:review" in attrs["tags"] and attrs["metadata"]["kind"] == "review"
    assert root.kw["metadata"]["kind"] == "review"


def test_names_option_sends_invite_names():
    client = FakeLangfuse()
    fake_propagate.calls.clear()
    tracer = LangfuseTracer(client, salt="s", propagate=fake_propagate, names=True)
    a = _assistant(tracer)
    a.ask("what now?")
    (attrs,) = fake_propagate.calls
    assert attrs["user_id"] == "alice" and attrs["session_id"] == "alice-c1"


def test_make_tracer_passes_names(tmp_path):
    t = make_tracer("jsonl", folder=tmp_path, salt="s", names=True)
    assert t.player_id("Dad") == "Dad"
    hashed = make_tracer("jsonl", folder=tmp_path, salt="s")
    assert hashed.player_id("Dad") == hash_player("Dad", "s")
    combined = CombinedTracer([JsonlTracer(tmp_path)], salt="s", names=True)
    assert combined.player_id("me") == "me"


def test_cli_reads_trace_names(tmp_path, monkeypatch):
    from cardsim.cli import _tracer

    monkeypatch.delenv("CARDSIM_TRACE_NAMES", raising=False)
    assert _tracer("jsonl", str(tmp_path), None).names is False
    monkeypatch.setenv("CARDSIM_TRACE_NAMES", "1")
    assert _tracer("jsonl", str(tmp_path), None).names is True


def test_both_without_langfuse_keys_keeps_jsonl(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert isinstance(make_tracer("both", folder=tmp_path, salt="s"), JsonlTracer)
    with pytest.raises(RuntimeError):
        make_tracer("langfuse", salt="s")


def test_langfuse_environment(monkeypatch):
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)
    assert langfuse_environment() == "development"
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "production")
    assert langfuse_environment() == "production"


def test_combined_tracer_shares_the_id(tmp_path):
    client = FakeLangfuse()
    lf = LangfuseTracer(client, propagate=fake_propagate)
    tracer = CombinedTracer([JsonlTracer(tmp_path), lf], salt="s")
    a = _assistant(tracer)
    a.ask("what now?")
    (rec,) = _records(tmp_path)
    assert rec["id"] == client.roots[0].trace_id == a.last_trace_id
    assert rec["player"] == hash_player("alice", "s")


def test_web_game_traces_with_the_chosen_coach(tmp_path):
    seen = []

    def factory(coach=None):
        seen.append(coach)
        return ScriptedBackend(["Hello."])

    tracer = JsonlTracer(tmp_path, salt="s")
    g = WebGame(seed=2, samples=10, backend_factory=factory,
                coach_source=CoachSource(version="1.0.0"), tracer=tracer)  # fmt: skip
    g.chat("hi", player="bob")
    g.chat("again", player="bob")
    assert seen == [CoachConfig.load("1.0.0")]  # one backend; the conversation keeps it
    recs = _records(tmp_path)
    assert len(recs) == 2 and recs[0]["session"] == recs[1]["session"]
    assert recs[0]["player"] == hash_player("bob", "s") and recs[0]["read_only"] is True
    assert g.coach_effort == CoachConfig.load("1.0.0").effort
    assert [r["kind"] for r in recs] == ["question", "question"]


def test_web_game_traces_a_review_write_up_apart(tmp_path):
    tracer = JsonlTracer(tmp_path, salt="s")
    g = WebGame(seed=2, samples=10, bot="heuristic",
                backend_factory=lambda: ScriptedBackend(["Q.", "R.", "Q2."]),
                tracer=tracer)  # fmt: skip
    while not g._is_done(g.state):
        g.act(g.tracker.legal_moves()[0])
    g.chat("why?")
    g.review(10)
    g.chat("ignored: the server asks its own prompt", kind="review")
    g.chat("and then?")
    recs = _records(tmp_path)
    assert [r["kind"] for r in recs] == ["question", "review", "question"]
    assert recs[1]["message"] == REVIEW_PROMPT
