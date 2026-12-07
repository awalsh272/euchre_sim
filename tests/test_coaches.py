"""Coach versions: configs load, are locked, and match the code's tools."""

import tomllib

import pytest

from cardsim.assistant import Assistant, ScriptedBackend, TableSession
from cardsim.assistant.backends import DEFAULT_ANTHROPIC_MODEL
from cardsim.assistant.coaches import (
    CONFIG_DIR,
    DEFAULT_COACH_VERSION,
    CoachConfig,
    check_locks,
    list_versions,
    tools_fingerprint,
)


def test_every_config_loads_and_names_itself():
    assert DEFAULT_COACH_VERSION in list_versions()
    for v in list_versions():
        c = CoachConfig.load(v)
        assert c.version == v
        assert c.changelog and "{extra}" in c.system


def test_released_configs_are_locked_and_unchanged():
    assert check_locks() == []


def test_default_coach_matches_the_code():
    c = CoachConfig.load()
    assert c.tools_match(), (
        "the tools changed: make a new major coach version "
        "(uv run python scripts/new_coach_version.py X.0.0 --from "
        f"{DEFAULT_COACH_VERSION}) and make it the default"
    )
    # The CLI and web app build their backends with these defaults.
    assert (c.model, c.effort) == (DEFAULT_ANTHROPIC_MODEL, "low")


def test_unknown_version_and_tool_mismatch_are_refused():
    with pytest.raises(ValueError, match="no coach version"):
        CoachConfig.load("0.0.1")
    c = CoachConfig.load()
    stale = CoachConfig(**{**c.__dict__, "tools_fingerprint": "000000000000"})
    assert not stale.tools_match()
    with pytest.raises(ValueError, match="cannot be run"):
        stale.check_tools()


def test_fingerprint_tracks_overrides_but_not_the_changelog():
    c = CoachConfig.load()
    assert c.fingerprint() == c.fingerprint(model=c.model, effort=c.effort)
    assert c.fingerprint(effort="high") != c.fingerprint()
    assert c.fingerprint(model="other") != c.fingerprint()
    relabelled = CoachConfig(**{**c.__dict__, "changelog": "x"})
    assert relabelled.fingerprint() == c.fingerprint()
    assert len(tools_fingerprint()) == 12


def test_assistant_uses_the_coach_prompt_and_step_limit():
    c = CoachConfig.load()
    backend = ScriptedBackend([[("show_table", {})]] * 5, model=c.model)
    a = Assistant(TableSession(read_only=True), backend, coach=c, max_steps=3)
    assert backend.system == c.system_prompt(read_only=True)
    assert c.read_only_extra in backend.system
    a.ask("loop")
    assert (a.last_stop, a.last_model_calls) == ("step_limit", 3)
    a2 = Assistant(TableSession(), ScriptedBackend(["hi"]), coach=c)
    assert a2.max_steps == c.max_steps and a2.ask("x") == "hi" and a2.last_stop == "end"
    assert a2.fingerprint() != a.fingerprint()  # different model name and step limit


def test_new_version_script_round_trips(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("nv", "scripts/new_coach_version.py")
    nv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nv)
    c = CoachConfig.load()
    text = nv.render(CoachConfig(**{**c.__dict__, "system": c.system + 'a "quoted" \\ x'}))
    assert tomllib.loads(text)["system"].endswith('a "quoted" \\ x')
    assert CONFIG_DIR.is_dir()


def test_older_versions_keep_their_fingerprint():
    # 1.0.0 predates bid_guard; its fingerprint must match the baseline run's.
    assert CoachConfig.load("1.0.0").fingerprint() == "be45d941fbb3"
    assert CoachConfig.load("1.1.0").bid_guard and not CoachConfig.load("1.0.0").bid_guard


SETUP_ARGS = {"seat": 0, "dealer": 1, "hand": "JH JD AH 9C", "up": "KH QS TD AC",
              "opp_up": "AS KS 9H JC"}  # fmt: skip


def _bid_after_setup(version, message):
    script = [[("start_hand", SETUP_ARGS), ("record_bid", {"bid": "diamonds"})], "Done."]
    backend = ScriptedBackend(script)
    session = TableSession()
    Assistant(session, backend, coach=CoachConfig.load(version)).ask(message)
    result = [r for kind, r in backend.transcript if kind == "result"][1]
    return session.tracker.to_dict()["events"], result


def test_bid_guard_blocks_a_bid_the_player_never_named():
    events, (_, res, err) = _bid_after_setup("1.1.0", "My hand is JH JD AH 9C. Set it up.")
    assert events == [] and err and "does not mention 'diamonds'" in res["error"]
    events, (_, _, err) = _bid_after_setup("1.1.0", "Set it up; I called diamonds.")
    assert events == [{"type": "bid", "bid": "diamonds"}] and not err
    events, _ = _bid_after_setup("1.0.0", "My hand is JH JD AH 9C. Set it up.")
    assert events == [{"type": "bid", "bid": "diamonds"}]  # 1.0.0 has no guard


def test_bid_named():
    from cardsim.assistant.two_handed.tools import bid_named

    assert bid_named("pass", "They passed, and I called spades.")
    assert bid_named("S", "They passed, and I called spades.")
    assert bid_named("hearts", "I went \u2665")
    assert bid_named("clubs", "Club it is")
    assert not bid_named("diamonds", "Should I call?")
    assert not bid_named("pass", "passenger")
