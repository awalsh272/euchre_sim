import json
import logging
import shutil

import pytest
from fake_langfuse import FakeLangfuse, FakePrompt

from cardsim.assistant import coaches, registry
from cardsim.assistant.coaches import CoachConfig, tools_fingerprint
from cardsim.assistant.registry import (
    CoachSource,
    RegistryError,
    find_comparison,
    promote,
    prompt_name,
    prompt_payload,
    push,
    rollback,
)


@pytest.fixture
def two_versions(tmp_path, monkeypatch):
    """The bundled configs plus a 2.0.1 that copies 2.0.0 (the default here), new changelog."""
    folder = tmp_path / "configs"
    shutil.copytree(coaches.CONFIG_DIR, folder)
    for later in folder.glob("*.toml"):  # older versions are not part of these tests
        if later.stem not in ("1.0.0", "2.0.0"):
            later.unlink()
    text = (folder / "2.0.0.toml").read_text()
    new = text.replace('version = "2.0.0"', 'version = "2.0.1"', 1)
    (folder / "2.0.1.toml").write_text(new.replace("changelog = ", 'changelog = "wording" #', 1))
    monkeypatch.setattr(coaches, "CONFIG_DIR", folder)
    for module in (coaches, registry):  # these tests are written around 2.0.0 as default
        monkeypatch.setattr(module, "DEFAULT_COACH_VERSION", "2.0.0")
    assert coaches.list_versions() == ["1.0.0", "2.0.0", "2.0.1"]
    return folder


def _summary(folder, rates):
    """Write a run folder whose summary holds these versions with these pass counts."""
    folder.mkdir(parents=True)
    out = {}
    for v, passed in rates.items():
        c = CoachConfig.load(v)
        out[v] = {"version": v, "fingerprint": c.fingerprint(), "model": c.model,
                  "effort": c.effort,
                  "case_runs": {"n": 60, "passed": passed, "rate": passed / 60},
                  "scorers": {}, "cases": {}}  # fmt: skip
    (folder / "summary.json").write_text(json.dumps({"coaches": out}))
    return folder


def test_prompt_payload_carries_every_field_but_the_text():
    c = CoachConfig.load()
    text, config = prompt_payload(c, "abc")
    assert text == c.system
    assert config["version"] == c.version and config["commit"] == "abc"
    assert config["tools_fingerprint"] == tools_fingerprint()
    assert {"model", "effort", "max_steps", "read_only_extra"} <= set(config)


def test_push_is_idempotent_and_labels_the_default(two_versions, caplog):
    client = FakeLangfuse()
    lines = push(client)
    assert len(lines) == 3 and client.labelled("production") == "2.0.0"
    assert [p.config["version"] for p in client.prompts] == ["1.0.0", "2.0.0", "2.0.1"]
    assert [p.config["bid_guard"] for p in client.prompts] == [False, True, True]
    assert push(client) == []
    # A version pushed before a later field existed is not reported as changed.
    client.prompts[0].config.pop("explain")
    with caplog.at_level(logging.WARNING):
        assert push(client) == []
    assert "differs from the bundled" not in caplog.text
    push(client, candidate="2.0.1")
    assert client.labelled("candidate") == "2.0.1"
    with pytest.raises(RegistryError, match="push it first"):
        push(client, ["2.0.0"], candidate="9.9.9")


def test_promote_needs_a_comparison_without_regressions(two_versions, tmp_path):
    client = FakeLangfuse()
    push(client)
    runs = tmp_path / "runs"
    with pytest.raises(RegistryError, match="no saved eval run"):
        promote(client, "2.0.1", runs_dir=runs)
    _summary(runs / "20261201T000000Z-a", {"2.0.0": 55, "2.0.1": 30})
    with pytest.raises(RegistryError, match="worse on cases passed"):
        promote(client, "2.0.1", runs_dir=runs)
    assert client.labelled("production") == "2.0.0"
    _summary(runs / "20261202T000000Z-b", {"2.0.0": 55, "2.0.1": 56})
    lines = promote(client, "2.0.1", runs_dir=runs)
    assert "no regressions" in lines
    assert client.labelled("production") == "2.0.1" and client.labelled("previous") == "2.0.0"
    assert promote(client, "2.0.1", runs_dir=runs) == ["coach 2.0.1 is already in production"]
    # an explicit pair of runs, one version each
    a = _summary(tmp_path / "a", {"2.0.1": 50})
    b = _summary(tmp_path / "b", {"2.0.0": 50})
    _, x, y = find_comparison("2.0.1", "2.0.0", [a, b])
    assert x["version"] == "2.0.1" and y["version"] == "2.0.0"
    with pytest.raises(RegistryError):
        find_comparison("2.0.0", "2.0.1", [a, b])


def test_rollback_swaps_production_and_previous(two_versions, tmp_path):
    client = FakeLangfuse()
    push(client)
    with pytest.raises(RegistryError, match="previous"):
        rollback(client)
    _summary(tmp_path / "runs" / "r", {"2.0.0": 55, "2.0.1": 55})
    promote(client, "2.0.1", runs_dir=tmp_path / "runs")
    rollback(client)
    assert client.labelled("production") == "2.0.0" and client.labelled("previous") == "2.0.1"
    rollback(client, to="2.0.1")
    assert client.labelled("production") == "2.0.1"


def test_coach_source_follows_the_label_and_falls_back(two_versions, caplog):
    client = FakeLangfuse()
    push(client)
    src = CoachSource(client)
    choice = src.current()
    assert choice.coach.version == "2.0.0" and choice.reason is None
    assert choice.prompt == {"name": "coach", "version": 2}
    client.update_prompt(name="coach", version=3, new_labels=["production"])
    assert src.current().coach.version == "2.0.1"

    def labelled(config, text=None):
        p = FakePrompt("coach", 9, text or CoachConfig.load().system, config, ["production"])
        client.prompts = [p]
        with caplog.at_level(logging.WARNING):
            return src.current()

    good = {"version": "2.0.0", "tools_fingerprint": tools_fingerprint()}
    assert labelled({**good, "version": "7.0.0"}).reason.endswith("this build does not have")
    assert "other tools" in labelled({**good, "tools_fingerprint": "000000000000"}).reason
    assert "names no coach version" in labelled({}).reason
    assert labelled(good, text="edited").coach.version == "2.0.0"
    assert "differs from the bundled" in caplog.text
    assert "using the bundled 2.0.0" in caplog.text


def test_coach_source_backs_off_when_langfuse_is_down():
    client = FakeLangfuse()
    client.get_prompt_error = TimeoutError("unreachable")
    src = CoachSource(client, retry_seconds=300)
    for _ in range(3):
        c = src.current()
        assert c.coach.version == coaches.DEFAULT_COACH_VERSION and "unreachable" in c.reason
    assert client.get_prompt_calls == 1
    assert CoachSource().current().reason is None  # no Langfuse at all: no complaint
    assert CoachSource(version="2.0.0").current().prompt is None


def test_four_handed_line_uses_its_own_prompt():
    assert prompt_name() == "coach" and prompt_name("four_handed") == "coach-4h"
    assert CoachSource(line="four_handed").current().coach.version == "4h-1.1.0"
    assert CoachSource(version="4h-1.0.0", line="four_handed").current().coach.line == (
        "four_handed"
    )
    c = CoachConfig.load("4h-1.0.0")
    config = {"version": "4h-1.0.0", "tools_fingerprint": tools_fingerprint("four_handed")}
    client = FakeLangfuse()
    client.create_prompt(name="coach-4h", prompt=c.system, config=config, labels=["production"])
    asked = []
    fetch = client.get_prompt
    client.get_prompt = lambda name, **kw: (asked.append(name), fetch(name, **kw))[1]
    choice = CoachSource(client, line="four_handed").current()
    assert asked == ["coach-4h"]
    assert choice.coach == c and choice.prompt == {"name": "coach-4h", "version": 1}
