from fake_langfuse import FakeLangfuse

from cardsim.assistant import ScriptedBackend
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.evals import CoachRun, load_cases, run_suite
from cardsim.assistant.langfuse_evals import DATASET, item_id, upload_cases, upload_run

SETUP_ARGS = {"seat": 0, "dealer": 1, "hand": "JH JD AH 9C", "up": "KH QS TD AC",
              "opp_up": "AS KS 9H JC"}  # fmt: skip
CASES = """
[[case]]
id = "setup"
tags = ["setup"]
[[case.turn]]
user = "Set it up."
[[case.turn]]
user = "What should I do?"
[case.turn.expect]
tools = ["get_advice"]

[[case]]
id = "chat"
[[case.turn]]
user = "Hello"
"""


def test_upload_cases_syncs_and_archives(tmp_path):
    f = tmp_path / "cases.toml"
    f.write_text(CASES)
    client = FakeLangfuse()
    lines = upload_cases(client, f)
    assert lines[0] == f"created dataset {DATASET}"
    items = client.datasets[DATASET]
    assert set(items) == {item_id("setup"), item_id("chat")}
    it = items[item_id("setup")]
    assert it.input["messages"] == ["Set it up.", "What should I do?"]
    assert it.expected_output["turns"][1] == {"tools": ["get_advice"]}
    assert it.metadata == {"case": "setup", "tags": ["setup"]}
    f.write_text(CASES.split('[[case]]\nid = "chat"')[0])
    lines = upload_cases(client, f)
    assert items[item_id("chat")].status == "ARCHIVED" and any("archived" in x for x in lines)
    assert upload_cases(client, f) == [f"synced 1 cases to {DATASET}"]  # archived once


def test_upload_run_records_one_experiment_per_coach(tmp_path):
    f = tmp_path / "cases.toml"
    f.write_text(CASES)
    cases = load_cases(f)
    coach = CoachConfig.load()
    scripts = {
        "setup": [[("start_hand", SETUP_ARGS)], "Done.", [("get_advice", {})], "Call diamonds."],
        "chat": ["Hi."],
    }

    def make(cr):
        # each conversation gets the script of its case, in submission order
        make.n += 1
        return ScriptedBackend(list(scripts[cases[(make.n - 1) % 2].id]))

    make.n = 0
    folder, summary = run_suite(cases, [CoachRun(coach)], repeats=2, out_dir=tmp_path,
                                samples=10, jobs=1, make=make)  # fmt: skip
    client = FakeLangfuse()
    lines = upload_run(client, folder, f)
    (exp,) = client.experiments
    assert exp["name"] == f"{coach.version} {coach.model}/{coach.effort}"
    assert exp["metadata"]["fingerprint"] == coach.fingerprint()
    assert len(exp["results"]) == 4
    assert sorted((r.output["case"], r.output["repeat"]) for r in exp["results"]) == [
        ("chat", 0), ("chat", 1), ("setup", 0), ("setup", 1)]  # fmt: skip
    for r in exp["results"]:
        scores = {e.name: e.value for e in r.evaluations}
        assert scores["case_passed"] == float(r.output["passed"]) and "cost_usd" in scores
    (rate,) = exp["run_evaluations"]
    assert rate.name == "case_pass_rate"
    assert rate.value == summary["coaches"][coach.version]["case_runs"]["rate"]
    # each conversation was replayed as spans: one per turn, tools beneath
    replayed = [r for r in client.roots if r.name == "experiment-item-run"]
    turns = [t for r in replayed for t in r.children]
    assert len(turns) == 2 * 2 + 2 * 1
    assert any(c.name == "get_advice" for t in turns for c in t.children)
    assert any("example.invalid" in x for x in lines) and client.flushed
