"""The coach eval runner, with scripted backends (no model calls)."""

import json

import pytest

from cardsim.assistant import CoachConfig, ScriptedBackend
from cardsim.assistant.backends import Usage
from cardsim.assistant.evals import (
    DEFAULT_CASES,
    Case,
    CoachRun,
    compare,
    load_cases,
    rescore,
    run_case,
    run_suite,
    wilson,
)
from cardsim.assistant.scorers import EXPECT_KEYS

SETUP_ARGS = {"seat": 0, "dealer": 1, "hand": "JH JD AH 9C", "up": "KH QS TD AC",
              "opp_up": "AS KS 9H JC"}  # fmt: skip
SETUP = "My hand is JH JD AH 9C, face-up KH QS TD AC, opponent AS KS 9H JC. Set it up."


def test_case_file_loads_and_uses_known_expectations():
    cases = load_cases(DEFAULT_CASES)
    assert len(cases) == 14 and len({c.id for c in cases}) == 14
    for c in cases:
        assert c.turns and all("{" not in t["user"] for t in c.turns), c.id
        for t in c.turns:
            assert set(t["expect"]) <= EXPECT_KEYS, (c.id, t["expect"])
    lead = next(c for c in cases if c.id == "reviews-a-past-lead")
    assert len(lead.turns) == 4  # three prelude turns, then the question
    assert [c.id for c in load_cases(DEFAULT_CASES, ["read-only"])] == [
        "web-coach-reviews-a-play",
        "web-coach-reviews-the-hand",
    ]


def _setup_case():
    return Case("setup", [
        {"user": SETUP, "expect": {"state": {"your_table_tops": ["KH", "QS", "TD", "AC"]}}},
        {"user": "What should I do?", "expect": {"tools": ["get_advice"], "events": []}},
    ])  # fmt: skip


def test_run_case_scores_a_good_and_a_bad_coach():
    coach = CoachConfig.load()
    good = ScriptedBackend([[("start_hand", SETUP_ARGS)], "Done.", [("get_advice", {})],
                            "Call diamonds."], usage_per_call=Usage(1000, 100, calls=1),
                           model="claude-haiku-5-5")  # fmt: skip
    run = run_case(_setup_case(), coach, good, samples=10)
    assert run.passed, run.failures()
    assert run.turns[1].earlier_tools == ["start_hand"] and run.turns[1].cost_usd > 0
    assert run.turns[0].table_before is None and run.turns[1].table_before is not None

    # Records a card the player never named, and a bid it only recommended.
    bad_args = {**SETUP_ARGS, "hand": "JH JD AH QC"}
    advise_and_record = [("get_advice", {}), ("record_bid", {"bid": "diamonds"})]
    bad = ScriptedBackend([[("start_hand", bad_args)], "Done.", advise_and_record, "ok"])
    run = run_case(_setup_case(), coach, bad, samples=10)
    assert not run.passed
    fails = "\n".join(run.failures())
    assert "records_only_named_cards" in fails and "QC" in fails
    assert "expect.state" not in fails
    assert "expect.events" not in fails  # the bid guard refused the recommended bid


def test_run_case_starts_from_a_table_and_actions():
    case = Case("ro", [{"user": "Was leading JD right?", "expect": {"tools": ["review_play"],
                                                                   "events_unchanged": True}}],
                read_only=True, table=SETUP_ARGS,
                actions=[["bid", "diamonds"], ["play", "JD"]])  # fmt: skip
    backend = ScriptedBackend([[("review_play", {}), ("record_play", {"card": "9H"})], "Fine."])
    run = run_case(case, CoachConfig.load(), backend, samples=10)
    fails = run.failures()
    assert fails == ["turn 1: read_only_respected: tried ['record_play']"]


def test_run_case_records_a_crash():
    class Broken(ScriptedBackend):
        def complete(self):
            raise RuntimeError("API down")

    run = run_case(_setup_case(), CoachConfig.load(), Broken([]))
    assert not run.passed and run.error == "RuntimeError: API down"


def test_suite_summary_and_compare(tmp_path):
    coach = CoachConfig.load()
    scripts = {
        "good": [[("start_hand", SETUP_ARGS)], "Done.", [("get_advice", {})], "Call diamonds."],
        "bad": [[("start_hand", SETUP_ARGS)], "Done.", "Call diamonds."],  # no advice
    }
    runs = {"good": CoachRun(coach), "bad": CoachRun(coach, effort="high")}
    which = {id(v): k for k, v in runs.items()}
    folder, summary = run_suite(
        [_setup_case()], list(runs.values()), repeats=3, out_dir=tmp_path, samples=10,
        jobs=2, make=lambda cr: ScriptedBackend(list(scripts[which[id(cr)]])),
    )  # fmt: skip
    good, bad = (
        summary["coaches"][coach.version],
        summary["coaches"][f"{coach.version}@{coach.model}/high"],
    )
    assert good["case_runs"]["rate"] == 1 and bad["case_runs"]["rate"] == 0
    assert bad["scorers"]["expect.tools"]["passed"] == 0
    assert good["fingerprint"] != bad["fingerprint"]
    lines = (folder / "turns.jsonl").read_text().splitlines()
    assert len(lines) == 2 * 3 * 2 and json.loads(lines[0])["data"]["message"]
    res = compare(good, bad)
    assert "cases passed" in res["regressions"] and "scorer expect.tools" in res["regressions"]
    assert compare(good, good)["regressions"] == []
    with pytest.raises(ValueError, match="same coach twice"):
        run_suite([_setup_case()], [CoachRun(coach), CoachRun(coach)], out_dir=tmp_path)


def test_rescore_reads_a_saved_run(tmp_path, monkeypatch):
    coach = CoachConfig.load()
    script = [[("start_hand", SETUP_ARGS)], "Done.", [("get_advice", {})], "Call diamonds."]
    folder, summary = run_suite([_setup_case()], [CoachRun(coach)], repeats=2,
                                out_dir=tmp_path, samples=10,
                                make=lambda cr: ScriptedBackend(list(script)))  # fmt: skip
    cases_file = tmp_path / "cases.toml"
    cases_file.write_text(
        '[[case]]\nid = "setup"\n[[case.turn]]\nuser = "x"\n'
        '[[case.turn]]\nuser = "y"\n[case.turn.expect]\ntools = ["record_bid"]\n'
    )
    again = rescore(folder, cases_file)
    assert summary["coaches"][coach.version]["case_runs"]["rate"] == 1
    assert again["coaches"][coach.version]["case_runs"]["rate"] == 0  # the new expectation fails
    assert again["skipped"] == [] and (folder / "summary.rescored.json").exists()


def test_wilson():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == pytest.approx(1.0)
