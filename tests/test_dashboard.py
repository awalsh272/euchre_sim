import json
import re

import numpy as np
import pytest

from cardsim.analysis import dashboard, query
from cardsim.analysis.study import StudySpec, run_study
from cardsim.cli import main
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    game = TwoHandedEuchre()
    run_study(game, StudySpec(n_deals=6, n_samples=6, seed=3), out, run_id="a", workers=1)
    run_study(game, StudySpec(n_deals=4, n_samples=5, seed=40, pass_mode="omniscient"), out,
              run_id="b", workers=1)  # fmt: skip
    (out / "running").mkdir()  # a run still in progress: no manifest yet
    return out


def embedded(path):
    text = path.read_text()
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)
    return text, json.loads(m.group(1).replace("<\\/", "</"))


def test_dashboard_data_shape(results):
    d = dashboard.dashboard_data(results)
    assert sorted(r["run_id"] for r in d["runs"]) == ["a", "b"]
    assert d["skipped"] == []
    assert len(d["comparison"]) == 4
    run = next(r for r in d["runs"] if r["run_id"] == "a")
    assert run["manifest"]["n_deals"] == 6 and run["manifest"]["notes"]
    nd, ds = run["roles"]["non_dealer"], run["roles"]["dealer_stuck"]
    assert nd["n"] == ds["n"] == 6
    assert sum(o["count"] for o in nd["best_action"]) == 6
    assert "pass" not in [o["option"] for o in ds["best_action"]]
    assert ds["call_rate"]["rate"] == 1.0 and ds["threshold"] == [] and ds["pass_ev"] is None
    assert len(nd["threshold"]) == len(dashboard.DEFAULT_THRESHOLDS)
    for ref in ("best_strength", "best_call"):
        for feat in ("trumps", "bowers", "off_aces"):
            assert sum(g["n"] for g in nd["breakdown"][ref][feat]) == 6
    json.dumps(d, allow_nan=False)


def test_summary_matches_records(results):
    df = query.load_run("a", results)
    nd = query.apply_filters(df, decision_role="non_dealer")
    s = dashboard.role_summary(nd)
    assert s["call_rate"]["rate"] == pytest.approx((nd["best_action"] != "pass").mean())
    assert s["best_call"]["ev"] == pytest.approx(nd["best_call_ev"].mean())
    agree = (nd["heuristic_action"] == nd["best_action"]).mean()
    assert s["heuristic"]["agree_rate"] == pytest.approx(agree)
    lost = [r.best_ev - r[f"ev_{r.heuristic_action}"] for _, r in nd.iterrows()]
    assert s["heuristic"]["ev_lost"]["mean"] == pytest.approx(np.mean(lost))
    match = nd["best_call"] == nd["best_strength_suit"]
    assert s["strength_match"]["rate"] == pytest.approx(match.mean())
    assert s["strength_match"]["n_differ"] == int((~match).sum())


def test_threshold_curve_extremes(results):
    nd = query.apply_filters(query.load_run("a", results), decision_role="non_dealer")
    lo, hi = dashboard.threshold_curve(nd, [-1.0, 1e9])
    # t below every strength: always call the strongest suit; above: always pass.
    ev_strong = [r[f"ev_{r.best_strength_suit}"] for _, r in nd.iterrows()]
    assert lo["ev"] == pytest.approx(np.mean(ev_strong)) and lo["call_frac"] == 1.0
    assert hi["ev"] == pytest.approx(nd["ev_pass"].mean()) and hi["call_frac"] == 0.0
    assert hi["regret"] >= -1e-12 and lo["regret"] >= -1e-12


def test_cli_dashboard_writes_html(results, tmp_path, capsys):
    out = tmp_path / "dash.html"
    main(["dashboard", "--results-dir", str(results), "--out", str(out), "--json"])
    info = json.loads(capsys.readouterr().out)
    assert sorted(info["runs"]) == ["a", "b"] and info["out"] == str(out.resolve())
    text, data = embedded(out)
    assert text.startswith("<!DOCTYPE html>")
    assert "<script src" not in text and "http" not in text.split("</head>")[0]
    assert {r["run_id"] for r in data["runs"]} == {"a", "b"}


def test_default_out_and_refresh(tmp_path):
    game = TwoHandedEuchre()
    run_study(game, StudySpec(n_deals=2, n_samples=4), tmp_path, run_id="one", workers=1)
    main(["dashboard", "--results-dir", str(tmp_path)])
    _, data = embedded(tmp_path / "dashboard.html")
    assert [r["run_id"] for r in data["runs"]] == ["one"]
    run_study(game, StudySpec(n_deals=2, n_samples=4, seed=9), tmp_path, run_id="two",
              workers=1)  # fmt: skip
    main(["dashboard", "--results-dir", str(tmp_path)])
    _, data = embedded(tmp_path / "dashboard.html")
    # Same settings, disjoint seeds (0-1 and 9-10): pooled, and the pool comes first.
    assert data["runs"][0]["run_id"] == "one+two"
    assert {r["run_id"] for r in data["runs"]} == {"one+two", "one", "two"}
    pool = data["runs"][0]["manifest"]
    assert pool["n_deals"] == 4 and pool["pooled_from"] == ["one", "two"]


def test_empty_and_broken_runs(tmp_path):
    path, data = dashboard.write_dashboard(tmp_path)
    assert data["runs"] == [] and path.exists()
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text(
        json.dumps({"run_id": "broken", "kind": "bid_study", "created_at": "x"})
    )
    data = dashboard.dashboard_data(tmp_path)
    assert data["runs"] == [] and data["skipped"][0]["run_id"] == "broken"


def test_manifest_without_run_id_is_skipped_by_folder_name(tmp_path):
    run = tmp_path / "scripted_run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"kind": "playout_rules"}))
    data = dashboard.dashboard_data(tmp_path)
    assert data["skipped"] == [{"run_id": "scripted_run", "reason": "kind is 'playout_rules'"}]
    dashboard.render_html(data)  # JSON-safe: no NaN run ids
