import json

import numpy as np
import pytest

from cardsim.analysis import dashboard, query
from cardsim.analysis.study import StudySpec, run_study
from cardsim.analysis.two_handed import guides
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    run_study(TwoHandedEuchre(), StudySpec(n_deals=60, n_samples=4), out, run_id="g", workers=1)
    return out


def test_suit_features_known_hand():
    import pandas as pd

    row = {"hand": "JD JH AD KS", "up": "QD 9D TC AC", "opp_up": "AS KH 9S QC"}
    row.update({f"strength_{s}": 0.0 for s in guides.SUITS})
    row.update({f"ev_{s}": 0.0 for s in guides.SUITS})
    long = guides.suit_features(pd.DataFrame([row])).set_index("suit")
    d = long.loc["diamonds"]
    # JD is the right bower, JH the left
    assert (d.trumps, d.right, d.left, d.trump_ace, d.low_trumps) == (5, 1, 1, 1, 2)
    assert (d.off_aces, d.voids, d.opp_trumps) == (1, 1, 0)  # AC; no hearts left (JH is trump)
    h = long.loc["hearts"]
    assert (h.trumps, h.right, h.left, h.opp_trumps) == (2, 1, 1, 1)  # JH, JD; bot shows KH


def test_guides_are_json_safe_and_consistent(study):
    df = query.load_run("g", study)
    nd = df[df["decision_role"] == "non_dealer"].reset_index(drop=True)
    call = guides.call_guide(nd)
    assert call["weights"][0]["feature"] == "trumps" and call["weights"][0]["points"] == 3
    assert sum(r["n"] for r in call["by_total"]) == len(nd) == call["n"]
    assert [r["t"] for r in call["thresholds"]] == [call["threshold"] + d for d in (-1, 0, 1)]
    assert sum(c["n"] for row in call["chart"] for c in row["cells"].values()) == len(nd)
    suit = guides.suit_guide(nd)
    assert len(suit["weights"]) == len(guides.FEATURES) and 0 <= suit["picks_best"] <= 1
    json.dumps({"call": call, "suit": suit}, allow_nan=False)


def test_count_rule_recovers_a_planted_rule():
    rng = np.random.default_rng(0)
    import pandas as pd

    X = pd.DataFrame({c: rng.integers(0, 4, 4000) for c in guides.COUNT_COLS})
    X["gain"] = 0.5 * X["trumps"] + 0.5 * X["voids"] - 0.5 * X["opp_trumps"] - 1.6
    weights, t = guides.count_rule(X, unit=2)
    assert dict(zip(guides.COUNT_COLS, weights, strict=True)) == {
        "trumps": 2,
        "right": 0,
        "left": 0,
        "off_aces": 0,
        "voids": 2,
        "opp_trumps": -2,
    }
    assert t == 7  # 2 * 1.6 / 0.5 = 6.4, so totals of 7 and up gain


def test_dashboard_adds_guides_above_min_deals(study, monkeypatch):
    assert dashboard.run_summary("g", study)["guides"] is None  # 60 deals < 1000
    monkeypatch.setattr(dashboard, "GUIDE_MIN_DEALS", 50)
    g = dashboard.run_summary("g", study)["guides"]
    assert g["call"]["n"] == 60 and set(g["suit"]) == {"non_dealer", "dealer_stuck"}
    assert "Player guides" in dashboard._JS


def test_runs_record_their_heuristic_and_pool_only_with_their_own(study, tmp_path):
    import shutil

    from cardsim.analysis.query import list_runs
    from cardsim.games.euchre.two_handed.agents import HeuristicAgent

    assert dashboard.run_summary("g", study)["manifest"]["heuristic_rule"] == (
        HeuristicAgent().rule_name
    )
    # A copy with later seeds pools; with an old (strength-rule) manifest it does not.
    for rid, seed, rule in (("a", 0, None), ("b", 100, None), ("c", 200, "legacy")):
        shutil.copytree(study / "g", tmp_path / rid)
        man = json.loads((tmp_path / rid / "manifest.json").read_text())
        man.update(run_id=rid, seed=seed)
        if rule == "legacy":
            del man["heuristic_rule"]
        (tmp_path / rid / "manifest.json").write_text(json.dumps(man))
    assert dashboard.pooled_groups(list_runs(tmp_path), tmp_path) == ["a+b"]
