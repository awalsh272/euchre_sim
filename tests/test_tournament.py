import json

import numpy as np
import pandas as pd
import pytest

from cardsim.analysis.four_handed.methods import THRESHOLD_VARIANTS, dd_deal_value, method_agents
from cardsim.analysis.match_value import hand_distribution, match_win_prob, match_win_table
from cardsim.analysis.tournament import (
    Match,
    cross_play,
    duplicate_pair,
    run_tournament,
    side_seats,
    summarize,
)
from cardsim.core.agents import RandomAgent
from cardsim.games.euchre.four_handed import FourHandedEuchre
from cardsim.games.euchre.four_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.agents import HeuristicAgent as Heuristic2
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

G4 = FourHandedEuchre()
H = HeuristicAgent()


def test_side_seats():
    assert side_seats(G4) == ([0, 2], [1, 3])
    assert side_seats(TwoHandedEuchre()) == ([0], [1])


def test_identical_deterministic_teams_score_exactly_zero():
    m = Match((H, H), (H, H), ("M0", "M0"), ("M0", "M0"))
    for seed in range(20):
        assert duplicate_pair(G4, m, seed)["score"] == 0.0
    h2 = Heuristic2()
    m2 = Match((h2,), (h2,), ("H",), ("H",))
    assert all(duplicate_pair(TwoHandedEuchre(), m2, s)["score"] == 0.0 for s in range(20))


def test_duplicate_pair_swaps_sides():
    r = RandomAgent()
    m = Match((H, H), (r, r), ("M0", "M0"), ("R", "R"))
    row = duplicate_pair(G4, m, 7, control=dd_deal_value)
    assert row["score"] == (row["a_g1"] + row["a_g2"]) / 2
    assert row["a_g1"] == row["a_pts_g1"] - row["b_pts_g1"]
    assert row["cv"] == dd_deal_value(G4, 7)


def test_random_team_loses_and_self_play_is_near_zero(tmp_path):
    r = RandomAgent()
    matches = [Match((H, H), (r, r), ("M0", "M0"), ("R", "R")),
               Match((r, r), (r, r), ("R", "R"), ("R", "R")),
               Match((H, H), (H, H), ("M0", "M0"), ("M0", "M0"))]  # fmt: skip
    run = run_tournament(G4, matches, 300, run_id="t", out_dir=tmp_path, workers=1,
                         control=dd_deal_value, progress=False)  # fmt: skip
    man = json.loads((run / "manifest.json").read_text())
    assert man["kind"] == "tournament" and man["game"] == "four_handed_euchre"
    summ = {s["label"]: s for s in json.loads((run / "summary.json").read_text())}
    win = summ["M0 vs R"]
    assert win["ppd"]["mean"] > 5 * win["ppd"]["se"]
    assert win["match_win"] > 0.9
    self_play = summ["R vs R"]["ppd"]
    assert abs(self_play["mean"]) < 3 * self_play["se"]
    # the control variate absorbs most of a single game's variance between heuristic bots
    assert summ["M0 vs M0"]["single"]["cv"]["var_ratio"] < 0.5
    assert summ["M0 vs M0"]["ppd"] == {"mean": 0.0, "se": 0.0}
    assert len(pd.read_csv(run / "pairs.csv")) == 900


def test_cross_play_cells():
    agents = {"A": H, "B": THRESHOLD_VARIANTS["H-pilot"], "C": THRESHOLD_VARIANTS["H-mid"]}
    cells = cross_play(agents, "A")
    assert len(cells) == 6
    assert {m.label for m in cells} >= {"A vs A", "B+C vs A", "C vs A"}
    assert all(m.group == "crossplay" for m in cells)


def test_summarize_paired_se():
    df = pd.DataFrame({"match": 0, "label": "X vs Y", "group": "head_to_head", "a": "X",
                       "b": "Y", "a_first": "X", "a_second": "X",
                       "score": [1.0, -1.0, 2.0, 0.0], "a_g1": [2, -2, 2, 0],
                       "a_g2": [0, 0, 2, 0], "cv": [1.0, -1.0, 0.5, 0.0],
                       "a_pts_g1": [2, 0, 2, 1], "b_pts_g1": [0, 2, 0, 1],
                       "a_pts_g2": [1, 1, 2, 1], "b_pts_g2": [1, 1, 0, 1]})  # fmt: skip
    (s,) = summarize(df)
    assert s["ppd"]["mean"] == pytest.approx(0.5)
    assert s["ppd"]["se"] == pytest.approx(np.std([1, -1, 2, 0], ddof=1) / 2)
    assert s["ppd_cv"]["beta"] is not None


def test_match_value():
    even = {(1, 0): 0.5, (0, 1): 0.5}
    assert match_win_prob(even) == pytest.approx(0.5)
    assert match_win_prob({(1, 0): 1.0}) == 1.0
    w = match_win_table({(1, 0): 0.6, (0, 2): 0.4})
    assert w.shape == (10, 10)
    assert w[9, 0] > w[0, 0] > w[0, 9]
    assert hand_distribution([(1, 0), (0, 0), (0, 2), (1, 0)]) == {(1, 0): 2 / 3, (0, 2): 1 / 3}
    with pytest.raises(ValueError):
        match_win_table({})


def test_dd_deal_value_is_centred():
    v = np.array([dd_deal_value(G4, s) for s in range(400)])
    assert abs(v.mean()) < 3 * v.std() / np.sqrt(len(v))


def test_method_agents():
    assert set(method_agents()) == {"M0", "M1", "M1-pilot"}
    assert set(method_agents("x.npz", thresholds=False)) == {"M0", "M1", "M2", "M3"}


def test_resume_skips_finished_tasks(tmp_path):
    r = RandomAgent()
    matches = [Match((H, H), (r, r), ("M0", "M0"), ("R", "R")),
               Match((r, r), (H, H), ("R", "R"), ("M0", "M0"))]  # fmt: skip
    kw = dict(out_dir=tmp_path, workers=1, chunk=10, progress=False)
    full = run_tournament(G4, matches, 40, run_id="full", **kw)
    assert not (full / "partial.jsonl").exists()
    # simulate a crash: keep the first three finished tasks plus a line cut short
    lines = []
    run_dir = tmp_path / "part"
    run_dir.mkdir()
    df = pd.read_csv(full / "pairs.csv")
    for mi, first in [(0, 0), (0, 10), (1, 20)]:
        rows = df[(df["match"] == mi) & df["seed"].between(first, first + 9)]
        lines.append(
            json.dumps(
                {"match": mi, "first_seed": first, "rows": rows.to_dict("records"), "elapsed": 1.0}
            )
        )
    (run_dir / "partial.jsonl").write_text("\n".join(lines) + '\n{"match": 1, "fir')
    resumed = run_tournament(G4, matches, 40, run_id="part", resume=True, **kw)
    assert not (resumed / "partial.jsonl").exists()
    a = pd.read_csv(full / "pairs.csv")
    b = pd.read_csv(resumed / "pairs.csv")
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(FileExistsError):
        run_tournament(G4, matches, 40, run_id="part", **kw)
