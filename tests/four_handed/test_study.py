import json
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from cardsim.analysis import dashboard, query
from cardsim.analysis.four_handed import dashboard as dash4
from cardsim.analysis.four_handed.study import OPTIONS, ROLES, deal_records, role_name
from cardsim.analysis.study import SCHEMA_VERSION, StudySpec, run_study
from cardsim.cli import main
from cardsim.games.euchre.four_handed.agents import HeuristicAgent
from cardsim.games.euchre.four_handed.config import FourHandedEuchreConfig
from cardsim.games.euchre.four_handed.game import PASS, FourHandedEuchre
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre
from cardsim.variants import get_variant

GAME4 = "four_handed_euchre"


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results4")
    four = FourHandedEuchre()
    run_study(four, StudySpec(n_deals=4, n_samples=6, seed=0, game=GAME4), out, run_id="f1",
              workers=1)  # fmt: skip
    run_study(four, StudySpec(n_deals=3, n_samples=6, seed=4, game=GAME4), out, run_id="f2",
              workers=1)  # fmt: skip
    run_study(TwoHandedEuchre(), StudySpec(n_deals=3, n_samples=5, seed=0), out, run_id="t1",
              workers=1)  # fmt: skip
    return out


def test_variant_roles_match_study():
    assert get_variant("four_handed").roles == ROLES


def test_deal_records_cover_every_role_in_order():
    spec = StudySpec(n_deals=1, n_samples=4, seed=11, game=GAME4)
    game = FourHandedEuchre()
    recs = deal_records(({}, spec, 0))
    assert [r["decision_role"] for r in recs] == list(ROLES)
    assert [r["round"] for r in recs] == [1] * 4 + [2] * 4
    assert [r["position"] for r in recs] == [1, 2, 3, 4] * 2
    # 'reached': every earlier seat's heuristic bid is a pass.
    state = game.new_state(np.random.default_rng(11))
    reached, bot = True, HeuristicAgent()
    for rec in recs:
        assert rec["reached"] == int(reached) and rec["player"] == state.to_act
        assert rec["decision_role"] == role_name(state)
        assert rec["heuristic_action"] in OPTIONS
        if PASS in game.legal_actions(state):
            reached = reached and bot.bid(game, state) == PASS
            state = game.apply(state, PASS)
    up = recs[0]["up_suit"]
    for rec in recs[:4]:  # round 1: order up or pass
        assert np.isfinite(rec["ev_order_up"]) and np.isfinite(rec["ev_pass"])
        assert np.isnan(rec[f"ev_{up}"]) and rec["bid_suit"] == up
    for rec in recs[4:]:  # round 2: any other suit; the stuck dealer may not pass
        assert np.isnan(rec["ev_order_up"]) and np.isnan(rec[f"ev_{up}"])
        assert rec["bid_suit"] != up
    assert np.isnan(recs[-1]["ev_pass"]) and recs[-1]["best_action"] != "pass"
    for rec in recs:
        assert rec["best_call"] != "pass"
        assert rec["best_ev"] == pytest.approx(rec[f"ev_{rec['best_action']}"])
        assert 0 <= rec["p_win_pass"] <= 1 or np.isnan(rec["p_win_pass"])


def test_no_stick_the_dealer_has_seven_roles():
    spec = StudySpec(n_deals=1, n_samples=3, seed=2, game=GAME4)
    cfg = {"stick_the_dealer": False}
    game = FourHandedEuchre(FourHandedEuchreConfig(**cfg))
    recs = deal_records((cfg, spec, 0))
    assert len(recs) == 8 and recs[-1]["decision_role"] == "r2_dealer_stuck"
    assert np.isfinite(recs[-1]["ev_pass"])  # the dealer may pass here
    assert game.config.stick_the_dealer is False


def test_run_study_four_handed(results):
    man = query.load_manifest("f1", results)
    assert man["game"] == GAME4 and man["schema_version"] == SCHEMA_VERSION == "1.3"
    assert man["worlds"] == "uniform" and man["roles"] == list(ROLES)
    assert "bid_count>=12" in man["heuristic_rule"] and man["notes"]
    df = query.load_run("f1", results)
    assert len(df) == man["n_records"] == 32
    assert sorted(df["decision_role"].unique()) == sorted(ROLES)


def test_run_study_checks_game():
    with pytest.raises(ValueError, match="does not match"):
        run_study(FourHandedEuchre(), StudySpec(n_deals=1), "unused")
    with pytest.raises(ValueError, match="pass_mode"):
        run_study(FourHandedEuchre(), StudySpec(n_deals=1, game=GAME4, pass_mode="nested"),
                  "unused")  # fmt: skip


def test_parallel_matches_serial(tmp_path):
    spec = StudySpec(n_deals=2, n_samples=4, seed=7, game=GAME4)
    game = FourHandedEuchre()
    a = pd.read_csv(run_study(game, spec, tmp_path, run_id="a", workers=1) / "records.csv")
    b = pd.read_csv(run_study(game, spec, tmp_path, run_id="b", workers=2) / "records.csv")
    pd.testing.assert_frame_equal(a, b)


def test_list_runs_and_pooling_by_game(results):
    assert set(query.list_runs(results)["run_id"]) == {"f1", "f2", "t1"}
    assert set(query.list_runs(results, game=GAME4)["run_id"]) == {"f1", "f2"}
    assert set(query.list_runs(results, game="two_handed_euchre")["run_id"]) == {"t1"}
    assert len(query.load_pooled("f1+f2", results)) == 7 * 8
    with pytest.raises(ValueError, match="different games"):
        query.load_pooled("f1+t1", results)


def test_dashboard_data_four_handed(results):
    d = dashboard.dashboard_data(results, variant="four_handed")
    assert d["variant"] == "four_handed" and d["roles"] == list(ROLES)
    ids = [r["run_id"] for r in d["runs"]]
    assert ids[0] == "f1+f2" and set(ids) == {"f1+f2", "f1", "f2"}  # pooled first
    pool = d["runs"][0]
    assert pool["manifest"]["n_deals"] == 7 and pool["manifest"]["worlds"] == "uniform"
    r1 = pool["roles"]["r1_seat1"]
    assert r1["n"] == 7 and sum(k["count"] for k in r1["best_kind"]) == 7
    th = r1["threshold"]
    assert th["heuristic_t"] == 12 and th["curve"] and th["best"]
    assert sum(c["n"] for c in th["by_count"]) == 7
    assert pool["roles"]["r2_seat1"]["threshold"]["heuristic_t"] == 11
    stuck = pool["roles"]["r2_dealer_stuck"]
    assert stuck["threshold"]["curve"] == [] and stuck["all"]["pass_ev"] is None
    assert [k["option"] for k in stuck["best_kind"]] == ["call", "alone"]
    assert r1["n_reached"] == 7  # nobody bids before seat 1
    json.dumps(d, allow_nan=False)
    # Two-handed data never includes four-handed runs.
    two = dashboard.dashboard_data(results)
    assert [r["run_id"] for r in two["runs"]] == ["t1"] and "variant" not in two


def test_count_curve_matches_records(results):
    df = query.load_pooled("f1+f2", results)
    sub = df[df["decision_role"] == "r1_seat2"]
    c = dash4.count_curve(sub, thresholds=[0, 100])
    assert c["curve"][0]["ev"] == pytest.approx(sub["ev_order_up"].mean())
    assert c["curve"][1]["ev"] == pytest.approx(sub["ev_pass"].mean())
    assert c["curve"][1]["call_frac"] == 0


def test_render_four_handed_page(results, tmp_path, capsys):
    main(["dashboard", "--results-dir", str(results), "--variant", "four_handed", "--json"])
    info = json.loads(capsys.readouterr().out)
    text = (results / "dashboard_four_handed.html").read_text()
    assert info["out"].endswith("dashboard_four_handed.html")
    assert "<h1>Four-handed bidding studies</h1>" in text and "Call rates by seat" in text
    assert "function thresholdChart" in text and "__" not in text.replace("__proto", "")
    main(["dashboard", "--results-dir", str(results), "--json"])
    two = (results / "dashboard.html").read_text()
    assert "<h1>Bidding studies</h1>" in two and "Call rates by seat" not in two


def test_list_runs_cli_filters_by_game(results, capsys):
    main(["list-runs", "--results-dir", str(results), "--game", GAME4, "--json"])
    assert {r["run_id"] for r in json.loads(capsys.readouterr().out)} == {"f1", "f2"}


def test_dashboard_route_follows_variant(results):
    from cardsim.web.four_handed import FourHandedWebGame
    from cardsim.web.server import make_server
    from cardsim.web.two_handed import WebGame
    from cardsim.web.variants import VariantGames

    vg = VariantGames({"two_handed": lambda: WebGame(seed=1, samples=10),
                       "four_handed": lambda: FourHandedWebGame(seed=2, samples=10,
                                                                bot="heuristic")})  # fmt: skip
    srv = make_server(vg, port=0, results_dir=str(results))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(url + path) as r:
            return r.read().decode()

    def post(path, body):
        req = urllib.request.Request(url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(req) as r:
            return r.read()

    try:
        assert "<h1>Bidding studies</h1>" in get("/dashboard")
        page = get("/dashboard?variant=four_handed")
        assert "<h1>Four-handed bidding studies</h1>" in page
        assert 'href="/dashboard?variant=four_handed" class="active"' in page
        assert "<h1>Bidding studies</h1>" in get("/dashboard?variant=nope")
        post("/api/variant", {"variant": "four_handed"})
        assert "<h1>Four-handed bidding studies</h1>" in get("/dashboard")
        assert "<h1>Bidding studies</h1>" in get("/dashboard?variant=two_handed")
    finally:
        srv.shutdown()
        srv.server_close()
