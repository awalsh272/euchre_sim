import json

import numpy as np
import pandas as pd
import pytest

from cardsim.analysis import query
from cardsim.analysis.play import recommend_play
from cardsim.analysis.study import SCHEMA_VERSION, StudySpec, decision_record, run_study
from cardsim.analysis.two_handed.bidding import evaluate_bid
from cardsim.analysis.two_handed.features import OPTION_NAMES, hand_features
from cardsim.cli import main
from cardsim.core.simulate import run_many
from cardsim.games.euchre.rules import EUCHRE_SPEC as S
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, PIMCAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS, Phase, TwoHandedEuchre

SPEC = {"hand": "JH JD AH 9C", "up": "KH TS QD 9S", "opp_up": "AS KC 9H TD"}


def deal(seed=7, dealer=0, game=None):
    game = game or TwoHandedEuchre()
    return game, game.new_state(np.random.default_rng(seed), dealer=dealer)


# ----------------------------------------------------------------- features
def test_hand_features():
    st = query.hand_state(SPEC)
    f = hand_features(st, st.to_act)
    assert f["hand"] == "9C JD JH AH"
    assert f["trumps_hearts"] == 4  # JH, JD (left), AH, KH
    assert (f["right_hearts"], f["left_hearts"]) == (1, 1)
    assert f["off_aces_hearts"] == 0
    assert f["opp_trumps_hearts"] == 1  # 9H
    assert f["right_diamonds"] == 1 and f["left_diamonds"] == 1
    assert f["best_strength_suit"] == "hearts"


# ------------------------------------------------------------------ bidding
def test_evaluate_bid_options_and_metrics():
    game, st = deal()
    ev = evaluate_bid(game, st, n_samples=20, seed=0)
    assert ev.role == "non_dealer" and ev.player == 1
    assert list(ev.options) == list(OPTION_NAMES)
    for a in ev.options.values():
        m = a.metrics
        assert m["make"].mean + m["euchred"].mean == pytest.approx(1.0)
        assert m["ev"].n == 20
    d = ev.to_dict()
    assert d["best"] in OPTION_NAMES and d["notes"]
    json.dumps(d)


def test_evaluate_bid_stuck_dealer_has_no_pass():
    game, st = deal()
    ev = evaluate_bid(game, game.apply(st, PASS), n_samples=10, seed=0)
    assert ev.role == "dealer_stuck" and ev.player == 0
    assert list(ev.options) == list(OPTION_NAMES[:4])


def test_omniscient_dealer_makes_passing_worse():
    # Same seed -> same worlds; an omniscient dealer is never worse for the dealer.
    game, st = deal(seed=11)
    heur = evaluate_bid(game, st, pass_mode="heuristic", n_samples=30, seed=3)
    omni = evaluate_bid(game, st, pass_mode="omniscient", n_samples=30, seed=3)
    for name in OPTION_NAMES[:4]:
        assert heur.options[name].metrics["ev"].mean == omni.options[name].metrics["ev"].mean
    assert omni.options["pass"].metrics["ev"].mean <= heur.options["pass"].metrics["ev"].mean


def test_heuristic_dealer_suit_rule():
    # Seed where the stuck dealer's linear and suit_strength picks differ on the true deal.
    from cardsim.games.euchre.two_handed.agents import pick_suit

    game = TwoHandedEuchre()
    for seed in range(500):
        st = game.new_state(np.random.default_rng(seed))
        d = st.dealer
        if pick_suit(st, d, "dealer") != pick_suit(st, d, "dealer", "strength"):
            break
    # Dealer cards are hidden from the non-dealer, so the worlds differ; the pass value
    # must still depend on the rule, and the note must name it.
    lin = evaluate_bid(game, st, n_samples=40, seed=1)
    old = evaluate_bid(game, st, n_samples=40, seed=1, suit_rule="strength")
    assert lin.options["pass"].metrics["ev"].mean != old.options["pass"].metrics["ev"].mean
    assert lin.options["hearts"].metrics["ev"].mean == old.options["hearts"].metrics["ev"].mean
    assert "linear suit rule" in lin.notes[0] and "suit_strength" in old.notes[0]
    with pytest.raises(ValueError, match="suit_rule"):
        evaluate_bid(game, st, n_samples=4, suit_rule="vibes")


def test_nested_pass_mode_runs():
    game, st = deal()
    ev = evaluate_bid(game, st, pass_mode="nested", n_samples=4, nested_samples=4, seed=0)
    assert ev.options["pass"].metrics["ev"].n == 4
    assert "inner PIMC" in ev.notes[0]


def test_backends_agree_on_bid():
    game, st = deal(seed=2)
    a = evaluate_bid(game, st, n_samples=6, seed=5, backend="numba").to_dict()
    b = evaluate_bid(game, st, n_samples=6, seed=5, backend="python").to_dict()
    assert a["options"] == b["options"]


def test_no_stick_the_dealer_dealer_may_pass():
    game = TwoHandedEuchre(TwoHandedEuchreConfig(stick_the_dealer=False))
    _, st = deal(game=game)
    ev = evaluate_bid(game, game.apply(st, PASS), n_samples=5, seed=0)
    assert ev.options["pass"].metrics["ev"].mean == 0.0


def test_evaluate_bid_errors():
    game, st = deal()
    with pytest.raises(ValueError):
        evaluate_bid(game, st, player=st.dealer)
    with pytest.raises(ValueError):
        evaluate_bid(game, st, pass_mode="psychic")
    played = game.apply(st, CALL_BASE + 2)
    with pytest.raises(ValueError):
        evaluate_bid(game, played)


# --------------------------------------------------------------------- play
def test_recommend_play_late_hand():
    game, st = deal(seed=3)
    agent, rng = HeuristicAgent(), np.random.default_rng(0)
    while st.phase != Phase.PLAY or sum(st.tricks_won) < 8:
        st = game.apply(st, agent.act(game, st, rng))
    rec = recommend_play(game, st)
    assert rec.result.mode == "exhaustive"
    assert {S.parse(n) for n in rec.cards} == set(game.legal_actions(st))
    assert rec.best() in rec.cards
    json.dumps(rec.to_dict())
    with pytest.raises(ValueError):
        recommend_play(game, deal()[1])


# -------------------------------------------------------------------- study
@pytest.fixture(scope="module")
def study_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    game = TwoHandedEuchre()
    spec = StudySpec(n_deals=3, seed=40, n_samples=8)
    run_dir = run_study(game, spec, out, run_id="r1", workers=1)
    return game, spec, out, run_dir


def test_study_outputs(study_run):
    game, spec, out, run_dir = study_run
    man = json.loads((run_dir / "manifest.json").read_text())
    assert man["schema_version"] == SCHEMA_VERSION
    assert man["n_records"] == 6 and man["n_deals"] == 3 and man["seed"] == 40
    assert man["config"]["tricks_to_make"] == 7
    for key in ("git_sha", "cardsim_version", "numba_version", "notes", "pass_mode"):
        assert key in man
    assert man["suit_rule"] == "linear"
    assert man["heuristic_rule"] == "count>=11 in the linear suit"
    df = pd.read_csv(run_dir / "records.csv")
    calls = df[df["heuristic_action"] != "pass"]
    assert (calls["heuristic_action"] == calls["linear_suit"]).all()
    df = pd.read_csv(run_dir / "records.csv")
    assert list(df.columns) == man["columns"]
    assert sorted(df["decision_role"].value_counts().to_dict().items()) == [
        ("dealer_stuck", 3),
        ("non_dealer", 3),
    ]
    stuck = df[df["decision_role"] == "dealer_stuck"]
    assert stuck["ev_pass"].isna().all()
    assert (stuck["best_action"] != "pass").all()
    with pytest.raises(FileExistsError):
        run_study(game, spec, out, run_id="r1", workers=1)


def test_study_record_is_reproducible(study_run):
    game, spec, out, _ = study_run
    df = query.load_run("r1", out)
    row = df[(df["deal_index"] == 1) & (df["decision_role"] == "non_dealer")].iloc[0]
    st = game.new_state(np.random.default_rng(41))
    rec = decision_record(game, st, spec, 1, 41)
    assert rec["ev_hearts"] == pytest.approx(row["ev_hearts"])
    assert rec["best_action"] == row["best_action"]


def test_study_parallel_matches_serial(tmp_path):
    game = TwoHandedEuchre()
    spec = StudySpec(n_deals=2, seed=9, n_samples=5)
    a = pd.read_csv(run_study(game, spec, tmp_path, run_id="a", workers=1) / "records.csv")
    b = pd.read_csv(run_study(game, spec, tmp_path, run_id="b", workers=2) / "records.csv")
    pd.testing.assert_frame_equal(a, b)


# -------------------------------------------------------------------- query
def test_list_and_filters(study_run):
    _, _, out, _ = study_run
    runs = query.list_runs(out)
    assert list(runs["run_id"]) == ["r1"]
    df = query.load_run("r1", out)
    nd = query.apply_filters(df, decision_role="non_dealer")
    assert len(nd) == 3
    assert len(query.apply_filters(df, deal_index=(1, None))) == 4
    assert len(query.apply_filters(df, deal_index=[0, 2])) == 4
    assert len(query.apply_filters(df, deal_index=lambda s: s == 0)) == 2
    with pytest.raises(KeyError):
        query.apply_filters(df, nope=1)


def test_call_success_rate(study_run):
    _, _, out, _ = study_run
    res = query.call_success_rate("r1", results_dir=out, decision_role="dealer_stuck")
    assert res["n"] == 3 and res["call_rate"] == 1.0
    assert 0.0 <= res["p_make"] <= 1.0
    assert sum(res["chosen"].values()) == 3
    hearts = query.call_success_rate("r1", "hearts", results_dir=out)
    assert hearts["chosen"] == {"hearts": 6}
    assert query.call_success_rate("r1", results_dir=out, deal_index=99) == {
        "n": 0,
        "option": "best_call",
    }
    with pytest.raises(ValueError):
        query.call_success_rate("r1", "bogus", results_dir=out)


def test_hand_state_roles_and_validation():
    st = query.hand_state(SPEC)
    assert st.phase == Phase.BID_NON_DEALER and st.to_act == 1
    assert st.hands[1] == sum(1 << S.parse(n) for n in SPEC["hand"].split())
    stuck = query.hand_state({**SPEC, "role": "dealer_stuck"})
    assert stuck.phase == Phase.BID_DEALER and stuck.to_act == 0
    with pytest.raises(ValueError):
        query.hand_state({**SPEC, "up": "JH TS QD 9S"})
    with pytest.raises(ValueError):
        query.hand_state({**SPEC, "role": "kibitzer"})


def test_best_call_for_stored_and_fresh(study_run, tmp_path):
    _, _, out, _ = study_run
    row = query.load_run("r1", out).iloc[0]
    spec = {k: row[k] for k in ("hand", "up", "opp_up")}
    spec["role"] = row["decision_role"]
    stored = query.best_call_for(spec, results_dir=out)
    assert stored["source"] == "stored" and stored["run_id"] == "r1"
    assert stored["best"] == row["best_action"]
    fresh = query.best_call_for(SPEC, results_dir=tmp_path, n_samples=6)
    assert fresh["source"] == "fresh"
    assert set(fresh["options"]) == set(OPTION_NAMES)


# ---------------------------------------------------------------------- cli
def run_cli(capsys, *argv):
    main(list(argv))
    return json.loads(capsys.readouterr().out)


def test_cli_simulate(capsys):
    out = run_cli(capsys, "simulate", "--n", "20", "--json")
    assert out["hands"] == 20 and len(out["mean_points"]) == 2
    out = run_cli(capsys, "simulate", "--n", "3", "--agents", "random", "--hands", "--json")
    assert len(out["hands"]) == 3


def test_cli_analyze_deal(capsys):
    out = run_cli(capsys, "analyze-deal", "--seed", "3", "--samples", "5", "--json")
    assert out["role"] == "non_dealer" and set(out["options"]) == set(OPTION_NAMES)
    out = run_cli(capsys, "analyze-deal", "--hand", SPEC["hand"], "--up", SPEC["up"],
                  "--opp-up", SPEC["opp_up"], "--role", "dealer_stuck", "--samples", "5",
                  "--json")  # fmt: skip
    assert out["role"] == "dealer_stuck" and "pass" not in out["options"]
    main(["analyze-deal", "--seed", "3", "--samples", "5"])
    assert "P(make)" in capsys.readouterr().out


def test_cli_study_summarize_list(capsys, tmp_path):
    out = run_cli(capsys, "study", "--n", "2", "--samples", "5", "--workers", "1", "--out",
                  str(tmp_path), "--run-id", "c1", "--json")  # fmt: skip
    assert out["run_id"] == "c1" and out["n_records"] == 4
    s = run_cli(capsys, "summarize", "c1", "--results-dir", str(tmp_path), "--json")
    assert set(s["roles"]) == {"non_dealer", "dealer_stuck"}
    assert 0.0 <= s["roles"]["non_dealer"]["heuristic_matches_best"] <= 1.0
    main(["summarize", "c1", "--results-dir", str(tmp_path)])
    assert "[non_dealer]" in capsys.readouterr().out
    runs = run_cli(capsys, "list-runs", "--results-dir", str(tmp_path), "--json")
    assert [r["run_id"] for r in runs] == ["c1"]


# --------------------------------------------------------------- PIMC agent
def _to_play(game, st, rng, plays=0):
    agent = HeuristicAgent()
    while st.phase != Phase.PLAY or bin(st.played).count("1") < plays:
        st = game.apply(st, agent.act(game, st, rng))
    return st


def test_pimc_agent_plays_full_hands():
    game = TwoHandedEuchre()
    agents = [PIMCAgent(n_worlds=6), HeuristicAgent()]
    for r in run_many(game, agents, n=2, seed=11):
        assert sum(r.returns) == 0 or 0 in r.returns
        assert len(r.actions) >= 25  # bid + 24 cards


def test_pimc_agent_never_uses_hidden_cards():
    game = TwoHandedEuchre()
    rng = np.random.default_rng(5)
    checked = 0
    for seed in range(6):
        st = _to_play(game, deal(seed=seed)[1], rng, plays=2 * (seed % 4))
        p = st.to_act
        alt = game.determinize(st, p, rng)
        while alt.hands[1 - p] == st.hands[1 - p]:
            alt = game.determinize(st, p, rng)
        # Same view for the player to act, different hidden cards.
        assert game.observation(alt, p) == game.observation(st, p)
        agent = PIMCAgent(n_worlds=10)
        a = agent.act(game, st, np.random.default_rng(seed))
        b = agent.act(game, alt, np.random.default_rng(seed))
        assert a == b and a in game.legal_actions(st)
        checked += 1
    assert checked == 6


def test_pimc_agent_bids_with_bidder_and_takes_forced_card():
    game, st = deal(seed=2)
    rng = np.random.default_rng(0)
    assert PIMCAgent().act(game, st, rng) == HeuristicAgent().act(game, st, rng)
    assert PIMCAgent(bidder=HeuristicAgent(count_threshold=99)).act(game, st, rng) == PASS
    st = _to_play(game, st, rng, plays=22)
    assert PIMCAgent().act(game, st, rng) in game.legal_actions(st)


# ------------------------------------------------- PIMC worlds conditioned on the bid
def test_trump_weighted_worlds_move_opponent_trumps():
    from cardsim.analysis.two_handed.play_features import weighted_trump_odds
    from cardsim.core.cards import popcount
    from cardsim.games.euchre.rules import trump_tables

    game = TwoHandedEuchre()
    rng = np.random.default_rng(3)
    st = _to_play(game, deal(seed=4)[1], rng, plays=2)
    p, opp = st.to_act, 1 - st.to_act
    tm = trump_tables(st.trump).trump_mask
    _, k, _, forbidden = game._unknown_slots(st, p)
    unknown = st.hands[opp] | st.down_mask(0) | st.down_mask(1)
    allowed = unknown & ~forbidden
    a, u = popcount(allowed), popcount(allowed & tm)
    assert 0 < u < a
    means = {}
    for w in (1.0, 2.8, 0.5):
        r = np.random.default_rng(0)
        worlds = [game.determinize_trump_weighted(st, p, r, w) for _ in range(4000)]
        assert all(game.observation(x, p) == game.observation(st, p) for x in worlds[:50])
        means[w] = np.mean([popcount(x.hands[opp] & tm) for x in worlds])
        expected = weighted_trump_odds(k, a, u, w)[1]
        assert means[w] == pytest.approx(expected, abs=0.05)
    assert means[0.5] < means[1.0] < means[2.8]
    uniform = np.mean([popcount(game.determinize(st, p, rng).hands[opp] & tm) for _ in range(4000)])
    assert uniform == pytest.approx(means[1.0], abs=0.05)


def test_weighted_exhaustive_play_matches_manual_average():
    from functools import partial

    from cardsim.core.cards import popcount
    from cardsim.games.euchre.rules import trump_tables
    from cardsim.games.euchre.two_handed.dd import evaluate_play

    game = TwoHandedEuchre()
    st = _to_play(game, deal(seed=9)[1], np.random.default_rng(1), plays=16)
    p, opp, w = st.to_act, 1 - st.to_act, 2.8
    tm = trump_tables(st.trump).trump_mask
    rec = recommend_play(game, st, mode="exhaustive", trump_weight=w)
    assert rec.result.mode == "exhaustive"
    evaluate = partial(evaluate_play, game, player=p)
    num, den = {}, 0.0
    for world in game.enumerate_worlds(st, p):
        wt = w ** popcount(world.hands[opp] & tm)
        den += wt
        for a, m in evaluate(world).items():
            num[a] = num.get(a, 0.0) + wt * m["ev"]
    for a in rec.result.actions:
        assert a.metrics["ev"].mean == pytest.approx(num[a.action] / den)
        assert a.metrics["ev"].std_err == 0.0


def test_uniform_worlds_unchanged():
    """The default path is the old one: plain pimc over game.determinize."""
    from functools import partial

    from cardsim.games.euchre.two_handed.dd import evaluate_play
    from cardsim.solvers.pimc import pimc

    game = TwoHandedEuchre()
    st = _to_play(game, deal(seed=6)[1], np.random.default_rng(2), plays=2)
    p = st.to_act
    old = pimc(game, st, p, partial(evaluate_play, game, player=p), n_samples=30, seed=4)
    new = recommend_play(game, st, n_samples=30, seed=4)
    assert new.result.to_dict() == old.to_dict()
    a = PIMCAgent(n_worlds=8).act(game, st, np.random.default_rng(1))
    b = PIMCAgent(n_worlds=8, worlds="uniform").act(game, st, np.random.default_rng(1))
    assert a == b


def test_pimc_agent_bid_worlds():
    with pytest.raises(ValueError, match="worlds"):
        PIMCAgent(worlds="nope")
    game = TwoHandedEuchre()
    agents = [PIMCAgent(n_worlds=6, worlds="bid"), PIMCAgent(n_worlds=6)]
    for r in run_many(game, agents, n=2, seed=21):
        assert len(r.actions) >= 25
    st = _to_play(game, deal(seed=3)[1], np.random.default_rng(0), plays=1)
    alt = game.determinize(st, st.to_act, np.random.default_rng(9))
    agent = PIMCAgent(n_worlds=10, worlds="bid")
    assert agent.act(game, st, np.random.default_rng(2)) == agent.act(
        game, alt, np.random.default_rng(2)
    )
