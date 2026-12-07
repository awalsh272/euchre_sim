import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardsim.analysis import query
from cardsim.analysis.study import StudySpec, run_study
from cardsim.games.euchre.two_handed.agents import call_count
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "two_handed"))
import playout_rules
import suit_rule_playouts as srp

SUITS = srp.SUITS


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    run_study(TwoHandedEuchre(), StudySpec(n_deals=60, n_samples=4), out, run_id="s", workers=1)
    return query.load_run("s", out)


def test_make_picks_fits_only_on_unplayed_deals(study):
    played = sorted(study["seed"].unique())[:20]
    picks, fits = srp.make_picks(study, played)
    assert picks.index.tolist() == played
    assert fits["nd"]["n_deals"] == fits["dealer"]["n_deals"] == 40
    nd = study[study["decision_role"] == "non_dealer"].set_index("seed").loc[played]
    assert (picks["nd_ss"] == nd["best_strength_suit"]).all()
    # The linear pick is the argmax of the fitted model, and its EV is the study's.
    coef = np.array(list(fits["nd"]["coef"].values()))
    long = srp.suit_features(nd.reset_index())
    long["pred"] = srp.predict_linear(long, srp.FEATURES, coef)
    best = long.loc[long.groupby("row")["pred"].idxmax(), "suit"].to_numpy()
    assert (picks["nd_lin"].to_numpy() == best).all()
    ev = [nd.at[s, f"ev_{u}"] for s, u in zip(played, picks["nd_lin"], strict=True)]
    assert np.allclose(picks["nd_ev_lin"], ev)
    with pytest.raises(ValueError, match="no non_dealer deals"):
        srp.make_picks(study, sorted(study["seed"].unique()))


def test_count_matches_the_agents_call_count(study):
    picks, _ = srp.make_picks(study, sorted(study["seed"].unique())[:30])
    game = TwoHandedEuchre()
    for seed, r in picks.iterrows():
        state = game.new_state(np.random.default_rng(seed))
        p = 1 - state.dealer
        assert r["nd_count_ss"] == call_count(state, p, SUITS.index(r["nd_ss"]))
        assert r["nd_count_lin"] == call_count(state, p, SUITS.index(r["nd_lin"]))
        assert r["dealer_count_lin"] == call_count(state, state.dealer,
                                                   SUITS.index(r["dealer_lin"]))  # fmt: skip


def test_jobs_only_for_differing_roles():
    picks = pd.DataFrame(
        {"nd_ss": ["clubs", "clubs", "hearts", "spades"],
         "nd_lin": ["clubs", "hearts", "hearts", "clubs"],
         "dealer_ss": ["spades", "spades", "clubs", "spades"],
         "dealer_lin": ["spades", "spades", "diamonds", "hearts"]},
        index=pd.Index([10, 11, 12, 13], name="seed"),
    )  # fmt: skip
    assert srp.jobs_for(picks) == [
        (11, "hearts", None), (12, None, "diamonds"), (13, "clubs", "hearts")
    ]  # fmt: skip


def _frames():
    idx = pd.Index([1, 2, 3], name="seed")
    base = pd.DataFrame({"call_net": [1.0, -2.0, 1.0], "pass_net": [2.0, -1.0, -1.0],
                         "dd_call": [1.0, -2.0, 2.0], "dd_pass": [1.0, 1.0, -1.0]},
                        index=idx)  # fmt: skip
    picks = pd.DataFrame(
        {"nd_ss": ["clubs", "clubs", "hearts"], "nd_lin": ["clubs", "hearts", "hearts"],
         "dealer_ss": ["spades"] * 3, "dealer_lin": ["spades", "spades", "clubs"],
         "nd_count_ss": [12, 9, 11], "nd_count_lin": [12, 11, 11],
         "nd_ev_ss": [0.5, -0.5, 0.2], "nd_ev_lin": [0.5, 0.1, 0.2],
         "dealer_ev_ss": [0.0, 0.0, 0.3], "dealer_ev_lin": [0.0, 0.0, 0.5]},
        index=idx,
    )  # fmt: skip
    new = pd.DataFrame({"call_net": [2.0, np.nan], "dd_call": [1.0, np.nan],
                        "pass_net": [np.nan, -2.0], "dd_pass": [np.nan, -1.0]},
                       index=pd.Index([2, 3], name="seed"))  # fmt: skip
    return base, new, picks


def test_combine_substitutes_only_differing_roles():
    base, new, picks = _frames()
    df = srp.combine(base, new, picks)
    assert df["call_lin"].tolist() == [1.0, 2.0, 1.0]
    assert df["pass_lin"].tolist() == [2.0, -1.0, -2.0]
    assert df["dd_call_lin"].tolist() == [1.0, 1.0, 2.0]
    assert df["call_ss"].tolist() == base["call_net"].tolist()
    # A deal whose differing role is not played yet is left out.
    df = srp.combine(base, new.drop(3), picks)
    assert df.index.tolist() == [1, 2]
    with pytest.raises(ValueError, match="no playout"):
        srp.combine(base, new.assign(call_net=[np.nan, np.nan]), picks)


def test_bid_values_use_the_count_in_the_chosen_suit():
    base, new, picks = _frames()
    df = srp.combine(base, new, picks)
    study_pass = np.array([0.1, 0.2, 0.3])
    dealer_ev = {"ss": picks["dealer_ev_ss"].to_numpy(), "lin": picks["dealer_ev_lin"].to_numpy()}
    play, study, calls = srp.bid_values(df, picks, "ss", "ss", study_pass, dealer_ev)
    assert calls.tolist() == [True, False, True]
    assert play.tolist() == [1.0, -1.0, 1.0]
    assert np.allclose(study, [0.5, 0.2, 0.2])
    play, study, calls = srp.bid_values(df, picks, "lin", "lin", study_pass, dealer_ev)
    assert calls.tolist() == [True, True, True]
    assert play.tolist() == [1.0, 2.0, 1.0]
    play, study, _ = srp.bid_values(df, picks, "ss", "lin", study_pass, dealer_ev)
    assert play.tolist() == [1.0, -1.0, 1.0]  # deal 2 passes; its dealer pick is unchanged
    # Deal 3's dealer gains 0.2 in the study, so the non-dealer's pass is worth 0.2 less.
    assert np.allclose(study, [0.5, 0.2, 0.2])
    _, study, _ = srp.bid_values(df, picks.assign(nd_count_ss=[12, 9, 5]), "ss", "lin",
                                 study_pass, dealer_ev)  # fmt: skip
    assert np.isclose(study[2], 0.3 - 0.2)


def test_playout_deal_reproduces_the_base_run_for_the_same_suit():
    config = TwoHandedEuchreConfig().__dict__
    base = playout_rules.playout_deal((config, 5, 2))
    row = srp.playout_deal((config, 5, 2, base["suit"], base["pass_trump"]))
    assert row["playouts"] == 2
    assert (row["call_net"], row["call_tricks"], row["dd_call"]) == (
        base["call_net"], base["call_tricks"], base["dd_call"])  # fmt: skip
    assert (row["pass_net"], row["pass_tricks"], row["dd_pass"]) == (
        base["pass_net"], base["pass_tricks"], base["dd_pass"])  # fmt: skip
    only_nd = srp.playout_deal((config, 5, 2, base["suit"], None))
    assert only_nd["playouts"] == 1 and only_nd["pass_net"] is None
