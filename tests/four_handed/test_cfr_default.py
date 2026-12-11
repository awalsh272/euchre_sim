"""The shipped CFR bidding policy as the four-handed default (bots, hint, review)."""

import hashlib
import json

import numpy as np
import pytest

from cardsim.analysis.four_handed.advice import advise
from cardsim.analysis.four_handed.bidding import evaluate_bid
from cardsim.analysis.four_handed.review import _grade, review_hand
from cardsim.games.euchre.four_handed import cfr_bidding as cb
from cardsim.games.euchre.four_handed.agents import CFRBidderAgent, HeuristicAgent, PIMCAgent
from cardsim.games.euchre.four_handed.game import PASS, FourHandedEuchre, Phase
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker
from cardsim.web.four_handed import FourHandedWebGame


def test_shipped_strategy_matches_its_provenance():
    meta = json.loads(cb.DEFAULT_STRATEGY.with_suffix(".json").read_text())
    assert hashlib.sha256(cb.DEFAULT_STRATEGY.read_bytes()).hexdigest() == meta["sha256"]
    pol = cb.default_policy()
    assert pol is cb.default_policy()  # loaded once
    assert pol.meta["run_id"] == meta["run_id"] == "4h_cfr_2m"
    assert pol.meta["iterations"] == meta["n_deals"] == 2_000_000
    assert len(pol.table) == meta["infosets"]


def test_bid_distribution_is_a_distribution_over_legal_bids():
    game = FourHandedEuchre()
    rng = np.random.default_rng(0)
    for _ in range(40):
        s = game.new_state(rng)
        while s.phase in (Phase.BID_R1, Phase.BID_R2):
            pairs, _ = cb.bid_distribution(game, s)
            legal = game.legal_actions(s)
            assert all(a in legal for a, _ in pairs)
            assert sum(p for _, p in pairs) == pytest.approx(1.0)
            s = game.apply(s, PASS if PASS in legal else pairs[0][0])


def test_cfr_bidder_uses_the_shipped_policy_and_is_seeded():
    game = FourHandedEuchre()
    bot = CFRBidderAgent()

    def bids(seed):
        rng = np.random.default_rng(seed)
        out = []
        for k in range(30):
            s = game.new_state(np.random.default_rng(k))
            out.append(bot.bid(game, s, rng))
        return out

    assert bids(1) == bids(1)
    assert CFRBidderAgent(strategy=str(cb.DEFAULT_STRATEGY)).bid(
        game, game.new_state(np.random.default_rng(3)), np.random.default_rng(1)
    ) == bot.bid(game, game.new_state(np.random.default_rng(3)), np.random.default_rng(1))


def test_a_pass_is_valued_with_cfr_bidding_after_it():
    game = FourHandedEuchre()
    s = game.new_state(np.random.default_rng(2), dealer=3)
    cfr = evaluate_bid(game, s, n_samples=30, seed=1)
    heur = evaluate_bid(game, s, n_samples=30, seed=1, pass_mode="heuristic")
    for name in ("order up", "order up alone"):  # the same contracts
        assert cfr.options[name].metrics["ev"].mean == heur.options[name].metrics["ev"].mean
    assert cfr.options["pass"].metrics["ev"].mean != heur.options["pass"].metrics["ev"].mean
    assert "trained CFR bidder" in cfr.notes[1] and "heuristic" in heur.notes[1]
    with pytest.raises(ValueError, match="pass_mode"):
        evaluate_bid(game, s, n_samples=5, pass_mode="omniscient")


def _tracker():
    # JH JD AH KH 9C left of the dealer: the trained bidder slow-plays it (passes)
    return FourHandedTracker.new(0, 3, ["JH", "JD", "AH", "KH", "9C"], "9H")


def test_advice_recommends_the_cfr_bid_and_keeps_the_figures():
    a = advise(_tracker(), n_samples=40)
    assert a["bidder"] == "cfr" and a["best"] == a["cfr"]["pick"] == "pass"
    assert a["best_ev"] == a["ranked"][0]
    assert a["cfr"]["call_probability"] < 0.01 and not a["cfr"]["mixed"]
    assert "round 2" in a["notes"][0]
    old = advise(_tracker(), n_samples=40, bidder="heuristic")
    assert "cfr" not in old and old["best"] == old["ranked"][0] and old["bidder"] == "heuristic"
    with pytest.raises(ValueError, match="bidder"):
        advise(_tracker(), n_samples=5, bidder="nope")


def test_review_grades_bids_against_the_cfr_bidder():
    cfr = {"pick": "order up", "probs": {"order up": 0.7, "pass": 0.3}}
    assert _grade(0.0, False, False, cfr, "order up") == "best"
    assert _grade(0.4, False, False, cfr, "pass") == "good"  # it mixes: 30% is fine
    cfr = {"pick": "order up", "probs": {"order up": 0.95, "pass": 0.05}}
    assert _grade(0.0, False, False, cfr, "pass") == "good"  # no cost in these worlds
    assert _grade(0.6, False, False, cfr, "pass") == "blunder"
    assert _grade(0.0, False, False) == "best"  # cards: unchanged
    t = _tracker()
    t.bid("order up")
    r = review_hand(t, n_samples=20, win_samples=10)
    d = r["decisions"][0]
    assert d["best"] == "pass" and d["cfr_probs"]["pass"] > 0.99 and d["grade"] != "best"


def test_web_bots_bid_by_cfr_unless_told_otherwise():
    g = FourHandedWebGame(seed=1, samples=10)
    assert isinstance(g.bot, CFRBidderAgent) and g.session.bidder == "cfr"
    assert g.session.pass_mode == "cfr" and "CFR bids" in g.view()["bots"]["pimc"]
    g.set_bot("heuristic")
    assert isinstance(g.bot, HeuristicAgent) and g.session.pass_mode == "heuristic"
    h = FourHandedWebGame(seed=1, samples=10, bidder="heuristic")
    assert type(h.bot) is PIMCAgent and h.session.pass_mode == "heuristic"
    assert h.view()["bidder"] == "heuristic"
    with pytest.raises(ValueError, match="bidder"):
        FourHandedWebGame(seed=1, bidder="nope")


def test_web_hint_shows_the_cfr_bid():
    g = FourHandedWebGame(seed=2, samples=10)
    while g.state.phase in (Phase.BID_R1, Phase.BID_R2):
        a = g.hint(10)
        assert a["decision"] == "bid" and a["best"] == a["cfr"]["pick"]
        g.act(a["best"])
    assert g.state.phase != Phase.BID_R1
