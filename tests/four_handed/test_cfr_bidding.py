import numpy as np
import pytest

from cardsim.core.simulate import play_hand
from cardsim.games.euchre.four_handed import FourHandedEuchre
from cardsim.games.euchre.four_handed import cfr_bidding as cb
from cardsim.games.euchre.four_handed.agents import CFRBidderAgent, HeuristicAgent
from cardsim.games.euchre.four_handed.dd import make_solver, with_call
from cardsim.games.euchre.four_handed.game import ORDER_UP, PASS, Phase
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.solvers.cfr import MCCFR

G = FourHandedEuchre()
C = EUCHRE_SPEC.parse


def mask(text):
    return sum(1 << C(x) for x in text.split())


@pytest.fixture(scope="module")
def records():
    return [cb.deal_record(G, s) for s in range(1500)]


@pytest.fixture(scope="module")
def trained(records, tmp_path_factory):
    solver = MCCFR(cb.BiddingGame(G))
    solver.train(len(records), rng=np.random.default_rng(0), roots=((r, 0) for r in records))
    path = tmp_path_factory.mktemp("cfr") / "strategy.npz"
    cb.save_strategy(path, solver, {"run_id": "test"})
    return solver, path


def test_position():
    assert [cb.position(s, 3) for s in range(4)] == [1, 2, 3, 4]
    assert [cb.position(s, 0) for s in range(4)] == [4, 1, 2, 3]


def test_best_suit_ties_go_to_next():
    # upcard spades turned down: clubs is next; one ace each in clubs and hearts
    hand = mask("AC 9D AH TD QD")
    assert cb.best_suit(hand, 3) == 1  # diamonds: three cards
    assert cb.best_suit(mask("AC 9C AH 9H TS"), 3) == 0  # clubs (next) beats hearts on a tie


def test_bid_key_shapes():
    up = C("JS")
    k1 = cb.bid_key(mask("AS KS 9H TH AD"), up, 2, 1)
    assert k1[:3] == (1, 2, EUCHRE_SPEC.rank(up))
    assert k1[3:] == (0, 0, 1, 2, 1, 1)  # no bowers, ace of trump, 2 trumps, 1 ace, 1 void
    # the dealer's round-1 key is of the hand after picking up and discarding
    k4 = cb.bid_key(mask("AS KS 9H TH AD"), up, 4, 1)
    assert k4[3] == 1 and k4[6] == 3
    k2 = cb.bid_key(mask("AC KC JC 9H TH"), up, 4, 2)
    assert k2[:3] == (2, 4, 2 + 1)  # clubs is next; the turned card was a jack


def test_deal_record_matches_direct_solves(records):
    rec = records[0]
    assert len(rec.keys) == 8 and len(rec.values) == 16 and len(rec.counts) == 8
    state = G.new_state(np.random.default_rng(rec.seed), dealer=3)
    up_suit = EUCHRE_SPEC.suit(state.upcard)
    for k in (0, 3, 5, 7):
        seat = k % 4
        trump = up_suit if k < 4 else cb.best_suit(state.hands[seat], up_suit)
        for alone in (0, 1):
            t = make_solver(with_call(G, state, trump, seat, bool(alone))).maker_tricks()
            assert rec.values[2 * k + alone] == G.config.maker_value(t, bool(alone))


def test_bidding_game_tree(records):
    bg = cb.BiddingGame(G)
    h = (records[0], 0)
    assert bg.current_player(h) == 0 and bg.num_actions(h) == 3
    for _ in range(7):
        h = bg.child(h, 0)
    assert bg.current_player(h) == 3 and bg.num_actions(h) == 2
    end = bg.child(h, 1)
    assert bg.is_terminal(end)
    u = bg.utility(end)
    assert u[1] == u[3] == records[0].values[15] == -u[0] == -u[2]


def test_save_load_and_resume(trained):
    solver, path = trained
    pol = cb.load_strategy(path)
    assert pol.meta["iterations"] == solver.iterations
    key = next(iter(solver.nodes))
    assert pol.table[key] == pytest.approx(solver.nodes[key].average())
    again = cb.load_solver(path)
    assert again.nodes[key].regret == pytest.approx(solver.nodes[key].regret)
    assert again.iterations == solver.iterations


def test_probe_falls_with_training(records, trained):
    solver, _ = trained
    fit, held = records[:750], records[750:]
    uniform = cb.probe(fit, cb.BiddingPolicy({}, {}, {}), held)
    learned = cb.probe(fit, cb.BiddingPolicy.from_solver(solver), held)
    assert uniform["gain_held_out"] > 0.1
    assert learned["gain_held_out"] < uniform["gain_held_out"] / 2
    assert learned["gain_fit"] >= learned["gain_held_out"]
    assert set(learned["by_position"]) == {1, 2, 3, 4}


def test_call_curves(records, trained):
    curves = cb.call_curves(records[:200], cb.BiddingPolicy.from_solver(trained[0]))
    assert list(curves) == list(cb.ROLES)
    assert curves["r2_dealer_stuck"]["call"] == 1.0
    assert sum(c["n"] for c in curves["r1_seat1"]["by_count"]) == 200


def test_bid_likelihood_scores_other_seats_bids(trained):
    pol = cb.load_strategy(trained[1])
    rng = np.random.default_rng(3)
    state = G.new_state(rng, dealer=3)
    s = G.apply(G.apply(state, PASS), PASS)  # seats 0 and 1 pass
    s = G.apply(s, ORDER_UP)  # seat 2 orders up
    expected = 1.0
    for seat in (1, 2):
        p = pol.probs_or_uniform(cb.bid_key(state.hands[seat], state.upcard, seat + 1, 1))
        expected *= max(p[0] if seat == 1 else p[1], 0.01)
    assert cb.bid_likelihood(s, 0, pol) == pytest.approx(expected)
    # cards played later are put back into the bidder's hand
    s = G.apply(s, G.legal_actions(s)[0])  # the dealer discards
    while s.phase == Phase.PLAY and len(s.history) < 8:
        s = G.apply(s, G.legal_actions(s)[0])
    assert cb.bid_likelihood(s, 0, pol) == pytest.approx(expected)


def test_determinize_world_weight_prefers_heavy_worlds():
    state = G.new_state(np.random.default_rng(5), dealer=3)
    card = next(c for c in range(24) if state.hands[1] >> c & 1)

    def weight(w):
        return 1.0 if w.hands[1] >> card & 1 else 1e-6

    rng = np.random.default_rng(0)
    hits = sum(bool(G.determinize(state, 0, rng, world_weight=weight, candidates=16).hands[1]
                    >> card & 1) for _ in range(60))  # fmt: skip
    assert hits >= 55  # uniform would give about 5/19 of 60


def test_cfr_bidder_plays_legal_hands(trained):
    path = str(trained[1])
    for worlds in ("uniform", "cfr"):
        agent = CFRBidderAgent(path, n_worlds=5, worlds=worlds, candidates=2)
        for seed in range(3):
            res = play_hand(G, [agent, HeuristicAgent(), agent, HeuristicAgent()], seed)
            assert res.summary["maker"] >= 0  # stick the dealer: every hand is played
            assert sum(res.returns[::2]) != sum(res.returns[1::2])


def test_cfr_bidder_falls_back_to_heuristic(trained):
    agent = CFRBidderAgent(str(trained[1]), min_visits=10**12)
    rng = np.random.default_rng(0)
    for seed in range(20):
        state = G.new_state(np.random.default_rng(seed))
        assert agent.act(G, state, rng) == HeuristicAgent().act(G, state, rng)


def test_heuristic_overrides_default_to_old_behaviour():
    base, same = HeuristicAgent(), HeuristicAgent(dealer_order_threshold=None)
    tuned = HeuristicAgent(dealer_order_threshold=0)
    changed = 0
    rng = np.random.default_rng(0)
    for seed in range(200):
        s = G.new_state(np.random.default_rng(seed), dealer=3)
        for _ in range(3):
            s = G.apply(s, PASS)
        assert base.act(G, s, rng) == same.act(G, s, rng)
        changed += tuned.act(G, s, rng) != base.act(G, s, rng)
    assert changed > 0
