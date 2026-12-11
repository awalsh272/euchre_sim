import collections

import numpy as np
import pytest

from cardsim.core.agents import RandomAgent
from cardsim.core.cards import iter_bits, popcount
from cardsim.core.config import load_game
from cardsim.core.simulate import run_many
from cardsim.games.euchre.four_handed import FourHandedEuchre, FourHandedEuchreConfig
from cardsim.games.euchre.four_handed.agents import HeuristicAgent
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    HIDDEN,
    ORDER_ALONE,
    ORDER_UP,
    PASS,
    Phase,
    next_seat,
    trick_seats,
    trick_winner,
)
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables

C = EUCHRE_SPEC.parse
G = FourHandedEuchre()


def cards(text):
    return [C(x) for x in text.split()]


def deal(dealer=3):
    # South 0, West 1, North 2, East 3; upcard 9S; kitty TS QS KS
    hands = (
        cards("JH JD AH KH 9C"),
        cards("AC KC QC JC TC"),
        cards("AD KD QD TD 9D"),
        cards("AS JS QH TH 9H"),
    )
    return G.state_from_cards(dealer, hands, C("9S"), cards("TS QS KS"))


def test_deal_layout_and_first_bidder():
    s = G.new_state(np.random.default_rng(0), dealer=2)
    assert [popcount(h) for h in s.hands] == [5, 5, 5, 5]
    assert popcount(s.kitty) == 3 and not s.kitty >> s.upcard & 1
    assert s.phase == Phase.BID_R1 and s.to_act == 3
    assert G.legal_actions(s) == [ORDER_UP, ORDER_ALONE, PASS]


def test_seats_and_trick_winner():
    assert next_seat(3) == 0 and next_seat(0, out=1) == 2
    assert trick_seats(1) == (1, 2, 3, 0) and trick_seats(1, out=3) == (1, 2, 0)
    # hearts trump: the left bower (JD) beats the ace of trump; off-suit never wins
    assert trick_winner(cards("AH JD AS"), trump=2) == 1
    assert trick_winner(cards("9S AS AH"), trump=0) == 1


def test_order_up_dealer_picks_up_and_discards():
    s = deal(dealer=3)
    s = G.apply(s, ORDER_UP)  # South orders spades up to East
    assert s.phase == Phase.DISCARD and s.to_act == 3 and s.picked_up and s.maker == 0
    assert s.hands[3] >> C("9S") & 1 and popcount(s.hands[3]) == 6
    assert C("9S") not in G.legal_actions(s)  # the dealer keeps the upcard
    s = G.apply(s, C("9H"))
    assert s.phase == Phase.PLAY and s.to_act == 0 and s.discard == C("9H")
    assert s.kitty >> C("9H") & 1 and popcount(s.kitty) == 4
    # the discard is hidden from everyone but the dealer
    assert G.observation(s, 0).history[-1] == (3, HIDDEN)
    assert G.observation(s, 3).history[-1] == (3, C("9H"))
    assert G.observation(s, 0).discard == -1 and G.observation(s, 3).discard == C("9H")


def test_round_two_and_stick_the_dealer():
    s = deal(dealer=3)
    for _ in range(4):
        s = G.apply(s, PASS)
    assert s.phase == Phase.BID_R2 and s.to_act == 0 and s.kitty >> s.upcard & 1
    legal = G.legal_actions(s)
    assert CALL_BASE + 3 not in legal and CALL_BASE + 2 in legal and PASS in legal
    for _ in range(3):
        s = G.apply(s, PASS)
    assert s.to_act == 3 and PASS not in G.legal_actions(s)
    loose = FourHandedEuchre(FourHandedEuchreConfig(stick_the_dealer=False))
    t = deal(dealer=3)
    for _ in range(8):
        t = loose.apply(t, PASS)
    assert loose.is_terminal(t) and loose.returns(t) == (0.0, 0.0, 0.0, 0.0)


def test_going_alone_skips_partner():
    s = deal(dealer=3)
    for _ in range(4):
        s = G.apply(s, PASS)
    s = G.apply(s, CALL_ALONE_BASE + 2)  # South alone in hearts; North sits out
    assert s.phase == Phase.PLAY and s.out == 2 and s.alone and s.to_act == 0
    s = G.apply(s, C("JH"))
    assert s.to_act == 1
    s = G.apply(s, G.legal_actions(s)[0])
    assert s.to_act == 3  # North skipped
    s = G.apply(s, G.legal_actions(s)[0])
    assert s.trick == () and s.tricks_won == (1, 0) and s.to_act == 0


def test_dealer_partner_alone_dealer_does_not_pick_up():
    s = deal(dealer=3)
    s = G.apply(s, PASS)  # South
    s = G.apply(s, ORDER_ALONE)  # West orders up alone; East (dealer) sits out
    assert s.phase == Phase.PLAY and s.out == 3 and not s.picked_up
    assert s.kitty >> s.upcard & 1 and popcount(s.hands[3]) == 5
    assert s.to_act == 0  # left of the dealer leads


def test_left_bower_must_follow_trump():
    s = deal(dealer=3)
    for _ in range(4):
        s = G.apply(s, PASS)
    s = G.apply(s, CALL_BASE + 2)  # hearts
    s = G.apply(s, C("AH"))  # South leads trump
    assert G.legal_actions(s) == list(iter_bits(s.hands[1]))  # West has no hearts
    s = G.apply(s, C("AC"))
    assert s.shown_out[1] == 1 << 2
    s = G.apply(s, G.legal_actions(s)[0])  # North
    assert set(G.legal_actions(s)) == set(cards("QH TH 9H"))  # East follows hearts


@pytest.mark.parametrize(("tricks", "alone", "expected"),
                         [(3, False, (1, 0)), (4, True, (1, 0)), (5, False, (2, 0)),
                          (5, True, (4, 0)), (2, False, (0, 2)), (0, True, (0, 2))])  # fmt: skip
def test_scoring(tricks, alone, expected):
    assert FourHandedEuchreConfig().score(tricks, alone) == expected


def test_config_loads_and_validates(tmp_path):
    p = tmp_path / "r.toml"
    p.write_text('game = "four_handed_euchre"\n[rules]\npoints_alone_march = 3\n')
    g = load_game(p)
    assert isinstance(g, FourHandedEuchre) and g.config.points_alone_march == 3
    with pytest.raises(ValueError):
        FourHandedEuchreConfig(tricks_to_make=6)


def _check_invariants(r):
    s = r.summary
    if s["maker"] < 0:
        assert r.returns == (0.0, 0.0, 0.0, 0.0)
        return
    assert r.returns[0] == r.returns[2] and r.returns[1] == r.returns[3]
    assert 0 <= s["maker_tricks"] <= 5


@pytest.mark.parametrize("agent", [RandomAgent(), HeuristicAgent()])
def test_random_and_heuristic_play_invariants(agent):
    results = run_many(G, [agent] * 4, 300, seed=11)
    for r in results:
        _check_invariants(r)
    counts = collections.Counter(r.summary["round"] for r in results)
    assert counts[1] and counts[2]


def _play_to(state, n_actions, rng):
    agent = RandomAgent()
    for _ in range(n_actions):
        if G.is_terminal(state):
            break
        state = G.apply(state, agent.act(G, state, rng))
    return state


def test_determinize_is_consistent():
    rng = np.random.default_rng(3)
    for seed in range(60):
        s = _play_to(G.new_state(np.random.default_rng(seed)), int(rng.integers(0, 18)), rng)
        if G.is_terminal(s):
            continue
        p = int(rng.integers(4))
        w = G.determinize(s, p, rng)
        assert w.hands[p] == s.hands[p]
        assert [popcount(h) for h in w.hands] == [popcount(h) for h in s.hands]
        assert popcount(w.kitty) == popcount(s.kitty) and w.played == s.played
        everything = w.kitty | w.played | sum(w.hands) | (1 << w.upcard)
        assert everything == (1 << 24) - 1 and sum(map(popcount, (*w.hands, w.kitty))) + \
            popcount(w.played) + (s.phase == Phase.BID_R1) == 24  # fmt: skip
        if s.picked_up and not s.played >> s.upcard & 1:
            assert w.hands[s.dealer] >> s.upcard & 1
        if s.trump >= 0:
            t = trump_tables(s.trump)
            for q in range(4):
                for e in range(4):
                    if s.shown_out[q] >> e & 1:
                        assert not w.hands[q] & t.suit_masks[e]
        if p == s.dealer and s.discard >= 0:
            assert w.kitty >> s.discard & 1 and w.discard == s.discard
        elif p != s.dealer:
            assert w.discard == -1
        assert G.legal_actions(w) == G.legal_actions(s) or p != s.to_act


def _late_state():
    rng = np.random.default_rng(5)
    for seed in range(200):
        s = G.new_state(np.random.default_rng(seed))
        while s.phase != Phase.PLAY and not G.is_terminal(s):
            s = G.apply(s, HeuristicAgent().act(G, s, rng))
        if G.is_terminal(s):
            continue
        s = _play_to(s, 11, rng)
        if G.is_terminal(s) or not any(s.shown_out):
            continue
        p = s.to_act
        if 2 < G.count_worlds(s, p) <= 400:
            return s, p
    raise AssertionError("no late state found")


def test_enumerate_matches_count_and_determinize_is_uniform():
    s, p = _late_state()
    worlds = list(G.enumerate_worlds(s, p))
    keys = [(w.hands, w.kitty) for w in worlds]
    assert len(worlds) == G.count_worlds(s, p) == len(set(keys))
    rng = np.random.default_rng(9)
    n = 200 * len(worlds)
    seen = collections.Counter((w.hands, w.kitty) for w in (G.determinize(s, p, rng)
                                                           for _ in range(n)))  # fmt: skip
    assert set(seen) <= set(keys)
    expected = n / len(worlds)
    chi2 = sum((seen[k] - expected) ** 2 / expected for k in keys)
    # chi-square with len-1 dof: mean len-1, sd sqrt(2(len-1)); allow 5 sd
    dof = len(keys) - 1
    assert chi2 < dof + 5 * (2 * dof) ** 0.5


def test_count_worlds_at_the_start():
    s = G.new_state(np.random.default_rng(1), dealer=3)
    # 18 unseen cards (24 minus own 5 and the upcard) into hands of 5, 5, 5 and a kitty of 3
    from math import factorial

    assert G.count_worlds(s, 0) == factorial(18) // (factorial(5) ** 3 * factorial(3))
