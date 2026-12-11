import numpy as np
import pytest

from cardsim.core.agents import RandomAgent
from cardsim.games.euchre.four_handed import FourHandedEuchre
from cardsim.games.euchre.four_handed.agents import HeuristicAgent
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    ORDER_ALONE,
    ORDER_UP,
    PASS,
    Phase,
)
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker, bid_name, parse_bid
from cardsim.games.euchre.rules import EUCHRE_SPEC

G = FourHandedEuchre()


def follow(state, seat):
    """Start a tracker for ``seat`` from a true bidding state."""
    hand = [EUCHRE_SPEC.name(c) for c in range(24) if state.hands[seat] >> c & 1]
    return FourHandedTracker.new(seat, state.dealer, hand, EUCHRE_SPEC.name(state.upcard), game=G)


def record(tracker, before, action):
    if before.phase in (Phase.BID_R1, Phase.BID_R2):
        tracker.bid(bid_name(action))
    elif before.phase == Phase.DISCARD:
        tracker.discard(EUCHRE_SPEC.name(action) if before.dealer == tracker.seat else None)
    else:
        tracker.play(EUCHRE_SPEC.name(action))


@pytest.mark.parametrize("agent", [RandomAgent(), HeuristicAgent()])
def test_tracker_follows_whole_hands(agent):
    for seed in range(80):
        rng = np.random.default_rng(seed)
        s = G.new_state(rng)
        seat = seed % 4
        t = follow(s, seat)
        while not G.is_terminal(s):
            if s.to_act == seat:
                assert sorted(t.legal_moves()) == sorted(
                    (bid_name(a) if s.phase in (Phase.BID_R1, Phase.BID_R2)
                     else EUCHRE_SPEC.name(a)) for a in G.legal_actions(s))  # fmt: skip
            else:
                assert t.legal_moves() == []
            a = agent.act(G, s, rng)
            record(t, s, a)
            s = G.apply(s, a)
            assert t.state.hands[seat] == s.hands[seat]
            assert t.state.played == s.played and t.state.trick == s.trick
            assert t.state.tricks_won == s.tricks_won and t.state.to_act == s.to_act
        assert G.returns(t.state) == G.returns(s)
        again = FourHandedTracker.from_dict(t.to_dict())
        assert again.state.tricks_won == s.tricks_won and again.events == t.events


def test_parse_bid_and_names():
    assert parse_bid("Pass") == PASS
    assert parse_bid("order up") == ORDER_UP and parse_bid("pick it up") == ORDER_UP
    assert parse_bid("order up alone") == ORDER_ALONE
    assert parse_bid("hearts") == CALL_BASE + 2 and parse_bid("S alone") == CALL_ALONE_BASE + 3
    for a in (PASS, ORDER_UP, ORDER_ALONE, CALL_BASE + 1, CALL_ALONE_BASE + 0):
        assert parse_bid(bid_name(a)) == a
    with pytest.raises(ValueError):
        parse_bid("call it")


def test_summary_is_relative_and_hides_others_discard():
    s = G.new_state(np.random.default_rng(4), dealer=3)  # dealer is our right
    t = follow(s, 0)
    t.bid("order up")
    assert t.legal_moves() == []  # the dealer (our right) discards
    t.discard()
    v = t.summary()
    assert v["dealer"] == "right" and v["maker"] == "you" and v["upcard_state"] == "picked up"
    assert v["your_discard"] is None and v["hand_sizes"]["left"] == 5
    assert v["to_act"] == "you" and v["bids"] == [{"who": "you", "bid": "order up"}]
    assert v["hand_sizes"]["right"] == 5 and v["phase"] == "play"
    with pytest.raises(ValueError):
        t.discard()
