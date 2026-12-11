import numpy as np
import pytest

from cardsim.core.agents import RandomAgent
from cardsim.games.euchre.four_handed import FourHandedEuchre
from cardsim.games.euchre.four_handed.agents import HeuristicAgent
from cardsim.games.euchre.four_handed.dd import (
    DoubleDummySolver,
    evaluate_play,
    make_solver,
    play_metrics,
    with_call,
)
from cardsim.games.euchre.four_handed.game import ORDER_UP, PASS, Phase
from cardsim.solvers.minimax import Minimax

G = FourHandedEuchre()


def side0_tricks(game, state):
    return float(state.tricks_won[0])


def minimax_maker_tricks(mm, state):
    v = mm.value(state)
    return int(v) if state.maker_side == 0 else 5 - int(v)


def play_states(n, extra_cards, seed=0):
    """Yield play-phase states after the heuristic bids and some random cards."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(400):
        s = G.new_state(np.random.default_rng(seed * 1000 + i))
        while s.phase != Phase.PLAY and not G.is_terminal(s):
            s = G.apply(s, HeuristicAgent().act(G, s, rng))
        if G.is_terminal(s):
            continue
        for _ in range(extra_cards):
            if G.is_terminal(s):
                break
            s = G.apply(s, RandomAgent().act(G, s, rng))
        if not G.is_terminal(s):
            out.append(s)
        if len(out) == n:
            return out
    return out


@pytest.mark.parametrize("extra", [0, 3, 6, 9])
def test_dd_matches_minimax(extra):
    for s in play_states(6 if extra else 3, extra, seed=extra):
        mm = Minimax(G, side0_tricks)
        solver = DoubleDummySolver(s)
        assert solver.maker_tricks() == minimax_maker_tricks(mm, s)
        values = solver.action_values()
        for a, child in ((a, G.apply(s, a)) for a in G.legal_actions(s)):
            assert values[a] == minimax_maker_tricks(mm, child)


def test_pruning_does_not_change_values():
    for s in play_states(15, 2, seed=4):
        assert DoubleDummySolver(s).action_values() == DoubleDummySolver(s, False).action_values()


def test_numba_matches_python():
    for extra in (0, 1, 2, 5, 7, 10, 13):
        for s in play_states(12, extra, seed=20 + extra):
            py = make_solver(s, "python")
            nb = make_solver(s, "numba")
            assert py.action_values() == nb.action_values()
            assert py.maker_tricks() == nb.maker_tricks()


def test_with_call_order_up_and_round_two():
    s = G.new_state(np.random.default_rng(2), dealer=1)
    up = s.upcard
    w = with_call(G, s, G.spec.suit(up), maker=2)
    assert w.phase == Phase.PLAY and w.picked_up and w.hands[1] >> up & 1
    assert w.discard >= 0 and w.discard != up and w.kitty >> w.discard & 1
    assert w.to_act == 2  # left of the dealer leads
    lone = with_call(G, s, G.spec.suit(up), maker=3, alone=True)  # dealer sits out
    assert not lone.picked_up and lone.kitty >> up & 1 and lone.to_act == 2
    r2 = G.apply(G.apply(G.apply(G.apply(s, PASS), PASS), PASS), PASS)
    other = (G.spec.suit(up) + 1) % 4
    w2 = with_call(G, r2, other, maker=0)
    assert not w2.picked_up and w2.kitty >> up & 1 and w2.trump == other


def test_evaluate_play_metrics():
    s = G.apply(G.new_state(np.random.default_rng(8), dealer=3), ORDER_UP)
    s = G.apply(s, HeuristicAgent().act(G, s, np.random.default_rng(0)))
    vals = evaluate_play(G, s, backend="python")
    assert set(vals) == set(G.legal_actions(s))
    for v in vals.values():
        assert v["make"] + v["euchred"] == 1.0 and 0 <= v["maker_tricks"] <= 5
    m = play_metrics(G, maker=0, alone=True, player=1, maker_tricks=5)
    assert m.ev == -4.0 and m.march == 1.0
