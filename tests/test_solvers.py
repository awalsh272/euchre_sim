from functools import partial

import numpy as np
import pytest

from cardsim.games.euchre.two_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.dd import (
    DoubleDummySolver,
    evaluate_play,
    make_solver,
    play_metrics,
    with_call,
)
from cardsim.games.euchre.two_handed.dd_numba import NumbaDoubleDummySolver
from cardsim.games.euchre.two_handed.game import Phase, TwoHandedEuchre
from cardsim.solvers.minimax import Minimax
from cardsim.solvers.pimc import pimc


def random_endgame(game, seed, tricks_left):
    """Random deal and call, played randomly until ``tricks_left`` tricks remain.

    Odd seeds stop mid-trick (one card led).
    """
    rng = np.random.default_rng(seed)
    st = with_call(game, game.new_state(rng), int(rng.integers(4)), int(rng.integers(2)))
    target = 24 - 2 * tricks_left + seed % 2
    while st.played.bit_count() < target:
        legal = game.legal_actions(st)
        st = game.apply(st, legal[int(rng.integers(len(legal)))])
    return st


def minimax_caller_tricks(game, st):
    sign = 1 if st.caller == 0 else -1
    mm = Minimax(game, value_fn=lambda g, s: sign * s.tricks_won[s.caller])
    value = sign * mm.value(st)
    actions = {a: int(sign * v) for a, v in mm.action_values(st).items()}
    return int(value), actions


# ------------------------------------------------------------------ double dummy
@pytest.mark.parametrize("seed", range(60))
def test_dd_matches_minimax_on_endgames(seed):
    game = TwoHandedEuchre()
    st = random_endgame(game, seed, tricks_left=3 + seed % 2)
    ref, ref_actions = minimax_caller_tricks(game, st)
    assert DoubleDummySolver(st).caller_tricks() == ref
    assert DoubleDummySolver(st, prune_equivalent=False).caller_tricks() == ref
    assert DoubleDummySolver(st).action_values() == ref_actions


def test_dd_flip_timing_does_not_matter():
    for seed in range(5):
        values = []
        for timing in ("after_trick", "immediate"):
            game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing=timing))
            st = random_endgame(game, seed, tricks_left=5)
            values.append(DoubleDummySolver(st).caller_tricks())
        assert values[0] == values[1]


@pytest.mark.parametrize("seed", range(5))
def test_dd_full_hand_pruning_agrees(seed):
    game = TwoHandedEuchre()
    rng = np.random.default_rng(100 + seed)
    st = with_call(game, game.new_state(rng), seed % 4, seed % 2)
    pruned = DoubleDummySolver(st)
    full = DoubleDummySolver(st, prune_equivalent=False)
    assert pruned.caller_tricks() == full.caller_tricks()
    assert 0 <= pruned.caller_tricks() <= 12
    # the root value is the best action value for the player to act
    pick = max if st.to_act == st.caller else min
    assert pick(pruned.action_values().values()) == pruned.caller_tricks()


def test_dd_rejects_bidding_state():
    game = TwoHandedEuchre()
    st = game.new_state(np.random.default_rng(0))
    with pytest.raises(ValueError):
        DoubleDummySolver(st)


def test_with_call_sets_lead():
    st = TwoHandedEuchre().new_state(np.random.default_rng(0), dealer=0)
    for first_lead, expected in (("non_dealer", 1), ("dealer", 0), ("caller", 0)):
        game = TwoHandedEuchre(TwoHandedEuchreConfig(first_lead=first_lead))
        w = with_call(game, st, trump=2, caller=0)
        assert w.phase == Phase.PLAY and w.trump == 2 and w.caller == 0
        assert w.leader == w.to_act == expected


def test_play_metrics():
    game = TwoHandedEuchre()
    m = play_metrics(game, caller=0, player=0, caller_tricks=12)
    assert (m.ev, m.make, m.march, m.euchred) == (2.0, 1.0, 1.0, 0.0)
    m = play_metrics(game, caller=0, player=1, caller_tricks=6)
    assert (m.ev, m.make, m.march, m.euchred) == (2.0, 0.0, 0.0, 1.0)
    m = play_metrics(game, caller=1, player=1, caller_tricks=8)
    assert m.ev == 1.0 and m.caller_tricks == 8.0


# --------------------------------------------------------------------- numba
@pytest.mark.parametrize("seed", range(40))
def test_numba_matches_python(seed):
    game = TwoHandedEuchre()
    st = random_endgame(game, seed, tricks_left=12 - seed % 12)
    py = DoubleDummySolver(st)
    for prune in (True, False):
        nb = NumbaDoubleDummySolver(st, prune_equivalent=prune)
        assert nb.caller_tricks() == py.caller_tricks()
        assert nb.remaining_caller_tricks() == py.remaining_caller_tricks()
    assert NumbaDoubleDummySolver(st).action_values() == py.action_values()


@pytest.mark.parametrize("seed", range(20))
def test_numba_matches_minimax_on_endgames(seed):
    game = TwoHandedEuchre()
    st = random_endgame(game, 500 + seed, tricks_left=3)
    ref, ref_actions = minimax_caller_tricks(game, st)
    nb = NumbaDoubleDummySolver(st)
    assert nb.caller_tricks() == ref
    assert nb.action_values() == ref_actions


def test_interleaved_numba_solvers_stay_independent():
    # Solvers share one cache table; interleaving them must not change results.
    game = TwoHandedEuchre()
    states = [random_endgame(game, s, tricks_left=10) for s in range(6)]
    expected = [DoubleDummySolver(st).caller_tricks() for st in states]
    solvers = [NumbaDoubleDummySolver(st) for st in states]
    for _ in range(2):
        assert [sv.caller_tricks() for sv in solvers] == expected


def test_make_solver_backends():
    game = TwoHandedEuchre()
    st = random_endgame(game, 7, tricks_left=6)
    assert isinstance(make_solver(st, "python"), DoubleDummySolver)
    assert isinstance(make_solver(st), NumbaDoubleDummySolver)
    assert evaluate_play(game, st, backend="python") == evaluate_play(game, st)
    with pytest.raises(ValueError):
        make_solver(st, "fortran")


# ------------------------------------------------------------------- minimax
class Nim:
    """Take 1 or 2 from a pile; whoever takes the last stone scores 1."""

    name = "nim"
    num_players = 2

    def current_player(self, s):
        return s[1]

    def legal_actions(self, s):
        return [a for a in (1, 2) if a <= s[0]]

    def apply(self, s, a):
        return (s[0] - a, 1 - s[1], s[1])

    def is_terminal(self, s):
        return s[0] == 0

    def returns(self, s):
        return (1.0, 0.0) if s[2] == 0 else (0.0, 1.0)

    def state_key(self, s):
        return s


@pytest.mark.parametrize("pile", range(1, 12))
def test_minimax_nim(pile):
    # The player to move loses exactly when the pile is a multiple of 3.
    mm = Minimax(Nim())
    expected = -1.0 if pile % 3 == 0 else 1.0
    assert mm.value((pile, 0, -1)) == expected


# ---------------------------------------------------------------------- PIMC
def late_position(seed=3, tricks=8):
    game = TwoHandedEuchre()
    rng = np.random.default_rng(seed)
    st = game.new_state(rng)
    agent = HeuristicAgent()
    while sum(st.tricks_won) < tricks and not game.is_terminal(st):
        st = game.apply(st, agent.act(game, st, rng))
    return game, st


def test_pimc_exhaustive_covers_every_world():
    game, st = late_position()
    p = st.to_act
    res = pimc(game, st, p, partial(evaluate_play, game), mode="exhaustive")
    assert res.mode == "exhaustive"
    assert res.n_worlds == res.total_worlds == game.count_worlds(st, p)
    assert {a.action for a in res.actions} == set(game.legal_actions(st))
    for a in res.actions:
        assert a.metrics["ev"].std_err == 0.0
        assert a.metrics["make"].mean + a.metrics["euchred"].mean == pytest.approx(1.0)


def test_pimc_sample_agrees_with_exhaustive():
    game, st = late_position(seed=5, tricks=7)
    p = st.to_act
    ev = partial(evaluate_play, game)
    exact = pimc(game, st, p, ev, mode="exhaustive")
    sampled = pimc(game, st, p, ev, mode="sample", n_samples=300, seed=0)
    assert sampled.n_worlds == 300
    for a_ex, a_s in zip(exact.actions, sampled.actions, strict=True):
        for metric in ("ev", "caller_tricks"):
            m_ex, m_s = a_ex.metrics[metric], a_s.metrics[metric]
            assert abs(m_ex.mean - m_s.mean) <= 4 * m_s.std_err + 1e-9


def test_pimc_auto_mode_and_serialization():
    game, st = late_position()
    p = st.to_act
    ev = partial(evaluate_play, game)
    assert pimc(game, st, p, ev, max_exhaustive=10**9).mode == "exhaustive"
    res = pimc(game, st, p, ev, max_exhaustive=0, n_samples=10, seed=1)
    assert res.mode == "sample"
    d = res.to_dict()
    assert d["n_worlds"] == 10 and len(d["actions"]) == len(res.actions)
    assert res.best("ev").action in game.legal_actions(st)
    with pytest.raises(ValueError):
        pimc(game, st, p, ev, mode="bogus")
