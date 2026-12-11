import itertools

import numpy as np
import pytest

from cardsim.solvers.cfr import MCCFR, exploitability, regret_match


class KuhnPoker:
    """Kuhn poker: cards J Q K, ante 1, one bet of 1; actions 0 = pass/check, 1 = bet/call.

    A history is ``(cards, actions)``; player 0's equilibrium value is -1/18.
    """

    num_players = 2

    def root_outcomes(self):
        return [(1 / 6, (c, "")) for c in itertools.permutations(range(3), 2)]

    def sample_root(self, rng):
        c = rng.permutation(3)
        return ((int(c[0]), int(c[1])), "")

    def is_terminal(self, h):
        return h[1] in ("pp", "bp", "bb", "pbp", "pbb")

    def utility(self, h):
        cards, a = h
        hi = 0 if cards[0] > cards[1] else 1
        if a in ("pp",):
            u = 1 if hi == 0 else -1
        elif a == "bp":
            u = 1
        elif a == "pbp":
            u = -1
        else:  # bb, pbb: showdown for 2
            u = 2 if hi == 0 else -2
        return (u, -u)

    def current_player(self, h):
        return len(h[1]) % 2

    def infoset(self, h):
        return (h[0][self.current_player(h)], h[1])

    def num_actions(self, h):
        return 2

    def child(self, h, a):
        return (h[0], h[1] + "pb"[a])


def test_regret_match():
    assert regret_match([0.0, 0.0]) == [0.5, 0.5]
    assert regret_match([-1.0, 3.0, 1.0]) == [0.0, 0.75, 0.25]


def test_uniform_kuhn_is_exploitable():
    assert exploitability(KuhnPoker(), {}) > 0.4


def test_known_equilibrium_has_zero_exploitability():
    # alpha = 0: player 0 always checks and calls a bet with K, with Q 1/3 of the time;
    # player 1 calls with K, Q 1/3, and after a check bets K and bluffs J 1/3.
    pol = {
        (0, ""): [1, 0], (1, ""): [1, 0], (2, ""): [1, 0],
        (0, "pb"): [1, 0], (1, "pb"): [2 / 3, 1 / 3], (2, "pb"): [0, 1],
        (0, "p"): [2 / 3, 1 / 3], (1, "p"): [1, 0], (2, "p"): [0, 1],
        (0, "b"): [1, 0], (1, "b"): [2 / 3, 1 / 3], (2, "b"): [0, 1],
    }  # fmt: skip
    assert exploitability(KuhnPoker(), pol) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("weighting", ["vanilla", "linear", "plus"])
def test_mccfr_kuhn_converges(weighting):
    game = KuhnPoker()
    solver = MCCFR(game, weighting=weighting)
    solver.train(3000, rng=np.random.default_rng(1))
    early = exploitability(game, solver.average_strategy())
    solver.train(30000, rng=np.random.default_rng(2))
    late = exploitability(game, solver.average_strategy())
    assert late < 0.02
    assert late < early
    assert len(solver.nodes) == 12
    assert all(node.visits > 0 for node in solver.nodes.values())


def test_bad_weighting():
    with pytest.raises(ValueError):
        MCCFR(KuhnPoker(), weighting="nope")
