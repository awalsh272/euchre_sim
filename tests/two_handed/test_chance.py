import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from cardsim.games.euchre.two_handed.chance import ChanceSolver
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.dd import DoubleDummySolver, with_call
from cardsim.games.euchre.two_handed.game import NO_CARD, Phase, TwoHandedEuchre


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


def net(game, st):
    c, d = game.config.score(st.tricks_won[st.caller])
    return c - d


def _unseen_slots(st):
    return [(q, i) for q in (0, 1) for i in range(4) if st.down[q][i] != NO_CARD]


def _reveals(game, st, card):
    """Face-down slots that applying ``card`` turns up (decided before it is applied)."""
    p = st.to_act
    slot = None
    if card in st.up[p]:
        i = st.up[p].index(card)
        if st.down[p][i] != NO_CARD:
            slot = (p, i)
    if game.config.flip_timing == "immediate":
        return [slot] if slot else []
    if len(st.trick) == 1:
        return list(st.pending_flips) + ([slot] if slot else [])
    return []


def brute(game, st, pool):
    """Expectiminimax straight from the game rules, revealing cards only when shown.

    ``pool`` is the set of unseen cards; the face-down slots are re-dealt from it at
    each reveal, so no decision can depend on a card before the rules show it.
    """
    if st.phase == Phase.DONE:
        return net(game, st)
    values = [_one(game, st, card, pool) for card in game.legal_actions(st)]
    return max(values) if st.to_act == st.caller else min(values)


def _one(game, st, card, pool):
    """Expected value of playing ``card``, averaging over what it turns up."""
    slots = _reveals(game, st, card)
    if not slots:
        return brute(game, game.apply(st, card), pool)
    total, n = 0.0, 0
    for draw in itertools.permutations(sorted(pool), len(slots)):
        down = [list(st.down[0]), list(st.down[1])]
        for (q, i), x in zip(slots, draw, strict=True):
            down[q][i] = x
        rest = iter(sorted(pool - set(draw)))
        for q, i in _unseen_slots(st):
            if (q, i) not in slots:
                down[q][i] = next(rest)
        st2 = replace(st, down=(tuple(down[0]), tuple(down[1])))
        total += brute(game, game.apply(st2, card), pool - set(draw))
        n += 1
    return total / n


def brute_actions(game, st):
    pool = {st.down[q][i] for q, i in _unseen_slots(st)}
    return {card: _one(game, st, card, pool) for card in game.legal_actions(st)}


@pytest.mark.parametrize("timing", ["after_trick", "immediate"])
@pytest.mark.parametrize("seed", range(24))
def test_chance_matches_brute_force(seed, timing):
    game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing=timing))
    st = random_endgame(game, seed, tricks_left=3 + seed % 2)
    ref = brute_actions(game, st)
    got = ChanceSolver(game, st).action_values()
    assert got.keys() == ref.keys()
    for card in ref:
        assert got[card] == pytest.approx(ref[card])
    unpruned = ChanceSolver(game, st, prune_equivalent=False).action_values()
    for card in ref:
        assert unpruned[card] == pytest.approx(ref[card])


@pytest.mark.parametrize("timing", ["after_trick", "immediate"])
@pytest.mark.parametrize("seed", [2, 10, 16, 19])
def test_chance_matches_brute_force_more_hidden_cards(seed, timing):
    game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing=timing))
    st = random_endgame(game, seed, tricks_left=5)
    assert len(_unseen_slots(st)) >= 3
    ref = brute_actions(game, st)
    got = ChanceSolver(game, st).action_values()
    assert got == pytest.approx(ref)


@pytest.mark.parametrize("seed", range(10))
def test_chance_equals_double_dummy_without_face_down_cards(seed):
    game = TwoHandedEuchre()
    st = random_endgame(game, seed, tricks_left=4)
    # Turn every remaining face-down card up: nothing is left to chance.
    up = [list(st.up[0]), list(st.up[1])]
    down = [list(st.down[0]), list(st.down[1])]
    hands = list(st.hands)
    for q in (0, 1):
        for i in range(4):
            if down[q][i] != NO_CARD:
                hands[q] |= 1 << down[q][i]
                down[q][i] = NO_CARD
    st = replace(st, hands=(hands[0], hands[1]), up=(tuple(up[0]), tuple(up[1])),
                 down=(tuple(down[0]), tuple(down[1])), pending_flips=())  # fmt: skip
    dd = DoubleDummySolver(st).action_values()
    got = ChanceSolver(game, st).action_values()
    assert got == {c: float(net(game, replace(st, tricks_won=_won(st, t)))) for c, t in dd.items()}


def _won(st, caller_tricks):
    won = [0, 0]
    won[st.caller] = caller_tricks
    return (won[0], won[1])


def test_chance_ignores_the_layout():
    game = TwoHandedEuchre()
    st = random_endgame(game, 4, tricks_left=4)
    slots = _unseen_slots(st)
    cards = [st.down[q][i] for q, i in slots]
    down = [list(st.down[0]), list(st.down[1])]
    for (q, i), c in zip(slots, reversed(cards), strict=True):
        down[q][i] = c
    other = replace(st, down=(tuple(down[0]), tuple(down[1])))
    assert ChanceSolver(game, st).action_values() == ChanceSolver(game, other).action_values()


def test_chance_rejects_bidding_state():
    game = TwoHandedEuchre()
    with pytest.raises(ValueError):
        ChanceSolver(game, game.new_state(np.random.default_rng(0)))


# ------------------------------------------------------------- approximations
@pytest.mark.parametrize("seed", range(0, 24, 2))
def test_unlimited_approximations_are_exact(seed):
    game = TwoHandedEuchre()
    st = random_endgame(game, seed, tricks_left=5)
    exact = ChanceSolver(game, st).action_values()
    deep = ChanceSolver(game, st, chance_depth=8).action_values()
    wide = ChanceSolver(game, st, chance_samples=8).action_values()
    assert deep == pytest.approx(exact)
    assert wide == pytest.approx(exact)


@pytest.mark.parametrize("seed", [0, 2, 4, 8, 14, 16, 18, 20])
def test_leaf_is_mean_double_dummy_over_layouts(seed):
    game = TwoHandedEuchre()
    st = random_endgame(game, seed, tricks_left=5)
    slots = _unseen_slots(st)
    assert not st.trick and 1 <= len(slots) <= 3
    cards = [st.down[q][i] for q, i in slots]
    total = 0.0
    for perm in itertools.permutations(cards):
        down = [list(st.down[0]), list(st.down[1])]
        for (q, i), c in zip(slots, perm, strict=True):
            down[q][i] = c
        world = replace(st, down=(tuple(down[0]), tuple(down[1])))
        total += net(
            game, replace(st, tricks_won=_won(st, DoubleDummySolver(world).caller_tricks()))
        )
    ref = total / math.factorial(len(cards))
    solver = ChanceSolver(game, st, chance_depth=0)
    won = st.tricks_won[st.caller]
    got = solver._leaf(solver._avail, solver._cov, solver._pool, (), st.leader, won)
    assert got == pytest.approx(ref)


def test_sampled_turn_ups_are_reproducible():
    game = TwoHandedEuchre()
    st = random_endgame(game, 10, tricks_left=6)
    a = ChanceSolver(game, st, chance_samples=2, seed=3).action_values()
    b = ChanceSolver(game, st, chance_samples=2, seed=3).action_values()
    assert a == b


def test_chance_depth_needs_after_trick():
    game = TwoHandedEuchre(TwoHandedEuchreConfig(flip_timing="immediate"))
    st = random_endgame(game, 2, tricks_left=5)
    with pytest.raises(NotImplementedError):
        ChanceSolver(game, st, chance_depth=1)
