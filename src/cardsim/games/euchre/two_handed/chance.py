"""Expectiminimax solver for two-handed euchre with the face-down cards left to chance.

The double-dummy solvers (:mod:`cardsim.games.euchre.two_handed.dd`) solve a fully known world,
so both players act as if they knew what lies under every face-up card. Nobody at a
real table knows that: a face-down card is hidden from its owner too, and it is turned
up only when the card above it is played.

:class:`ChanceSolver` keeps both *hands* known (as in one PIMC world) but treats every
still-hidden face-down card as unknown to both players. When a covering card is played,
the card beneath is drawn uniformly from the cards not yet seen, at the moment the rules
reveal it (``flip_timing``): at the end of the trick by default, or at once with
``"immediate"``, when the other player sees it before following. Players maximize
expected points, so the value is the caller's expected net points under the configured
scoring (not a trick count: with chance in the tree, the best play for points and for
tricks can differ).

This is the pure-Python reference implementation (Phase 0 of the chance-flips work). The
exact solve is slow and suited to positions with a few tricks left; ``chance_depth`` and
``chance_samples`` trade exactness for speed.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from cardsim.games.euchre.rules import trump_tables
from cardsim.games.euchre.two_handed.dd import make_solver
from cardsim.games.euchre.two_handed.game import NO_CARD, Phase, TwoHandedEuchre, TwoHandedState

__all__ = ["ChanceSolver"]


_ALL_CARDS = (1 << 24) - 1
_UNLIMITED = 1 << 30


class ChanceSolver:
    """Expected caller points with both hands known and face-down cards to chance.

    The face-down cards in ``state`` are ignored except as the pool of unseen cards:
    any layout of the same cards gives the same result.

    By default the solve is exact. Two cheaper approximations are available:

    * ``chance_depth=k``: only the next ``k`` turned-up cards are left to chance. At the
      ``k + 1``-th, the rest of the layout is taken as known to both players and the
      position is averaged over ``leaf_layouts`` double-dummy solves (every layout when
      there are at most that many). ``k = 0`` still keeps the play up to the first
      turn-up honest.
    * ``chance_samples=m``: at each turn-up, only ``m`` of the unseen cards (drawn at
      random) are tried instead of all of them.

    Parameters
    ----------
    game : TwoHandedEuchre
        Game, for the scoring and flip-timing rules.
    state : TwoHandedState
        A play-phase state with both hands known (for example a determinization).
        Mid-trick states are supported.
    prune_equivalent : bool, default True
        Search only one card of each run of equivalent cards.
    chance_depth : int, optional
        Turn-ups left to chance before switching to double-dummy (``None``: all).
        Needs ``flip_timing = "after_trick"``.
    chance_samples : int, optional
        Cards tried at each turn-up (``None``: every unseen card).
    leaf_layouts : int, default 12
        Layouts averaged at a ``chance_depth`` cut-off.
    seed : int, default 0
        Seed for the sampled turn-ups and leaf layouts.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend for ``chance_depth`` cut-offs.

    Raises
    ------
    ValueError
        If ``state`` is not in the play phase.
    NotImplementedError
        If ``chance_depth`` is set with ``flip_timing = "immediate"``.

    Attributes
    ----------
    nodes : int
        Trick-start positions expanded so far (a cost measure).
    leaf_solves : int
        Double-dummy solves made at ``chance_depth`` cut-offs.
    """

    def __init__(
        self,
        game: TwoHandedEuchre,
        state: TwoHandedState,
        prune_equivalent: bool = True,
        *,
        chance_depth: int | None = None,
        chance_samples: int | None = None,
        leaf_layouts: int = 12,
        seed: int = 0,
        backend: str = "numba",
    ) -> None:
        if state.phase != Phase.PLAY:
            raise ValueError("the chance solver needs a play-phase state")
        tables = trump_tables(state.trump)
        cfg = game.config
        self.state = state
        self.caller = state.caller
        self.prune = prune_equivalent
        self.immediate = cfg.flip_timing == "immediate"
        if chance_depth is not None and self.immediate:
            raise NotImplementedError("chance_depth needs flip_timing = 'after_trick'")
        self._budget = _UNLIMITED if chance_depth is None else chance_depth
        self._samples = chance_samples
        self._leaf_layouts = leaf_layouts
        self._rng = np.random.default_rng(seed)
        self._backend = backend
        self._trump = state.trump
        self._eff = tables.eff_suit
        self._strength = tables.strength
        self._suit_masks = tables.suit_masks
        self._order = tuple(
            tuple(sorted(_bits(m), key=lambda c: -tables.strength[c])) for m in tables.suit_masks
        )
        self._net = tuple(cfg.score(t)[0] - cfg.score(t)[1] for t in range(cfg.total_tricks + 1))

        avail, cov, pool = [0, 0], [0, 0], 0
        for p in (0, 1):
            avail[p] = state.hands[p]
            for top, under in zip(state.up[p], state.down[p], strict=True):
                if top != NO_CARD:
                    avail[p] |= 1 << top
                    if under != NO_CARD:
                        cov[p] |= 1 << top
                if under != NO_CARD:
                    pool |= 1 << under
        self._avail = (avail[0], avail[1])
        self._cov = (cov[0], cov[1])
        self._pool = pool
        # After-trick flips owed for covering cards already played to this trick.
        self._pending = tuple(q for q, _ in state.pending_flips)
        self._memo: dict[tuple, float] = {}
        self._leaf_memo: dict[tuple, float] = {}
        self.nodes = 0
        self.leaf_solves = 0

    # ----------------------------------------------------------------- helpers
    def _candidates(self, mask: int, cover: int, unplayed: int) -> list[int]:
        """Return the cards of ``mask`` to search, strongest first.

        Two cards of one effective suit with no unplayed card between them are
        interchangeable, unless one still covers a face-down card. Unseen cards count
        as unplayed, and so do cards in the current trick.
        """
        if not self.prune:
            return sorted(_bits(mask), key=lambda c: -self._strength[c])
        out = []
        for e in range(4):
            if not mask & self._suit_masks[e]:
                continue
            prev = False
            for c in self._order[e]:
                b = 1 << c
                if not unplayed & b:
                    continue
                if mask & b:
                    plain = not cover & b
                    if not (prev and plain):
                        out.append(c)
                    prev = plain
                else:
                    prev = False
        if len(out) > 1:
            out.sort(key=lambda c: -self._strength[c])
        return out

    def _outcomes(self, pool: int) -> list[int]:
        """Return the cards a turn-up is averaged over (all, or a random sample)."""
        cards = _bits(pool)
        m = self._samples
        if m is not None and len(cards) > m:
            picks = self._rng.choice(len(cards), size=m, replace=False)
            cards = [cards[int(i)] for i in sorted(picks)]
        return cards

    def _draw(
        self,
        avail: tuple[int, int],
        pool: int,
        owners: tuple[int, ...],
        cont: Callable[[tuple[int, int], int], float],
    ) -> float:
        """Average ``cont`` over the cards turned up for each seat in ``owners``."""
        if not owners:
            return cont(avail, pool)
        p, rest = owners[0], owners[1:]
        cards = self._outcomes(pool)
        total = 0.0
        for x in cards:
            a = [avail[0], avail[1]]
            a[p] |= 1 << x
            total += self._draw((a[0], a[1]), pool & ~(1 << x), rest, cont)
        return total / len(cards)

    def _reveal(self, avail, cov, pool, owners, leader, won, budget) -> float:
        """Return the value at a trick end where ``owners`` turn up a card each."""
        if not owners:
            return self._start(avail[0], avail[1], cov[0], cov[1], pool, leader, won, budget)
        if budget <= 0:
            return self._leaf(avail, cov, pool, owners, leader, won)
        p, rest = owners[0], owners[1:]
        cards = self._outcomes(pool)
        total = 0.0
        for x in cards:
            a = [avail[0], avail[1]]
            a[p] |= 1 << x
            total += self._reveal((a[0], a[1]), cov, pool & ~(1 << x), rest, leader, won,
                                  budget - 1)  # fmt: skip
        return total / len(cards)

    def _leaf(self, avail, cov, pool, owners, leader, won) -> float:
        """Return the mean double-dummy value over layouts of the unseen cards."""
        key = (avail, cov, pool, owners, leader, won)
        v = self._leaf_memo.get(key)
        if v is not None:
            return v
        cards = _bits(pool)
        covered = [(p, c) for p in (0, 1) for c in _bits(cov[p])]
        n_owed = len(owners)
        if math.factorial(len(cards)) <= self._leaf_layouts:
            layouts = list(itertools.permutations(cards))
        else:
            layouts = [
                [int(c) for c in self._rng.permutation(cards)] for _ in range(self._leaf_layouts)
            ]
        tricks_won = [0, 0]
        tricks_won[self.caller] = won
        total = 0.0
        for perm in layouts:
            hands = [avail[0] & ~cov[0], avail[1] & ~cov[1]]
            for p, x in zip(owners, perm[:n_owed], strict=True):
                hands[p] |= 1 << x
            up = [[NO_CARD] * 4, [NO_CARD] * 4]
            down = [[NO_CARD] * 4, [NO_CARD] * 4]
            used = [0, 0]
            owned = hands[0] | hands[1]
            for (p, c), x in zip(covered, perm[n_owed:], strict=True):
                up[p][used[p]], down[p][used[p]] = c, x
                used[p] += 1
                owned |= (1 << c) | (1 << x)
            st = replace(
                self.state,
                hands=(hands[0], hands[1]),
                up=(tuple(up[0]), tuple(up[1])),
                down=(tuple(down[0]), tuple(down[1])),
                played=_ALL_CARDS & ~owned,
                trick=(),
                pending_flips=(),
                leader=leader,
                to_act=leader,
                tricks_won=(tricks_won[0], tricks_won[1]),
            )
            total += self._net[make_solver(st, self._backend).caller_tricks()]
            self.leaf_solves += 1
        v = total / len(layouts)
        self._leaf_memo[key] = v
        return v

    # ------------------------------------------------------------------ search
    def _start(self, a0, a1, c0, c1, pool, leader, won, budget) -> float:
        """Return the expected caller net points from the start of a trick."""
        if not a0 | a1:
            return self._net[won]
        key = (a0, a1, c0, c1, pool, leader, won, budget)
        v = self._memo.get(key)
        if v is not None:
            return v
        self.nodes += 1
        avail, cov = (a0, a1), (c0, c1)
        values = [
            self._lead(avail, cov, pool, leader, lead, won, (), budget)
            for lead in self._candidates(avail[leader], cov[leader], a0 | a1 | pool)
        ]
        v = max(values) if leader == self.caller else min(values)
        self._memo[key] = v
        return v

    def _lead(self, avail, cov, pool, leader, lead, won, pending, budget) -> float:
        """Return the expected value once ``leader`` has led ``lead``."""
        b = 1 << lead
        a, c = list(avail), list(cov)
        a[leader] &= ~b
        if not c[leader] & b:
            return self._follow((a[0], a[1]), cov, pool, leader, lead, won, pending, budget)
        c[leader] &= ~b
        cv = (c[0], c[1])
        if self.immediate:
            return self._draw(
                (a[0], a[1]),
                pool,
                (leader,),
                lambda aa, pp: self._follow(aa, cv, pp, leader, lead, won, pending, budget),
            )
        return self._follow((a[0], a[1]), cv, pool, leader, lead, won, (*pending, leader),
                            budget)  # fmt: skip

    def _follow(self, avail, cov, pool, leader, lead, won, pending, budget) -> float:
        """Return the expected value of the follower's best reply to ``lead``."""
        f = 1 - leader
        follow = avail[f] & self._suit_masks[self._eff[lead]] or avail[f]
        unplayed = avail[0] | avail[1] | pool | (1 << lead)
        values = [
            self._follow_card(avail, cov, pool, leader, lead, won, pending, card, budget)
            for card in self._candidates(follow, cov[f], unplayed)
        ]
        return max(values) if f == self.caller else min(values)

    def _follow_card(self, avail, cov, pool, leader, lead, won, pending, card, budget) -> float:
        """Return the expected value after the follower plays ``card`` to ``lead``."""
        f = 1 - leader
        e = self._eff[lead]
        ce = self._eff[card]
        wins = self._strength[card] > self._strength[lead] if ce == e else ce == self._trump
        winner = f if wins else leader
        won2 = won + (winner == self.caller)
        b = 1 << card
        a, c = list(avail), list(cov)
        a[f] &= ~b
        owed = pending
        if c[f] & b:
            c[f] &= ~b
            owed = (*pending, f)
        return self._reveal((a[0], a[1]), (c[0], c[1]), pool, owed, winner, won2, budget)

    # -------------------------------------------------------------------- API
    def value(self) -> float:
        """Return the caller's expected net points from this state under best play.

        Returns
        -------
        float
            Expected caller points minus defender points for the whole hand.
        """
        values = self.action_values().values()
        return max(values) if self.state.to_act == self.caller else min(values)

    def action_values(self) -> dict[int, float]:
        """Return the caller's expected net points after each legal card.

        Every legal card of the player to act is evaluated (equivalent cards are not
        merged here); both sides then play to maximize their expected points.

        Returns
        -------
        dict of int to float
            Card id to the caller's expected net points for the hand.
        """
        s = self.state
        won = s.tricks_won[self.caller]
        avail, cov, pool, budget = self._avail, self._cov, self._pool, self._budget
        if not s.trick:
            return {
                lead: self._lead(avail, cov, pool, s.leader, lead, won, (), budget)
                for lead in _bits(avail[s.leader])
            }
        lead = s.trick[0]
        f = 1 - s.leader
        follow = avail[f] & self._suit_masks[self._eff[lead]] or avail[f]
        return {
            card: self._follow_card(
                avail, cov, pool, s.leader, lead, won, self._pending, card, budget
            )
            for card in _bits(follow)
        }


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out
