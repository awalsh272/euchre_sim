"""Numba-compiled double-dummy solver for two-handed euchre.

This is a compiled port of :class:`cardsim.games.euchre.two_handed.dd.DoubleDummySolver`, which
stays the readable reference implementation. Both use the same threshold search,
bound cache, equivalence pruning and move ordering; see :mod:`cardsim.games.euchre.two_handed.dd`
for the method. The tests check that the two agree.

The first call compiles the search (cached on disk afterwards, so later processes
start quickly).
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from cardsim.games.euchre.rules import trump_tables
from cardsim.games.euchre.two_handed.game import NO_CARD, Phase

if TYPE_CHECKING:
    from cardsim.games.euchre.two_handed.game import TwoHandedState

__all__ = ["NumbaDoubleDummySolver"]

_NO_LIMIT = 1 << 20

_TT_BITS = 18
_TT_MASK = (1 << _TT_BITS) - 1
_TT_PROBES = 4
_GEN_SHIFT = 25  # cache keys are played (24 bits) | leader << 24 | generation << 25


class _Table:
    """Process-wide cache storage shared by every solver.

    Each solver tags its entries with its own generation number, so the table never
    needs clearing and entries of other solvers are never matched (only overwritten,
    which loses cached work but never changes a result).
    """

    keys = np.full(1 << _TT_BITS, -1, dtype=np.int64)
    vals = np.zeros(1 << _TT_BITS, dtype=np.int64)
    gen = 0

    @classmethod
    def next_gen(cls) -> int:
        cls.gen += 1
        return cls.gen


@njit(cache=True)
def _tt_slot(key):
    h = key * np.int64(-7046029254386353131)  # 0x9E3779B97F4A7C15 as signed int64
    return (h >> 40) & _TT_MASK


@njit(cache=True)
def _tt_get(keys, vals, key):
    base = _tt_slot(key)
    for k in range(_TT_PROBES):
        i = (base + k) & _TT_MASK
        if keys[i] == key:
            return vals[i]
    return -1


@njit(cache=True)
def _tt_put(keys, vals, key, value, gen):
    base = _tt_slot(key)
    for k in range(_TT_PROBES):
        i = (base + k) & _TT_MASK
        if keys[i] == key or keys[i] < 0 or (keys[i] >> _GEN_SHIFT) != gen:
            keys[i] = key
            vals[i] = value
            return
    keys[base] = key
    vals[base] = value


@cache
def _trump_arrays(trump: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(eff, strength, suit_masks, order, order_len)`` arrays for ``trump``."""
    t = trump_tables(trump)
    eff = np.array(t.eff_suit, dtype=np.int64)
    strength = np.array(t.strength, dtype=np.int64)
    masks = np.array(t.suit_masks, dtype=np.int64)
    order = np.full((4, 8), -1, dtype=np.int64)
    order_len = np.zeros(4, dtype=np.int64)
    for s in range(4):
        cards = sorted((c for c in range(24) if t.eff_suit[c] == s), key=lambda c: -t.strength[c])
        order[s, : len(cards)] = cards
        order_len[s] = len(cards)
    for arr in (eff, strength, masks, order, order_len):
        arr.flags.writeable = False
    return eff, strength, masks, order, order_len


@njit(cache=True)
def _popcount(x):
    # Card masks fit in 32 bits, so a 32-bit SWAR count never overflows int64.
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


@njit(cache=True)
def _avail(p, played, owned, tops, unders):
    m = owned[p] & ~played
    for i in range(4):
        t = tops[p, i]
        if t != 0 and (played & t) == 0:
            m &= ~unders[p, i]
    return m


@njit(cache=True)
def _collect(
    mask, before, suit, ascending, lo, hi, cover, prune, strength, order, order_len, buf, row, n
):
    """Append searchable cards of ``suit`` in ``mask`` with strength in ``(lo, hi)``."""
    length = order_len[suit]
    prev = False
    for k in range(length):
        c = order[suit, length - 1 - k] if ascending else order[suit, k]
        b = np.int64(1) << c
        if before & b:
            continue
        st = strength[c]
        if (mask & b) and lo < st < hi:
            plain = (cover & b) == 0
            if not (prune and prev and plain):
                buf[row, n] = c
                n += 1
            prev = plain
        else:
            prev = False
    return n


@njit(cache=True)
def _reach(played, leader, need, caller, trump, total, prune, eff, strength, masks, order,
           order_len, owned, tops, unders, cover, keys, vals, gen, buf):  # fmt: skip
    if need <= 0:
        return True
    rem = (total - _popcount(played)) >> 1
    if need > rem:
        return False
    key = played | (leader << 24) | (gen << _GEN_SHIFT)
    lo = 0
    hi = rem
    v = _tt_get(keys, vals, key)
    if v >= 0:
        lo = v & 255
        hi = v >> 8
        if lo >= need:
            return True
        if hi < need:
            return False

    caller_leads = leader == caller
    follower = 1 - leader
    caller_follows = follower == caller
    result = not caller_leads
    row = _popcount(played)
    row2 = row + 1

    avail_l = _avail(leader, played, owned, tops, unders)
    nl = 0
    for k in range(4):
        s = (trump + k) % 4
        if avail_l & masks[s]:
            nl = _collect(avail_l, played, s, False, -1, _NO_LIMIT, cover[leader], prune,
                          strength, order, order_len, buf, row, nl)  # fmt: skip

    for i in range(nl):
        lead = buf[row, i]
        p2 = played | (np.int64(1) << lead)
        avail_f = _avail(follower, p2, owned, tops, unders)
        e = eff[lead]
        cf = cover[follower]
        follow = avail_f & masks[e]
        if follow:
            nw = _collect(follow, played, e, True, strength[lead], _NO_LIMIT, cf, prune,
                          strength, order, order_len, buf, row2, 0)  # fmt: skip
            nf = _collect(follow, played, e, True, -1, strength[lead], cf, prune,
                          strength, order, order_len, buf, row2, nw)  # fmt: skip
        else:
            nw = 0
            if e != trump:
                nw = _collect(avail_f, played, trump, True, -1, _NO_LIMIT, cf, prune,
                              strength, order, order_len, buf, row2, 0)  # fmt: skip
            nf = nw
            for s in range(4):
                if s != trump and avail_f & masks[s]:
                    nf = _collect(avail_f, played, s, True, -1, _NO_LIMIT, cf, prune,
                                  strength, order, order_len, buf, row2, nf)  # fmt: skip

        ok = not caller_follows
        for j in range(nf):
            card = buf[row2, j]
            winner = follower if j < nw else leader
            sub = need - 1 if winner == caller else need
            r = _reach(p2 | (np.int64(1) << card), winner, sub, caller, trump, total, prune,
                       eff, strength, masks, order, order_len, owned, tops, unders, cover,
                       keys, vals, gen, buf)  # fmt: skip
            if r == caller_follows:
                ok = r
                break
        if ok == caller_leads:
            result = ok
            break

    if result:
        lo = need
    else:
        hi = need - 1
    _tt_put(keys, vals, key, lo | (hi << 8), gen)
    return result


@njit(cache=True)
def _value(played, leader, caller, trump, total, prune, eff, strength, masks, order,
           order_len, owned, tops, unders, cover, keys, vals, gen, buf):  # fmt: skip
    lo = 0
    hi = (total - _popcount(played)) >> 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if _reach(played, leader, mid, caller, trump, total, prune, eff, strength, masks,
                  order, order_len, owned, tops, unders, cover, keys, vals, gen,
                  buf):  # fmt: skip
            lo = mid
        else:
            hi = mid - 1
    return lo


class NumbaDoubleDummySolver:
    """Compiled exact trick solver for one fully known two-handed euchre world.

    It has the same interface and results as
    :class:`cardsim.games.euchre.two_handed.dd.DoubleDummySolver`.

    Parameters
    ----------
    state : TwoHandedState
        A play-phase state in which every card is known. Mid-trick states are
        supported.
    prune_equivalent : bool, default True
        Search only one card of each run of equivalent cards.

    Raises
    ------
    ValueError
        If ``state`` is not in the play phase.
    """

    def __init__(self, state: TwoHandedState, prune_equivalent: bool = True) -> None:
        if state.phase != Phase.PLAY:
            raise ValueError("the double-dummy solver needs a play-phase state")
        self.state = state
        self.caller = state.caller
        eff, strength, masks, order, order_len = _trump_arrays(state.trump)
        self._eff, self._strength, self._masks = eff, strength, masks
        owned = np.zeros(2, dtype=np.int64)
        tops = np.zeros((2, 4), dtype=np.int64)
        unders = np.zeros((2, 4), dtype=np.int64)
        cover = np.zeros(2, dtype=np.int64)
        for p in (0, 1):
            m = state.hands[p]
            for i, (top, under) in enumerate(zip(state.up[p], state.down[p], strict=True)):
                if top != NO_CARD:
                    m |= 1 << top
                if under != NO_CARD:
                    m |= 1 << under
                    if top != NO_CARD:
                        tops[p, i] = 1 << top
                        unders[p, i] = 1 << under
                        cover[p] |= 1 << top
            owned[p] = m
        self._owned, self._tops, self._unders = owned, tops, unders
        total = (int(owned[0]) | int(owned[1]) | state.played).bit_count()
        self._total = total
        self._buf = np.zeros((25, 12), dtype=np.int64)
        self._args = (
            state.caller,
            state.trump,
            total,
            prune_equivalent,
            eff,
            strength,
            masks,
            order,
            order_len,
            owned,
            tops,
            unders,
            cover,
            _Table.keys,
            _Table.vals,
            _Table.next_gen(),
            self._buf,
        )

    def _avail(self, p: int, played: int) -> int:
        return int(_avail(p, played, self._owned, self._tops, self._unders))

    def _boundary_value(self, played: int, leader: int) -> int:
        return int(_value(played, leader, *self._args))

    def _wins(self, lead: int, card: int) -> bool:
        le, ce = self._eff[lead], self._eff[card]
        if ce == le:
            return bool(self._strength[card] > self._strength[lead])
        return bool(ce == self.state.trump)

    def _follow_value(self, played: int, leader: int, lead: int) -> int:
        """Return the caller's remaining tricks once ``lead`` (in ``played``) is led."""
        follower = 1 - leader
        avail = self._avail(follower, played)
        follow = avail & int(self._masks[self._eff[lead]]) or avail
        values = []
        for card in _bits(follow):
            winner = follower if self._wins(lead, card) else leader
            child = self._boundary_value(played | (1 << card), winner)
            values.append(child + (winner == self.caller))
        return max(values) if follower == self.caller else min(values)

    # -------------------------------------------------------------------- API
    def remaining_caller_tricks(self) -> int:
        """Return the caller's minimax number of tricks still to be won.

        Returns
        -------
        int
            Tricks the caller takes from this state on (excluding tricks already won).
        """
        s = self.state
        if s.trick:
            return self._follow_value(s.played, s.leader, s.trick[0])
        return self._boundary_value(s.played, s.leader)

    def caller_tricks(self) -> int:
        """Return the caller's total trick count under perfect play.

        Returns
        -------
        int
            Tricks already won by the caller plus :meth:`remaining_caller_tricks`.
        """
        return self.state.tricks_won[self.caller] + self.remaining_caller_tricks()

    def action_values(self) -> dict[int, int]:
        """Return the caller's final trick count after each legal card.

        Returns
        -------
        dict of int to int
            Card id to the caller's total tricks at the end of the hand.
        """
        s = self.state
        won = s.tricks_won[self.caller]
        p = s.to_act
        avail = self._avail(p, s.played)
        if not s.trick:
            return {
                lead: won + self._follow_value(s.played | (1 << lead), p, lead)
                for lead in _bits(avail)
            }
        lead = s.trick[0]
        follow = avail & int(self._masks[self._eff[lead]]) or avail
        out = {}
        for card in _bits(follow):
            winner = p if self._wins(lead, card) else s.leader
            child = self._boundary_value(s.played | (1 << card), winner)
            out[card] = won + (winner == self.caller) + child
        return out


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out
