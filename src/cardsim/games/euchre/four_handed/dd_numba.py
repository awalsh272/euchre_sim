"""Numba-compiled double-dummy solver for four-handed euchre.

A compiled port of :class:`cardsim.games.euchre.four_handed.dd.DoubleDummySolver`,
which stays the readable reference: the same threshold search, trick-boundary bound
cache, equivalence pruning and move ordering. The tests check that the two agree.

The first call compiles the search (cached on disk afterwards).
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from cardsim.games.euchre.four_handed.game import Phase, trick_seats
from cardsim.games.euchre.rules import trump_tables

if TYPE_CHECKING:
    from cardsim.games.euchre.four_handed.game import FourHandedState

__all__ = ["NumbaDoubleDummySolver"]

_TT_BITS = 18
_TT_MASK = (1 << _TT_BITS) - 1
_TT_PROBES = 4
_GEN_SHIFT = 26  # cache keys are played (24 bits) | leader << 24 | generation << 26


class _Table:
    """Process-wide cache storage shared by every solver (entries tagged by generation)."""

    keys = np.full(1 << _TT_BITS, -1, dtype=np.int64)
    vals = np.zeros(1 << _TT_BITS, dtype=np.int64)
    gen = 0

    @classmethod
    def next_gen(cls) -> int:
        cls.gen += 1
        return cls.gen


@njit(cache=True)
def _tt_slot(key):
    h = key * np.int64(-7046029254386353131)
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
def _trump_arrays(trump: int):
    """Return ``(eff, strength, masks, order, order_len)`` arrays for ``trump``."""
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
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


@njit(cache=True)
def _beats(best, card, eff, strength, trump):
    be = eff[best]
    ce = eff[card]
    if ce == be:
        return strength[card] > strength[best]
    return ce == trump


@njit(cache=True)
def _candidates(mask, before, prune, masks, order, order_len, strength, buf, row):
    """Write the searchable cards of ``mask`` (one per run) strongest first; return count."""
    n = 0
    for e in range(4):
        if (mask & masks[e]) == 0:
            continue
        prev = False
        for k in range(order_len[e]):
            c = order[e, k]
            b = np.int64(1) << c
            if before & b:
                continue
            if mask & b:
                if not (prune and prev):
                    buf[row, n] = c
                    n += 1
                prev = True
            else:
                prev = False
    # insertion sort by strength, strongest first
    for i in range(1, n):
        c = buf[row, i]
        j = i - 1
        while j >= 0 and strength[buf[row, j]] < strength[c]:
            buf[row, j + 1] = buf[row, j]
            j -= 1
        buf[row, j + 1] = c
    return n


@njit(cache=True)
def _search(played, before, leader, pos, lead, wseat, wcard, need, ms, n_act, trump, prune,
            eff, strength, masks, order, order_len, owned, seats, keys, vals, gen,
            buf, obuf):  # fmt: skip
    key = np.int64(0)
    lo = 0
    hi = 0
    if pos == 0:
        if need <= 0:
            return True
        hi = _popcount(owned[leader] & ~played)
        if need > hi:
            return False
        key = played | (np.int64(leader) << 24) | (np.int64(gen) << _GEN_SHIFT)
        v = _tt_get(keys, vals, key)
        if v >= 0:
            lo = v & 255
            hi = v >> 8
            if lo >= need:
                return True
            if hi < need:
                return False
    seat = seats[leader, pos]
    maker_moves = (seat & 1) == ms
    row = _popcount(played)
    avail = owned[seat] & ~played
    if pos > 0:
        follow = avail & masks[eff[lead]]
        if follow:
            avail = follow
    n = _candidates(avail, before, prune, masks, order, order_len, strength, buf, row)
    # move order into obuf[row]: lead strongest first; follow cheapest winner / lowest
    m = 0
    if pos == 0:
        for i in range(n):
            obuf[row, i] = buf[row, i]
        m = n
    else:
        partner_wins = (wseat & 1) == (seat & 1)
        for phase in range(2):
            want_win = (phase == 0) != partner_wins
            for i in range(n - 1, -1, -1):
                c = buf[row, i]
                if _beats(wcard, c, eff, strength, trump) == want_win:
                    obuf[row, m] = c
                    m += 1
    result = not maker_moves
    for i in range(m):
        c = obuf[row, i]
        if pos == 0:
            nl = c
            nws = seat
            nwc = c
        elif _beats(wcard, c, eff, strength, trump):
            nl = lead
            nws = seat
            nwc = c
        else:
            nl = lead
            nws = wseat
            nwc = wcard
        cp = played | (np.int64(1) << c)
        cb = before
        cl = leader
        cpos = pos + 1
        cneed = need
        if cpos == n_act:  # the trick is complete: its winner leads the next one
            cb = cp
            cl = nws
            cpos = 0
            nl = -1
            nws = -1
            nwc = -1
            if (cl & 1) == ms:
                cneed = need - 1
        r = _search(cp, cb, cl, cpos, nl, nws, nwc, cneed, ms, n_act, trump, prune, eff,
                    strength, masks, order, order_len, owned, seats, keys, vals, gen, buf,
                    obuf)  # fmt: skip
        if r == maker_moves:
            result = maker_moves
            break
    if pos == 0:
        if result:
            lo = need
        else:
            hi = need - 1
        _tt_put(keys, vals, key, lo | (hi << 8), gen)
    return result


@njit(cache=True)
def _value(played, before, leader, pos, lead, wseat, wcard, rem, ms, n_act, trump, prune,
           eff, strength, masks, order, order_len, owned, seats, keys, vals, gen,
           buf, obuf):  # fmt: skip
    lo = 0
    hi = rem
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if _search(played, before, leader, pos, lead, wseat, wcard, mid, ms, n_act, trump,
                   prune, eff, strength, masks, order, order_len, owned, seats, keys, vals,
                   gen, buf, obuf):  # fmt: skip
            lo = mid
        else:
            hi = mid - 1
    return lo


class NumbaDoubleDummySolver:
    """Compiled exact trick solver for one fully known four-handed euchre world.

    Same interface and results as
    :class:`cardsim.games.euchre.four_handed.dd.DoubleDummySolver`.

    Parameters
    ----------
    state : FourHandedState
        A play-phase state in which every card is known. Mid-trick states are supported.
    prune_equivalent : bool, default True
        Search only one card of each run of equivalent cards.

    Raises
    ------
    ValueError
        If ``state`` is not in the play phase.
    """

    def __init__(self, state: FourHandedState, prune_equivalent: bool = True) -> None:
        if state.phase != Phase.PLAY:
            raise ValueError("the double-dummy solver needs a play-phase state")
        self.state = state
        self.maker_side = state.maker & 1
        eff, strength, masks, order, order_len = _trump_arrays(state.trump)
        self._eff, self._strength, self._masks = eff, strength, masks
        owned = np.array(state.hands, dtype=np.int64)
        seats = np.array([trick_seats(p, state.out) + (-1,) * (state.out >= 0)
                          for p in range(4)], dtype=np.int64)  # fmt: skip
        self._seats = seats
        self._n = 3 if state.out >= 0 else 4
        self._args = (self.maker_side, self._n, state.trump, prune_equivalent, eff, strength,
                      masks, order, order_len, owned, seats, _Table.keys, _Table.vals,
                      _Table.next_gen(), np.zeros((25, 8), dtype=np.int64),
                      np.zeros((25, 8), dtype=np.int64))  # fmt: skip

    def _beats(self, best: int, card: int) -> bool:
        return bool(_beats(best, card, self._eff, self._strength, self.state.trump))

    def _root(self) -> tuple[int, int, int, int, int]:
        s = self.state
        before = s.played
        lead = wseat = wcard = -1
        for i, c in enumerate(s.trick):
            before &= ~(1 << c)
            seat = int(self._seats[s.leader, i])
            if i == 0:
                lead, wseat, wcard = c, seat, c
            elif self._beats(wcard, c):
                wseat, wcard = seat, c
        return before, len(s.trick), lead, wseat, wcard

    def remaining_maker_tricks(self) -> int:
        """Return the makers' minimax number of tricks still to be won.

        Returns
        -------
        int
            Tricks the makers take from this state on (the current trick included).
        """
        s = self.state
        before, pos, lead, wseat, wcard = self._root()
        rem = 5 - sum(s.tricks_won)
        return int(_value(s.played, before, s.leader, pos, lead, wseat, wcard, rem, *self._args))

    def maker_tricks(self) -> int:
        """Return the makers' total trick count under perfect play.

        Returns
        -------
        int
            Tricks already won by the makers plus :meth:`remaining_maker_tricks`.
        """
        return self.state.tricks_won[self.maker_side] + self.remaining_maker_tricks()

    def action_values(self) -> dict[int, int]:
        """Return the makers' final trick count after each legal card.

        Returns
        -------
        dict of int to int
            Card id to the makers' total tricks at the end of the hand.
        """
        s = self.state
        won = s.tricks_won[self.maker_side]
        rem = 5 - sum(s.tricks_won)
        before, pos, lead, wseat, wcard = self._root()
        seat = s.to_act
        avail = s.hands[seat] & ~s.played
        if pos:
            avail = avail & int(self._masks[self._eff[lead]]) or avail
        out = {}
        for c in _bits(avail):
            if pos == 0:
                nl, nws, nwc = c, seat, c
            elif self._beats(wcard, c):
                nl, nws, nwc = lead, seat, c
            else:
                nl, nws, nwc = lead, wseat, wcard
            played = s.played | (1 << c)
            if pos + 1 == self._n:  # this card completes the trick
                bonus = int((nws & 1) == self.maker_side)
                out[c] = won + bonus + int(_value(played, played, nws, 0, -1, -1, -1, rem - 1,
                                                  *self._args))  # fmt: skip
            else:
                out[c] = won + int(_value(played, before, s.leader, pos + 1, nl, nws, nwc, rem,
                                          *self._args))  # fmt: skip
        return out


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out
