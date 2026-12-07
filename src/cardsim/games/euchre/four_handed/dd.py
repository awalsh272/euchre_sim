"""Double-dummy (perfect-information) solver for four-handed partnership euchre.

Given a fully known play-phase deal, :class:`DoubleDummySolver` computes how many
tricks the makers' side takes when all seats play perfectly. Scores are a monotone
function of that count, so solving tricks is enough for the point value.

Method
------
A boolean *threshold* search, ``reach(need)``: can the makers take at least ``need`` of
the remaining tricks? Seats on the makers' side are OR nodes and defenders AND nodes,
card by card within a trick (3 cards when the maker is alone, else 4). At each trick
boundary the result is cached per ``(played, leader)`` as lower and upper bounds on
the makers' remaining tricks, so successive thresholds of a value search share work.

Two cards held by the same seat are *equivalent* when they are in the same effective
suit and no card that was unplayed at the start of the trick lies between them; only
one card of each such run is searched. Leads are tried strongest first; a follower
tries the cheapest card that takes the lead first, then its lowest card (lowest first
when its partner is winning the trick).

:mod:`cardsim.games.euchre.four_handed.dd_numba` is the compiled port; this module is
the readable reference and the tests check that they agree.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from cardsim.games.euchre.four_handed.game import Phase, next_seat, trick_seats
from cardsim.games.euchre.rules import trump_tables

if TYPE_CHECKING:
    from cardsim.games.euchre.four_handed.game import FourHandedEuchre, FourHandedState

__all__ = [
    "BACKENDS",
    "DoubleDummySolver",
    "PlayMetrics",
    "evaluate_play",
    "make_solver",
    "play_metrics",
    "with_call",
]

BACKENDS = ("numba", "python")


def with_call(
    game: FourHandedEuchre,
    state: FourHandedState,
    trump: int,
    maker: int,
    alone: bool = False,
    discard: int | None = None,
) -> FourHandedState:
    """Return ``state`` moved to the start of play with ``maker`` having named ``trump``.

    The bidding sequence is not checked, which lets bid analysis value every bid from
    one deal. When ``trump`` is the upcard's suit the call is an order-up: the dealer
    picks the upcard up and discards ``discard`` (default: by
    :func:`~cardsim.games.euchre.four_handed.agents.choose_discard`), unless the dealer
    sits out.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    state : FourHandedState
        A round-1 or round-2 bidding state (only the cards and dealer are used).
    trump : int
        Trump suit index.
    maker : int
        Seat naming trump.
    alone : bool, default False
        Whether the maker goes alone.
    discard : int, optional
        The dealer's discard after an order-up.

    Returns
    -------
    FourHandedState
        A play-phase state with no cards played.
    """
    from cardsim.games.euchre.four_handed.agents import choose_discard

    up = 1 << state.upcard
    out = (maker + 2) & 3 if alone else -1
    hands = list(state.hands)
    kitty = state.kitty & ~up
    picked = False
    order_up = trump == game.spec.suit(state.upcard) and state.phase == Phase.BID_R1
    if order_up and out != state.dealer:
        hands[state.dealer] |= up
        if discard is None:
            discard = choose_discard(hands[state.dealer], trump, state.upcard)
        hands[state.dealer] &= ~(1 << discard)
        kitty |= 1 << discard
        picked = True
    else:
        kitty |= up
        discard = -1
    lead = next_seat(state.dealer, out)
    return replace(state, hands=tuple(hands), kitty=kitty, phase=Phase.PLAY, trump=trump,
                   maker=maker, alone=alone, out=out, picked_up=picked,
                   discard=discard if picked else -1, leader=lead, to_act=lead)  # fmt: skip


class DoubleDummySolver:
    """Exact trick solver for one fully known four-handed euchre world.

    Parameters
    ----------
    state : FourHandedState
        A play-phase state in which every card is known (for example a
        determinization). Mid-trick states are supported.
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
        tables = trump_tables(state.trump)
        self.state = state
        self.maker_side = state.maker & 1
        self.prune = prune_equivalent
        self._eff = tables.eff_suit
        self._strength = tables.strength
        self._masks = tables.suit_masks
        self._trump = state.trump
        self._order = tuple(
            tuple(sorted(_bits(m), key=lambda c: -tables.strength[c])) for m in tables.suit_masks
        )
        self._owned = state.hands
        self._seats = tuple(trick_seats(p, state.out) for p in range(4))
        self._n = len(self._seats[0])
        self._memo: dict[int, tuple[int, int]] = {}
        self.nodes = 0

    # ----------------------------------------------------------------- helpers
    def _beats(self, best: int, card: int) -> bool:
        be, ce = self._eff[best], self._eff[card]
        if ce == be:
            return self._strength[card] > self._strength[best]
        return ce == self._trump

    def _candidates(self, mask: int, before: int) -> list[int]:
        """Return the cards of ``mask`` to search, strongest first (one per run)."""
        out = []
        for e in range(4):
            if not mask & self._masks[e]:
                continue
            prev = False
            for c in self._order[e]:
                b = 1 << c
                if before & b:
                    continue
                if mask & b:
                    if not (self.prune and prev):
                        out.append(c)
                    prev = True
                else:
                    prev = False
        out.sort(key=lambda c: -self._strength[c])
        return out

    def _ordered(self, seat: int, played: int, before: int, pos: int, lead: int,
                 wseat: int, wcard: int) -> list[int]:  # fmt: skip
        avail = self._owned[seat] & ~played
        if pos == 0:
            return self._candidates(avail, before)
        follow = avail & self._masks[self._eff[lead]] or avail
        cands = self._candidates(follow, before)
        winners = [c for c in cands if self._beats(wcard, c)]
        losers = [c for c in cands if not self._beats(wcard, c)]
        winners.reverse()
        losers.reverse()
        if (wseat & 1) == (seat & 1):
            return losers + winners
        return winners + losers

    # ------------------------------------------------------------------ search
    def _search(self, played: int, before: int, leader: int, pos: int, lead: int,
                wseat: int, wcard: int, need: int) -> bool:  # fmt: skip
        """Return whether the makers can take ``need`` more tricks from this point."""
        if pos == self._n:
            need -= (wseat & 1) == self.maker_side
            return self._search(played, played, wseat, 0, -1, -1, -1, need)
        key = 0
        if pos == 0:
            if need <= 0:
                return True
            rem = (self._owned[leader] & ~played).bit_count()
            if need > rem:
                return False
            key = played | (leader << 24)
            lo, hi = self._memo.get(key, (0, rem))
            if lo >= need:
                return True
            if hi < need:
                return False
            self.nodes += 1
        seat = self._seats[leader][pos]
        maker_moves = (seat & 1) == self.maker_side
        result = not maker_moves
        for c in self._ordered(seat, played, before, pos, lead, wseat, wcard):
            if pos == 0:
                nl, nws, nwc = c, seat, c
            elif self._beats(wcard, c):
                nl, nws, nwc = lead, seat, c
            else:
                nl, nws, nwc = lead, wseat, wcard
            if self._search(played | (1 << c), before, leader, pos + 1, nl, nws, nwc,
                            need) == maker_moves:  # fmt: skip
                result = maker_moves
                break
        if pos == 0:
            lo, hi = self._memo.get(key, (0, rem))
            self._memo[key] = (need, hi) if result else (lo, need - 1)
        return result

    def _value(self, played: int, before: int, leader: int, pos: int, lead: int,
               wseat: int, wcard: int, rem: int) -> int:  # fmt: skip
        """Return the largest ``need`` in ``[0, rem]`` the makers can reach."""
        lo, hi = 0, rem
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if self._search(played, before, leader, pos, lead, wseat, wcard, mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _root(self) -> tuple[int, int, int, int, int]:
        """Return ``(before, pos, lead, wseat, wcard)`` for the current trick."""
        s = self.state
        before = s.played
        lead = wseat = wcard = -1
        for i, c in enumerate(s.trick):
            before &= ~(1 << c)
            seat = self._seats[s.leader][i]
            if i == 0:
                lead, wseat, wcard = c, seat, c
            elif self._beats(wcard, c):
                wseat, wcard = seat, c
        return before, len(s.trick), lead, wseat, wcard

    # -------------------------------------------------------------------- API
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
        return self._value(s.played, before, s.leader, pos, lead, wseat, wcard, rem)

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

        Every legal card of the seat to act is evaluated (equivalent cards are not
        merged here), and all seats play perfectly afterwards.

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
        avail = self._owned[seat] & ~s.played
        if pos:
            avail = avail & self._masks[self._eff[lead]] or avail
        out = {}
        for c in _bits(avail):
            if pos == 0:
                nl, nws, nwc = c, seat, c
            elif self._beats(wcard, c):
                nl, nws, nwc = lead, seat, c
            else:
                nl, nws, nwc = lead, wseat, wcard
            out[c] = won + self._value(s.played | (1 << c), before, s.leader, pos + 1, nl,
                                       nws, nwc, rem)  # fmt: skip
        return out


@dataclass(frozen=True)
class PlayMetrics:
    """Outcome metrics of a hand from one seat's point of view.

    Parameters
    ----------
    ev : float
        Net points for the seat's side (points scored minus points conceded).
    make : float
        1 if the makers make it, else 0.
    march : float
        1 if the makers take all five tricks, else 0.
    euchred : float
        1 if the makers are euchred, else 0.
    maker_tricks : float
        Tricks taken by the makers' side.
    """

    ev: float
    make: float
    march: float
    euchred: float
    maker_tricks: float

    def to_dict(self) -> dict[str, float]:
        """Return the metrics as a plain dict.

        Returns
        -------
        dict of str to float
            Metric name to value.
        """
        return {"ev": self.ev, "make": self.make, "march": self.march,
                "euchred": self.euchred, "maker_tricks": self.maker_tricks}  # fmt: skip


def play_metrics(
    game: FourHandedEuchre, maker: int, alone: bool, player: int, maker_tricks: int
) -> PlayMetrics:
    """Turn the makers' trick count into :class:`PlayMetrics` for ``player``'s side.

    Parameters
    ----------
    game : FourHandedEuchre
        Game, used for the scoring rules.
    maker : int
        Maker seat.
    alone : bool
        Whether the maker went alone.
    player : int
        Seat whose side's net points are reported as ``ev``.
    maker_tricks : int
        Tricks taken by the makers' side.

    Returns
    -------
    PlayMetrics
        The metrics.
    """
    cfg = game.config
    net = cfg.maker_value(maker_tricks, alone)
    made = maker_tricks >= cfg.tricks_to_make
    return PlayMetrics(
        ev=float(net if (player & 1) == (maker & 1) else -net),
        make=float(made),
        march=float(maker_tricks == cfg.total_tricks),
        euchred=float(not made),
        maker_tricks=float(maker_tricks),
    )


def make_solver(state: FourHandedState, backend: str = "numba", prune_equivalent: bool = True):
    """Build a double-dummy solver for ``state`` with the chosen backend.

    Parameters
    ----------
    state : FourHandedState
        Fully known play-phase state.
    backend : {"numba", "python"}, default "numba"
        ``"numba"`` uses :mod:`cardsim.games.euchre.four_handed.dd_numba`; ``"python"``
        uses :class:`DoubleDummySolver`. Both give identical results.
    prune_equivalent : bool, default True
        Search only one card of each run of equivalent cards.

    Returns
    -------
    DoubleDummySolver or NumbaDoubleDummySolver
        A solver with ``maker_tricks``, ``remaining_maker_tricks`` and
        ``action_values`` methods.

    Raises
    ------
    ValueError
        If ``backend`` is unknown.
    """
    if backend == "python":
        return DoubleDummySolver(state, prune_equivalent)
    if backend == "numba":
        from cardsim.games.euchre.four_handed.dd_numba import NumbaDoubleDummySolver

        return NumbaDoubleDummySolver(state, prune_equivalent)
    raise ValueError(f"backend must be one of {BACKENDS}")


def evaluate_play(
    game: FourHandedEuchre,
    world: FourHandedState,
    player: int | None = None,
    backend: str = "numba",
) -> dict[int, dict[str, float]]:
    """Return double-dummy metrics for every legal card in a fully known world.

    This has the ``evaluate_actions`` shape :func:`cardsim.solvers.pimc.pimc` expects.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    world : FourHandedState
        Play-phase state with every card known.
    player : int, optional
        Seat whose side's net points are ``ev``; defaults to the seat to act.
    backend : {"numba", "python"}, default "numba"
        Solver backend.

    Returns
    -------
    dict of int to dict of str to float
        Card id to its metrics (see :class:`PlayMetrics`).
    """
    if player is None:
        player = world.to_act
    values = make_solver(world, backend).action_values()
    return {
        card: play_metrics(game, world.maker, world.alone, player, t).to_dict()
        for card, t in values.items()
    }


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out
