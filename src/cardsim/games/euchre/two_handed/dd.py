"""Double-dummy (perfect-information) solver for two-handed euchre.

Given a fully known deal, :class:`DoubleDummySolver` computes the number of tricks the
caller takes when both sides play perfectly. Because every scoring scheme is a monotone
function of the caller's trick count, solving tricks exactly is enough to get the
minimax point value: ``score(minimax_tricks)``.

Method
------
The solver runs a boolean *threshold* search, ``reach(played, leader, need)``: can the
caller win at least ``need`` of the remaining tricks? Caller nodes are an OR over their
cards and defender nodes an AND. The search steps a whole trick at a time (the leader
picks a card, then the follower answers with a legal card). Results are cached per
``(played, leader)`` as lower/upper bounds on the caller's remaining tricks, so
successive thresholds of an exact-value search share work.

Card availability depends only on the set of played cards: a player may play from
their hand, any face-up card not yet played, and any face-down card whose face-up card
has been played. In perfect information the flip timing does not matter, because the
only player who can use a newly turned card has already played to the current trick.

Two cards of the same player are *equivalent* when they are in the same effective suit,
no unplayed card lies between them in rank, and neither is a face-up card covering an
unplayed face-down card. Only one card of each equivalence run is searched.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from cardsim.games.euchre.rules import trump_tables
from cardsim.games.euchre.two_handed.game import NO_CARD, Phase

if TYPE_CHECKING:
    from cardsim.games.euchre.two_handed.game import TwoHandedEuchre, TwoHandedState

__all__ = [
    "DoubleDummySolver",
    "PlayMetrics",
    "evaluate_play",
    "make_solver",
    "play_metrics",
    "with_call",
]


def with_call(game: TwoHandedEuchre, state: TwoHandedState, trump: int, caller: int):
    """Return ``state`` moved to the start of play with ``caller`` having named ``trump``.

    The bidding sequence is not checked, which lets bid analysis value every call
    from one deal (for example the dealer calling without the non-dealer passing).

    Parameters
    ----------
    game : TwoHandedEuchre
        Game, used for the first-lead rule.
    state : TwoHandedState
        A bidding-phase state (only the cards are used).
    trump : int
        Trump suit index.
    caller : int
        Calling seat.

    Returns
    -------
    TwoHandedState
        A play-phase state with no cards played.
    """
    lead = {
        "non_dealer": 1 - state.dealer,
        "dealer": state.dealer,
        "caller": caller,
    }[game.config.first_lead]
    return replace(state, phase=Phase.PLAY, trump=trump, caller=caller, leader=lead, to_act=lead)


class DoubleDummySolver:
    """Exact trick solver for one fully known two-handed euchre world.

    Parameters
    ----------
    state : TwoHandedState
        A play-phase state in which every card is known (for example a
        determinization). Mid-trick states are supported.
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
        tables = trump_tables(state.trump)
        self.state = state
        self.caller = state.caller
        self.prune = prune_equivalent
        self._eff = tables.eff_suit
        self._strength = tables.strength
        self._suit_masks = tables.suit_masks
        self._trump = state.trump
        # Effective-suit cards from strongest to weakest.
        self._order = tuple(
            tuple(sorted(_bits(m), key=lambda c: -tables.strength[c])) for m in tables.suit_masks
        )

        owned, blocked_by, covering = [], [], []
        for p in (0, 1):
            mask = state.hands[p]
            pairs: list[tuple[int, int]] = []
            cover = 0
            for top, under in zip(state.up[p], state.down[p], strict=True):
                if top != NO_CARD:
                    mask |= 1 << top
                if under != NO_CARD:
                    mask |= 1 << under
                    if top != NO_CARD:
                        pairs.append((1 << top, 1 << under))
                        cover |= 1 << top
            owned.append(mask)
            blocked_by.append(tuple(pairs))
            covering.append(cover)
        self._owned = tuple(owned)
        self._pairs = tuple(blocked_by)
        self._covering = tuple(covering)
        self._total = (owned[0] | owned[1] | state.played).bit_count()
        self._memo: dict[int, tuple[int, int]] = {}
        self.nodes = 0

    # ----------------------------------------------------------------- helpers
    def _avail(self, p: int, played: int) -> int:
        mask = self._owned[p] & ~played
        for top, under in self._pairs[p]:
            if not played & top:
                mask &= ~under
        return mask

    def _candidates(self, mask: int, p: int, before: int) -> list[int]:
        """Return the cards of ``mask`` to search, strongest first.

        ``before`` is the played mask at the start of the trick; cards in the current
        trick count as unplayed so they still separate equivalence runs.
        """
        if not self.prune:
            return sorted(_bits(mask), key=lambda c: -self._strength[c])
        plain = ~self._covering[p]
        out = []
        for e in range(4):
            if not mask & self._suit_masks[e]:
                continue
            prev = False
            for c in self._order[e]:
                b = 1 << c
                if before & b:
                    continue
                if mask & b:
                    is_plain = bool(plain & b)
                    if not (prev and is_plain):
                        out.append(c)
                    prev = is_plain
                else:
                    prev = False
        if len(out) > 1:
            out.sort(key=lambda c: -self._strength[c])
        return out

    # ------------------------------------------------------------------ search
    def _reach(self, played: int, leader: int, need: int) -> bool:
        """Return whether the caller can take ``need`` of the remaining tricks."""
        if need <= 0:
            return True
        rem = (self._total - played.bit_count()) >> 1
        if need > rem:
            return False
        key = played | (leader << 32)
        bounds = self._memo.get(key)
        if bounds is None:
            lo, hi = 0, rem
        else:
            lo, hi = bounds
            if lo >= need:
                return True
            if hi < need:
                return False
        self.nodes += 1

        caller_leads = leader == self.caller
        result = not caller_leads
        avail_lead = self._avail(leader, played)
        for lead in self._candidates(avail_lead, leader, played):
            ok = self._reach_follow(played | (1 << lead), played, leader, lead, need)
            if ok == caller_leads:
                result = ok
                break

        if result:
            lo = need
        else:
            hi = need - 1
        self._memo[key] = (lo, hi)
        return result

    def _reach_follow(self, played: int, before: int, leader: int, lead: int, need: int) -> bool:
        """Return whether the caller reaches ``need`` once ``lead`` has been led."""
        follower = 1 - leader
        caller = self.caller
        avail = self._avail(follower, played)
        e = self._eff[lead]
        follow = avail & self._suit_masks[e]
        if not follow:
            follow = avail
        caller_follows = follower == caller
        lead_strength = self._strength[lead]
        trump = self._trump
        winners, losers = [], []
        for card in self._candidates(follow, follower, before):
            ce = self._eff[card]
            wins = self._strength[card] > lead_strength if ce == e else ce == trump
            (winners if wins else losers).append(card)
        # Candidates come strongest first: try the cheapest winner, then the lowest loser.
        need_w = need - (follower == caller)
        for card in reversed(winners):
            ok = self._reach(played | (1 << card), follower, need_w)
            if ok == caller_follows:
                return ok
        need_l = need - (leader == caller)
        for card in reversed(losers):
            ok = self._reach(played | (1 << card), leader, need_l)
            if ok == caller_follows:
                return ok
        return not caller_follows

    def _value(self, test, rem: int, lo: int = 0) -> int:
        """Return the largest ``need`` in ``[lo, rem]`` for which ``test(need)`` holds."""
        hi = rem
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if test(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    # -------------------------------------------------------------------- API
    def remaining_caller_tricks(self) -> int:
        """Return the caller's minimax number of tricks still to be won.

        Returns
        -------
        int
            Tricks the caller takes from this state on (excluding tricks already won).
        """
        s = self.state
        rem = (self._total - (s.played & ~_mask(s.trick)).bit_count()) >> 1
        if s.trick:
            before = s.played & ~(1 << s.trick[0])
            return self._value(
                lambda n: self._reach_follow(s.played, before, s.leader, s.trick[0], n), rem
            )
        return self._value(lambda n: self._reach(s.played, s.leader, n), rem)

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

        Every legal card of the player to act is evaluated (equivalent cards are not
        merged here), and both sides play perfectly afterwards.

        Returns
        -------
        dict of int to int
            Card id to the caller's total tricks at the end of the hand.
        """
        s = self.state
        won = s.tricks_won[self.caller]
        p = s.to_act
        avail = self._avail(p, s.played)
        out: dict[int, int] = {}
        if not s.trick:
            rem = (self._total - s.played.bit_count()) >> 1
            for lead in _bits(avail):
                played = s.played | (1 << lead)
                out[lead] = won + self._value(
                    lambda n, pl=played, ld=lead: self._reach_follow(pl, s.played, p, ld, n), rem
                )
            return out

        lead = s.trick[0]
        before = s.played & ~(1 << lead)
        follow = avail & self._suit_masks[self._eff[lead]] or avail
        rem_after = (self._total - before.bit_count()) // 2 - 1
        for card in _bits(follow):
            ce = self._eff[card]
            if ce == self._eff[lead]:
                wins = self._strength[card] > self._strength[lead]
            else:
                wins = ce == self._trump
            winner = p if wins else s.leader
            played = s.played | (1 << card)
            bonus = int(winner == self.caller)
            out[card] = (
                won
                + bonus
                + self._value(lambda n, pl=played, w=winner: self._reach(pl, w, n), rem_after)
            )
        return out


@dataclass(frozen=True)
class PlayMetrics:
    """Outcome metrics of a hand from one player's point of view.

    Parameters
    ----------
    ev : float
        Net points for the player (points scored minus points conceded).
    make : float
        1 if the caller makes the call, else 0.
    march : float
        1 if the caller takes every trick, else 0.
    euchred : float
        1 if the caller is euchred, else 0.
    caller_tricks : float
        Tricks taken by the caller.
    """

    ev: float
    make: float
    march: float
    euchred: float
    caller_tricks: float

    def to_dict(self) -> dict[str, float]:
        """Return the metrics as a plain dict.

        Returns
        -------
        dict of str to float
            Metric name to value.
        """
        return {
            "ev": self.ev,
            "make": self.make,
            "march": self.march,
            "euchred": self.euchred,
            "caller_tricks": self.caller_tricks,
        }


def play_metrics(game: TwoHandedEuchre, caller: int, player: int, caller_tricks: int):
    """Turn a caller trick count into :class:`PlayMetrics` for ``player``.

    Parameters
    ----------
    game : TwoHandedEuchre
        Game, used for the scoring rules.
    caller : int
        Calling seat.
    player : int
        Seat whose net points are reported as ``ev``.
    caller_tricks : int
        Tricks taken by the caller.

    Returns
    -------
    PlayMetrics
        The metrics.
    """
    cfg = game.config
    c_pts, d_pts = cfg.score(caller_tricks)
    net = c_pts - d_pts
    made = caller_tricks >= cfg.tricks_to_make
    return PlayMetrics(
        ev=float(net if player == caller else -net),
        make=float(made),
        march=float(caller_tricks == cfg.total_tricks),
        euchred=float(not made),
        caller_tricks=float(caller_tricks),
    )


BACKENDS = ("numba", "python")


def make_solver(state: TwoHandedState, backend: str = "numba", prune_equivalent: bool = True):
    """Build a double-dummy solver for ``state`` with the chosen backend.

    Parameters
    ----------
    state : TwoHandedState
        Fully known play-phase state.
    backend : {"numba", "python"}, default "numba"
        ``"numba"`` uses the compiled solver in
        :mod:`cardsim.games.euchre.two_handed.dd_numba` (about 10x faster); ``"python"`` uses
        :class:`DoubleDummySolver`. Both give identical results.
    prune_equivalent : bool, default True
        Search only one card of each run of equivalent cards.

    Returns
    -------
    DoubleDummySolver or NumbaDoubleDummySolver
        A solver with ``caller_tricks``, ``remaining_caller_tricks`` and
        ``action_values`` methods.

    Raises
    ------
    ValueError
        If ``backend`` is unknown.
    """
    if backend == "python":
        return DoubleDummySolver(state, prune_equivalent)
    if backend == "numba":
        from cardsim.games.euchre.two_handed.dd_numba import NumbaDoubleDummySolver

        return NumbaDoubleDummySolver(state, prune_equivalent)
    raise ValueError(f"backend must be one of {BACKENDS}")


def evaluate_play(
    game: TwoHandedEuchre,
    world: TwoHandedState,
    player: int | None = None,
    backend: str = "numba",
) -> dict[int, dict[str, float]]:
    """Return double-dummy metrics for every legal card in a fully known world.

    This has the ``evaluate_actions`` shape that :func:`cardsim.solvers.pimc.pimc`
    expects (bind ``game`` with :func:`functools.partial`).

    Parameters
    ----------
    game : TwoHandedEuchre
        Game.
    world : TwoHandedState
        Play-phase state with every card known.
    player : int, optional
        Seat whose net points are ``ev``; defaults to the player to act.
    backend : {"numba", "python"}, default "numba"
        Solver backend (see :func:`make_solver`).

    Returns
    -------
    dict of int to dict of str to float
        Card id to its metrics (see :class:`PlayMetrics`).
    """
    if player is None:
        player = world.to_act
    values = make_solver(world, backend).action_values()
    return {
        card: play_metrics(game, world.caller, player, tricks).to_dict()
        for card, tricks in values.items()
    }


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def _mask(cards) -> int:
    m = 0
    for c in cards:
        m |= 1 << c
    return m
