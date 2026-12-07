"""Bots for four-handed euchre.

* :class:`HeuristicAgent` (method M0): bids on a point count with seat-dependent
  adjustments and plays partner-aware rules (don't trump your partner's winner, lead
  trump when your side made it).
* :class:`PIMCAgent` (method M1): bids and discards like the heuristic, and plays
  each card by PIMC over uniform worlds with the four-seat double-dummy solver
  (:func:`cardsim.analysis.four_handed.play.recommend_play`).

The point count's weights and thresholds are hand-set, not fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cardsim.core.cards import iter_bits, popcount
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    ORDER_ALONE,
    ORDER_UP,
    PASS,
    FourHandedEuchre,
    FourHandedState,
    Phase,
    trick_seats,
)
from cardsim.games.euchre.rules import EUCHRE_SPEC, JACK, trump_tables

__all__ = [
    "AGENTS",
    "COUNT_WEIGHTS",
    "HeuristicAgent",
    "PIMCAgent",
    "bid_count",
    "choose_discard",
    "hand_count",
    "heuristic_play",
]

ACE = 5

COUNT_WEIGHTS = {
    "trump": 3,
    "right_bower": 2,
    "left_bower": 1,
    "off_ace": 2,
    "void": 1,
    "upcard_ours": 2,
    "upcard_theirs": -2,
    "upcard_bower": 2,
}
"""dict: Point-count weights: 3 per trump, +2 for the right bower and +1 for the left
(on top of their 3), +2 per off-suit ace, +1 per off-suit void when holding 2+ trumps.
In round 1 a seat other than the dealer adds ``upcard_ours`` when the upcard goes to
its side (the dealer is its partner) or ``upcard_theirs`` when it goes to the other
side, each moved 2 further when the upcard is the right bower. The dealer counts the
hand it would hold after picking up and discarding."""


def hand_count(hand: int, trump: int) -> int:
    """Return the point count of ``hand`` with ``trump`` as trump.

    Parameters
    ----------
    hand : int
        Bitmask of cards.
    trump : int
        Trump suit.

    Returns
    -------
    int
        The count (see :data:`COUNT_WEIGHTS`).
    """
    w = COUNT_WEIGHTS
    t = trump_tables(trump)
    trumps = hand & t.trump_mask
    n = popcount(trumps)
    pts = w["trump"] * n
    if trumps >> t.right_bower & 1:
        pts += w["right_bower"]
    if trumps >> t.left_bower & 1:
        pts += w["left_bower"]
    for s in range(4):
        if s == trump:
            continue
        if hand >> EUCHRE_SPEC.card(s, ACE) & 1:
            pts += w["off_ace"]
        if n >= 2 and not hand & t.suit_masks[s]:
            pts += w["void"]
    return pts


def choose_discard(hand: int, trump: int, upcard: int = -1) -> int:
    """Return the dealer's discard from a 6-card hand.

    Prefers a card that leaves an off-suit void (a singleton that is not an ace), then
    the lowest off-suit card that is not an ace, then the lowest off-suit card, and
    only then the lowest trump.

    Parameters
    ----------
    hand : int
        The dealer's hand after picking up.
    trump : int
        Trump suit.
    upcard : int, default -1
        The picked-up upcard, which the dealer must keep.

    Returns
    -------
    int
        Card to discard.
    """
    t = trump_tables(trump)
    if upcard >= 0:
        hand &= ~(1 << upcard)
    off = [c for c in iter_bits(hand) if t.eff_suit[c] != trump]
    if not off:
        return min(iter_bits(hand), key=lambda c: t.strength[c])
    singles = [c for c in off if popcount(hand & t.suit_masks[t.eff_suit[c]]) == 1
               and EUCHRE_SPEC.rank(c) != ACE]  # fmt: skip
    if singles:
        return min(singles, key=lambda c: t.strength[c])
    plain = [c for c in off if EUCHRE_SPEC.rank(c) != ACE]
    return min(plain or off, key=lambda c: t.strength[c])


def bid_count(state: FourHandedState, seat: int, trump: int) -> int:
    """Return ``seat``'s point count for naming ``trump`` now.

    In round 1 the dealer counts the hand after picking up and discarding, and other
    seats adjust for who gets the upcard (see :data:`COUNT_WEIGHTS`).

    Parameters
    ----------
    state : FourHandedState
        A bidding-phase state.
    seat : int
        The bidder.
    trump : int
        Suit to name (the upcard's suit in round 1).

    Returns
    -------
    int
        The count.
    """
    hand = state.hands[seat]
    if state.phase != Phase.BID_R1:
        return hand_count(hand, trump)
    w = COUNT_WEIGHTS
    if seat == state.dealer:
        six = hand | 1 << state.upcard
        return hand_count(six & ~(1 << choose_discard(six, trump, state.upcard)), trump)
    bower = EUCHRE_SPEC.rank(state.upcard) == JACK
    if (seat & 1) == (state.dealer & 1):
        adj = w["upcard_ours"] + (w["upcard_bower"] if bower else 0)
    else:
        adj = w["upcard_theirs"] - (w["upcard_bower"] if bower else 0)
    return hand_count(hand, trump) + adj


def _holds_right(hand: int, trump: int) -> bool:
    return bool(hand >> trump_tables(trump).right_bower & 1)


def heuristic_play(state: FourHandedState) -> int:
    """Return the heuristic bot's card for the seat to act.

    Leading: when its side made trump, the maker (or its partner) leads its best
    trump; otherwise an off-suit ace, else its lowest off-suit card, else its lowest
    trump. Following: when its partner is winning the trick, its lowest legal card;
    otherwise the cheapest card that takes the lead, else its lowest card.

    Parameters
    ----------
    state : FourHandedState
        A play-phase state.

    Returns
    -------
    int
        Card to play.
    """
    t = trump_tables(state.trump)
    p = state.to_act
    hand = state.hands[p]

    def low(cards: list[int]) -> int:
        off = [c for c in cards if t.eff_suit[c] != state.trump]
        return min(off or cards, key=lambda c: (t.strength[c], c))

    if not state.trick:
        cards = list(iter_bits(hand))
        trumps = [c for c in cards if t.eff_suit[c] == state.trump]
        if trumps and (p & 1) == state.maker_side:
            return max(trumps, key=lambda c: t.strength[c])
        aces = [c for c in cards if t.eff_suit[c] != state.trump and EUCHRE_SPEC.rank(c) == ACE]
        if aces:
            return aces[0]
        return low(cards)

    seats = trick_seats(state.leader, state.out)
    best = 0
    for i in range(1, len(state.trick)):
        if t.beats(state.trick[best], state.trick[i]):
            best = i
    legal = list(iter_bits(_legal(state, hand, t)))
    if (seats[best] & 1) == (p & 1):
        return low(legal)
    winners = [c for c in legal if t.beats(state.trick[best], c)]
    if winners:
        return min(winners, key=lambda c: t.strength[c])
    return low(legal)


def _legal(state: FourHandedState, hand: int, t) -> int:
    follow = hand & t.suit_masks[t.eff_suit[state.trick[0]]]
    return follow or hand


@dataclass(frozen=True)
class HeuristicAgent:
    """Point-count bidder with partner-aware play (method M0).

    Parameters
    ----------
    order_threshold : int, default 12
        Round 1: order up when :func:`bid_count` is at least this.
    call_threshold : int, default 11
        Round 2: name the best suit when its count is at least this (the stuck dealer
        always names it).
    alone_threshold : int, default 17
        Go alone when the count is at least this and the hand holds the right bower.
    """

    order_threshold: int = 12
    call_threshold: int = 11
    alone_threshold: int = 17

    def bid(self, game: FourHandedEuchre, state: FourHandedState) -> int:
        """Return the bid for the seat to act.

        Parameters
        ----------
        game : FourHandedEuchre
            The game.
        state : FourHandedState
            A bidding-phase state.

        Returns
        -------
        int
            A legal bid.
        """
        p = state.to_act
        legal = game.legal_actions(state)
        hand = state.hands[p]
        if state.phase == Phase.BID_R1:
            trump = EUCHRE_SPEC.suit(state.upcard)
            n = bid_count(state, p, trump)
            held = hand | (1 << state.upcard if p == state.dealer else 0)
            if ORDER_ALONE in legal and n >= self.alone_threshold and _holds_right(held, trump):
                return ORDER_ALONE
            return ORDER_UP if n >= self.order_threshold else PASS
        suits = sorted({a - CALL_BASE for a in legal if CALL_BASE <= a < CALL_ALONE_BASE})
        best = max(suits, key=lambda s: (hand_count(hand, s), -s))
        n = hand_count(hand, best)
        alone = CALL_ALONE_BASE + best
        if alone in legal and n >= self.alone_threshold and _holds_right(hand, best):
            return alone
        if n >= self.call_threshold or PASS not in legal:
            return CALL_BASE + best
        return PASS

    def act(self, game: FourHandedEuchre, state: FourHandedState, rng: np.random.Generator) -> int:
        """Choose an action (bid, discard or card).

        Parameters
        ----------
        game : FourHandedEuchre
            The game.
        state : FourHandedState
            Current state; only what the seat to act can see is used.
        rng : numpy.random.Generator
            Unused.

        Returns
        -------
        int
            A legal action.
        """
        if state.phase in (Phase.BID_R1, Phase.BID_R2):
            return self.bid(game, state)
        if state.phase == Phase.DISCARD:
            return choose_discard(state.hands[state.dealer], state.trump, state.upcard)
        return heuristic_play(state)


@dataclass(frozen=True)
class PIMCAgent:
    """PIMC card play over uniform worlds (method M1); bids and discards like a bidder.

    Parameters
    ----------
    n_worlds : int, default 50
        Worlds sampled per card decision.
    bidder : Agent, optional
        Bids and discards; defaults to :class:`HeuristicAgent`.
    max_exhaustive : int, default 500
        Enumerate the worlds instead when there are at most this many.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend.
    """

    n_worlds: int = 50
    bidder: object | None = None
    max_exhaustive: int = 500
    backend: str = "numba"

    def act(self, game: FourHandedEuchre, state: FourHandedState, rng: np.random.Generator) -> int:
        """Choose an action.

        Parameters
        ----------
        game : FourHandedEuchre
            The game.
        state : FourHandedState
            Current state; only what the seat to act can see is used.
        rng : numpy.random.Generator
            Random source for sampling worlds.

        Returns
        -------
        int
            A legal action.
        """
        if state.phase != Phase.PLAY:
            bidder = self.bidder if self.bidder is not None else HeuristicAgent()
            return bidder.act(game, state, rng)  # type: ignore[attr-defined]
        legal = game.legal_actions(state)
        if len(legal) == 1:
            return legal[0]
        from cardsim.analysis.four_handed.play import recommend_play

        rec = recommend_play(game, state, n_samples=self.n_worlds,
                             max_exhaustive=self.max_exhaustive, backend=self.backend,
                             rng=rng)  # fmt: skip
        sign = 1.0 if (state.to_act & 1) == state.maker_side else -1.0

        def key(a) -> tuple[float, float, int]:
            return (a.metrics["ev"].mean, sign * a.metrics["maker_tricks"].mean, -a.action)

        return max(rec.result.actions, key=key).action


AGENTS = {"heuristic": HeuristicAgent, "pimc": PIMCAgent}
"""dict: Bot name -> factory, for the CLI (``cardsim simulate``) and the web game."""
