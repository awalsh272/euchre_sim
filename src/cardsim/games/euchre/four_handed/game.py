"""Four-handed partnership euchre.

Seats 0-3 sit in clockwise order; 0 and 2 are partners against 1 and 3
(:func:`side`). Each seat gets 5 cards and the remaining 4 form the kitty, whose top
card (the *upcard*) is turned face up.

Bidding, starting left of the dealer:

* Round 1: each seat may pass or *order up* the upcard's suit as trump, alone or not.
  When it is ordered, the dealer picks the upcard up and discards another card face
  down (phase :attr:`Phase.DISCARD`; keeping the upcard is a simplification, so that
  everyone knows the dealer holds it). If the dealer's partner went alone, the dealer sits
  out and does not pick up; the upcard is buried in the kitty.
* Round 2 (all four passed): the upcard is turned down; each seat may name any other
  suit, alone or not, or pass. With stick-the-dealer the dealer may not pass.

The seat left of the dealer leads the first trick (skipping a seat that sits out).
The maker's side scores per :meth:`FourHandedEuchreConfig.score`; defenders never go
alone.

Hidden information: a seat sees its own hand, the upcard, every card played and the
bids. The dealer also knows the card they discarded. A seat that failed to follow an
effective suit holds no card of it.

Action encoding
---------------
* ``0 .. 23``: play (or, in the discard phase, discard) that card id.
* ``24`` :data:`ORDER_UP`, ``25`` :data:`ORDER_ALONE` (round 1).
* ``26 .. 29`` :data:`CALL_BASE` ``+ s``: name suit ``s`` (round 2).
* ``30 .. 33`` :data:`CALL_ALONE_BASE` ``+ s``: name suit ``s`` and go alone.
* ``34`` :data:`PASS`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import numpy as np

from cardsim.core.cards import Deck, bit, iter_bits, mask_of, popcount
from cardsim.games.euchre.four_handed.config import FourHandedEuchreConfig
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, legal_follow_mask, trump_tables

__all__ = [
    "CALL_ALONE_BASE",
    "CALL_BASE",
    "HIDDEN",
    "ORDER_ALONE",
    "ORDER_UP",
    "PASS",
    "FourHandedEuchre",
    "FourHandedObservation",
    "FourHandedState",
    "Phase",
    "next_seat",
    "side",
    "trick_seats",
    "trick_winner",
]

ORDER_UP = 24
ORDER_ALONE = 25
CALL_BASE = 26
CALL_ALONE_BASE = 30
PASS = 34
HIDDEN = -1
"""int: Stands for the dealer's discard in what other seats see of the history."""

SEAT_NAMES = ("South", "West", "North", "East")
"""tuple of str: Compass names of seats 0-3 (clockwise; the web game's human is South)."""


class Phase:
    """Phase constants for :class:`FourHandedState`."""

    BID_R1 = 0
    DISCARD = 1
    BID_R2 = 2
    PLAY = 3
    DONE = 4


def side(seat: int) -> int:
    """Return the partnership of ``seat`` (0 for seats 0 and 2, 1 for seats 1 and 3).

    Parameters
    ----------
    seat : int
        Seat index.

    Returns
    -------
    int
        Side index.
    """
    return seat & 1


def next_seat(seat: int, out: int = -1) -> int:
    """Return the next seat clockwise, skipping a seat that sits out.

    Parameters
    ----------
    seat : int
        Current seat.
    out : int, default -1
        Seat sitting out (a lone maker's partner), or ``-1``.

    Returns
    -------
    int
        Next active seat.
    """
    q = (seat + 1) & 3
    return (q + 1) & 3 if q == out else q


def trick_seats(leader: int, out: int = -1) -> tuple[int, ...]:
    """Return the seats in playing order for a trick led by ``leader``.

    Parameters
    ----------
    leader : int
        Leading seat.
    out : int, default -1
        Seat sitting out, or ``-1``.

    Returns
    -------
    tuple of int
        Three or four seats.
    """
    seats, p = [leader], leader
    for _ in range(2 if out >= 0 else 3):
        p = next_seat(p, out)
        seats.append(p)
    return tuple(seats)


def trick_winner(cards: tuple[int, ...] | list[int], trump: int) -> int:
    """Return the index (in play order) of the winning card of a trick.

    Parameters
    ----------
    cards : sequence of int
        Cards in the order played; the first was led.
    trump : int
        Trump suit.

    Returns
    -------
    int
        Position of the winning card.
    """
    t = trump_tables(trump)
    best = 0
    for i in range(1, len(cards)):
        if t.beats(cards[best], cards[i]):
            best = i
    return best


@dataclass(frozen=True, slots=True)
class FourHandedState:
    """Immutable four-handed euchre state.

    Parameters
    ----------
    dealer : int
        Dealer seat.
    hands : tuple of int
        Bitmask of each seat's unplayed cards (the dealer's includes a picked-up upcard).
    kitty : int
        Bitmask of the buried cards: the three never turned up, plus the upcard once
        turned down (or buried because the dealer sits out), plus the dealer's discard.
    upcard : int
        The card turned up from the kitty.
    phase : int
        One of the :class:`Phase` constants.
    to_act : int
        Seat to act (``-1`` when done).
    trump : int, default -1
        Trump suit once named.
    maker : int, default -1
        Seat that ordered up or named trump.
    alone : bool, default False
        Whether the maker went alone.
    out : int, default -1
        Seat sitting out (the lone maker's partner), or ``-1``.
    picked_up : bool, default False
        Whether the dealer picked the upcard up.
    discard : int, default -1
        The dealer's discard, once made.
    leader : int, default -1
        Seat that led (or will lead) the current trick.
    trick : tuple of int, default ()
        Cards played to the current trick, in order.
    tricks_won : tuple of int, default (0, 0)
        Tricks won by each side.
    played : int, default 0
        Bitmask of every card played so far (including the current trick).
    shown_out : tuple of int, default (0, 0, 0, 0)
        Per seat, a 4-bit mask of effective suits it failed to follow.
    history : tuple of tuple of int, default ()
        ``(seat, action)`` for every action taken.
    """

    dealer: int
    hands: tuple[int, int, int, int]
    kitty: int
    upcard: int
    phase: int
    to_act: int
    trump: int = -1
    maker: int = -1
    alone: bool = False
    out: int = -1
    picked_up: bool = False
    discard: int = -1
    leader: int = -1
    trick: tuple[int, ...] = ()
    tricks_won: tuple[int, int] = (0, 0)
    played: int = 0
    shown_out: tuple[int, int, int, int] = (0, 0, 0, 0)
    history: tuple[tuple[int, int], ...] = field(default=())

    @property
    def maker_side(self) -> int:
        """int: Side of the maker, or ``-1`` before trump is named."""
        return self.maker & 1 if self.maker >= 0 else -1

    @property
    def called_round(self) -> int:
        """int: 1 if trump was ordered up, 2 if named in round 2, 0 before."""
        if self.maker < 0:
            return 0
        return 1 if self.round_one_order() else 2

    def round_one_order(self) -> bool:
        """Return whether trump was set by ordering up the upcard in round 1.

        Returns
        -------
        bool
            ``True`` when the bid that named trump was :data:`ORDER_UP` or
            :data:`ORDER_ALONE`.
        """
        return any(a in (ORDER_UP, ORDER_ALONE) for _, a in self.history)

    def trick_seats(self) -> tuple[int, ...]:
        """Return the seats in playing order for the current trick.

        Returns
        -------
        tuple of int
            Seats from the leader on.
        """
        return trick_seats(self.leader, self.out)


@dataclass(frozen=True)
class FourHandedObservation:
    """What one seat can see.

    Parameters
    ----------
    player : int
        Observing seat.
    dealer : int
        Dealer seat.
    phase : int
        Current phase.
    to_act : int
        Seat to act.
    upcard : int
        The turned-up card.
    picked_up : bool
        Whether the dealer picked it up.
    trump : int
        Trump suit or ``-1``.
    maker : int
        Maker seat or ``-1``.
    alone : bool
        Whether the maker is alone.
    out : int
        Seat sitting out or ``-1``.
    hand : int
        Observer's hand bitmask.
    discard : int
        The dealer's discard if the observer is the dealer, else ``-1``.
    hand_sizes : tuple of int
        Cards left in each seat's hand.
    trick : tuple of int
        Cards in the current trick.
    leader : int
        Seat leading the current trick.
    tricks_won : tuple of int
        Tricks won per side.
    played : int
        Bitmask of played cards.
    shown_out : tuple of int
        Effective suits each seat has shown out of.
    history : tuple of tuple of int
        Public history; another seat's discard shows as :data:`HIDDEN`.
    """

    player: int
    dealer: int
    phase: int
    to_act: int
    upcard: int
    picked_up: bool
    trump: int
    maker: int
    alone: bool
    out: int
    hand: int
    discard: int
    hand_sizes: tuple[int, int, int, int]
    trick: tuple[int, ...]
    leader: int
    tricks_won: tuple[int, int]
    played: int
    shown_out: tuple[int, int, int, int]
    history: tuple[tuple[int, int], ...]

    def __str__(self) -> str:
        n = EUCHRE_SPEC.names
        trump = SUIT_NAMES[self.trump] if self.trump >= 0 else "-"
        return (
            f"{SEAT_NAMES[self.player]} (dealer {SEAT_NAMES[self.dealer]}) "
            f"upcard {EUCHRE_SPEC.name(self.upcard)} trump={trump}\n"
            f"  your hand: {' '.join(n(self.hand))}\n"
            f"  trick: {' '.join(n(list(self.trick)))}   tricks won (us, them): "
            f"{self.tricks_won[self.player & 1]}, {self.tricks_won[1 - (self.player & 1)]}"
        )


class FourHandedEuchre:
    """Four-handed partnership euchre implementing :class:`cardsim.core.game.Game`.

    Parameters
    ----------
    config : FourHandedEuchreConfig, optional
        Rule options; defaults to the standard rules.
    """

    name = "four_handed_euchre"
    num_players = 4
    spec = EUCHRE_SPEC

    def __init__(self, config: FourHandedEuchreConfig | None = None) -> None:
        self.config = config or FourHandedEuchreConfig()

    @staticmethod
    def side(seat: int) -> int:
        """Return the partnership of ``seat`` (used by :class:`~cardsim.solvers.minimax.Minimax`).

        Parameters
        ----------
        seat : int
            Seat index.

        Returns
        -------
        int
            0 or 1.
        """
        return seat & 1

    # ------------------------------------------------------------------ setup
    def new_state(self, rng: np.random.Generator, dealer: int | None = None) -> FourHandedState:
        """Deal a new hand: 5 cards to each seat, 4 to the kitty, the top one turned up.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source.
        dealer : int, optional
            Dealer seat; random if omitted.

        Returns
        -------
        FourHandedState
            State at the start of round-1 bidding.
        """
        if dealer is None:
            dealer = int(rng.integers(4))
        h0, h1, h2, h3, kitty = Deck(EUCHRE_SPEC).deal(rng, [5, 5, 5, 5, 4])
        return self.state_from_cards(dealer, (h0, h1, h2, h3), kitty[0], kitty[1:])

    def state_from_cards(
        self,
        dealer: int,
        hands: tuple[list[int], list[int], list[int], list[int]],
        upcard: int,
        kitty: list[int],
    ) -> FourHandedState:
        """Build a round-1 bidding state from explicit cards.

        Parameters
        ----------
        dealer : int
            Dealer seat.
        hands : tuple of list of int
            Each seat's 5 cards.
        upcard : int
            The turned-up card.
        kitty : list of int
            The 3 face-down kitty cards.

        Returns
        -------
        FourHandedState
            State at the start of bidding.

        Raises
        ------
        ValueError
            If the cards are not exactly the 24-card deck in a 5/5/5/5/1/3 split.
        """
        everything = [*hands[0], *hands[1], *hands[2], *hands[3], upcard, *kitty]
        if sorted(everything) != list(range(EUCHRE_SPEC.size)):
            raise ValueError("cards must be a partition of the 24-card deck")
        if any(len(h) != 5 for h in hands) or len(kitty) != 3:
            raise ValueError("each seat gets 5 cards and the kitty 3 under the upcard")
        return FourHandedState(
            dealer=dealer,
            hands=(mask_of(hands[0]), mask_of(hands[1]), mask_of(hands[2]), mask_of(hands[3])),
            kitty=mask_of(kitty),
            upcard=upcard,
            phase=Phase.BID_R1,
            to_act=next_seat(dealer),
        )

    # ------------------------------------------------------------ protocol
    def current_player(self, state: FourHandedState) -> int:
        """Return the seat to act, or ``-1`` if the hand is over.

        Parameters
        ----------
        state : FourHandedState
            Game state.

        Returns
        -------
        int
            Seat index.
        """
        return state.to_act

    def is_terminal(self, state: FourHandedState) -> bool:
        """Return whether the hand is over.

        Parameters
        ----------
        state : FourHandedState
            Game state.

        Returns
        -------
        bool
            ``True`` once all tricks are played (or everyone passed twice).
        """
        return state.phase == Phase.DONE

    def legal_actions(self, state: FourHandedState) -> list[int]:
        """Return legal actions.

        Parameters
        ----------
        state : FourHandedState
            Game state.

        Returns
        -------
        list of int
            Legal actions (see the module docstring for the encoding).
        """
        alone = self.config.allow_alone
        if state.phase == Phase.BID_R1:
            return [ORDER_UP, ORDER_ALONE, PASS] if alone else [ORDER_UP, PASS]
        if state.phase == Phase.BID_R2:
            turned = EUCHRE_SPEC.suit(state.upcard)
            suits = [s for s in range(4) if s != turned]
            acts = [CALL_BASE + s for s in suits]
            if alone:
                acts += [CALL_ALONE_BASE + s for s in suits]
            stuck = state.to_act == state.dealer and self.config.stick_the_dealer
            return acts if stuck else [*acts, PASS]
        if state.phase == Phase.DISCARD:
            return list(iter_bits(state.hands[state.dealer] & ~bit(state.upcard)))
        if state.phase == Phase.PLAY:
            avail = state.hands[state.to_act]
            if state.trick:
                avail = legal_follow_mask(avail, state.trick[0], trump_tables(state.trump))
            return list(iter_bits(avail))
        return []

    def apply(self, state: FourHandedState, action: int) -> FourHandedState:
        """Return the state after ``action``.

        Parameters
        ----------
        state : FourHandedState
            Game state.
        action : int
            A legal action.

        Returns
        -------
        FourHandedState
            New state.

        Raises
        ------
        ValueError
            If ``action`` is illegal.
        """
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action} in phase {state.phase}")
        history = (*state.history, (state.to_act, action))
        if state.phase == Phase.BID_R1:
            return self._apply_r1(state, action, history)
        if state.phase == Phase.BID_R2:
            return self._apply_r2(state, action, history)
        if state.phase == Phase.DISCARD:
            hands = list(state.hands)
            hands[state.dealer] &= ~bit(action)
            return self._start_play(
                replace(
                    state,
                    hands=tuple(hands),
                    kitty=state.kitty | bit(action),
                    discard=action,
                    history=history,
                )
            )
        return self._apply_play(state, action, history)

    def _start_play(self, state: FourHandedState) -> FourHandedState:
        lead = next_seat(state.dealer, state.out)
        return replace(state, phase=Phase.PLAY, leader=lead, to_act=lead)

    def _apply_r1(self, state: FourHandedState, action: int, history) -> FourHandedState:
        p = state.to_act
        if action == PASS:
            if p == state.dealer:
                return replace(state, phase=Phase.BID_R2, to_act=next_seat(p),
                               kitty=state.kitty | bit(state.upcard), history=history)  # fmt: skip
            return replace(state, to_act=next_seat(p), history=history)
        alone = action == ORDER_ALONE
        out = (p + 2) & 3 if alone else -1
        s = replace(state, trump=EUCHRE_SPEC.suit(state.upcard), maker=p, alone=alone, out=out,
                    history=history)  # fmt: skip
        if out == state.dealer:  # the dealer sits out: the upcard stays buried
            return self._start_play(replace(s, kitty=s.kitty | bit(s.upcard)))
        hands = list(s.hands)
        hands[s.dealer] |= bit(s.upcard)
        return replace(s, hands=tuple(hands), picked_up=True, phase=Phase.DISCARD,
                       to_act=s.dealer)  # fmt: skip

    def _apply_r2(self, state: FourHandedState, action: int, history) -> FourHandedState:
        p = state.to_act
        if action == PASS:
            if p == state.dealer:
                return replace(state, phase=Phase.DONE, to_act=-1, history=history)
            return replace(state, to_act=next_seat(p), history=history)
        alone = action >= CALL_ALONE_BASE
        trump = action - (CALL_ALONE_BASE if alone else CALL_BASE)
        out = (p + 2) & 3 if alone else -1
        return self._start_play(
            replace(state, trump=trump, maker=p, alone=alone, out=out, history=history)
        )

    def _apply_play(self, state: FourHandedState, card: int, history) -> FourHandedState:
        p = state.to_act
        hands = list(state.hands)
        hands[p] &= ~bit(card)
        shown_out = list(state.shown_out)
        if state.trick:
            tables = trump_tables(state.trump)
            led = tables.eff_suit[state.trick[0]]
            if tables.eff_suit[card] != led:
                shown_out[p] |= 1 << led
        trick = (*state.trick, card)
        played = state.played | bit(card)
        tricks_won, leader, to_act, phase = state.tricks_won, state.leader, -1, Phase.PLAY
        seats = trick_seats(state.leader, state.out)
        if len(trick) == len(seats):
            winner = seats[trick_winner(trick, state.trump)]
            won = list(tricks_won)
            won[winner & 1] += 1
            tricks_won = (won[0], won[1])
            trick, leader, to_act = (), winner, winner
            if sum(tricks_won) == self.config.total_tricks:
                phase, to_act = Phase.DONE, -1
        else:
            to_act = next_seat(p, state.out)
        return replace(
            state,
            hands=(hands[0], hands[1], hands[2], hands[3]),
            phase=phase,
            to_act=to_act,
            leader=leader,
            trick=trick,
            tricks_won=tricks_won,
            played=played,
            shown_out=(shown_out[0], shown_out[1], shown_out[2], shown_out[3]),
            history=history,
        )

    def returns(self, state: FourHandedState) -> tuple[float, float, float, float]:
        """Return the points scored by each seat (both partners get their side's points).

        Parameters
        ----------
        state : FourHandedState
            Terminal state.

        Returns
        -------
        tuple of float
            Points for seats 0-3 (all zero if nobody named trump).
        """
        if state.maker < 0:
            return (0.0, 0.0, 0.0, 0.0)
        ms = state.maker & 1
        m_pts, d_pts = self.config.score(state.tricks_won[ms], state.alone)
        out = [float(m_pts) if (q & 1) == ms else float(d_pts) for q in range(4)]
        return (out[0], out[1], out[2], out[3])

    def summary(self, state: FourHandedState) -> dict[str, Any]:
        """Return a flat summary of a finished hand.

        Parameters
        ----------
        state : FourHandedState
            Terminal state.

        Returns
        -------
        dict
            Dealer, maker, trump, round, alone and the makers' tricks.
        """
        ms = state.maker_side
        return {
            "dealer": state.dealer,
            "maker": state.maker,
            "trump": EUCHRE_SPEC.suits[state.trump] if state.trump >= 0 else "",
            "round": state.called_round,
            "alone": int(state.alone),
            "maker_tricks": state.tricks_won[ms] if ms >= 0 else -1,
            "stuck": int(state.maker == state.dealer and state.called_round == 2),
        }

    def observation(self, state: FourHandedState, player: int) -> FourHandedObservation:
        """Return what ``player`` can see.

        Parameters
        ----------
        state : FourHandedState
            Game state.
        player : int
            Observing seat.

        Returns
        -------
        FourHandedObservation
            The observation.
        """
        return FourHandedObservation(
            player=player,
            dealer=state.dealer,
            phase=state.phase,
            to_act=state.to_act,
            upcard=state.upcard,
            picked_up=state.picked_up,
            trump=state.trump,
            maker=state.maker,
            alone=state.alone,
            out=state.out,
            hand=state.hands[player],
            discard=state.discard if player == state.dealer else -1,
            hand_sizes=tuple(popcount(h) for h in state.hands),  # type: ignore[arg-type]
            trick=state.trick,
            leader=state.leader,
            tricks_won=state.tricks_won,
            played=state.played,
            shown_out=state.shown_out,
            history=_public_history(state, player),
        )

    def state_key(self, state: FourHandedState) -> tuple:
        """Return a hashable key for transposition tables.

        Parameters
        ----------
        state : FourHandedState
            Game state.

        Returns
        -------
        tuple
            Key capturing everything that affects future play.
        """
        return (state.phase, state.to_act, state.hands, state.kitty, state.trump, state.maker,
                state.out, state.leader, state.trick, state.tricks_won)  # fmt: skip

    def action_name(self, state: FourHandedState, action: int) -> str:
        """Render an action.

        Parameters
        ----------
        state : FourHandedState
            Game state (used to name the suit ordered up).
        action : int
            Action.

        Returns
        -------
        str
            ``"pass"``, ``"order up"``, ``"order up alone"``, ``"call hearts"``,
            ``"call hearts alone"`` or a card name like ``"JH"``.
        """
        if action == PASS:
            return "pass"
        if action == ORDER_UP:
            return "order up"
        if action == ORDER_ALONE:
            return "order up alone"
        if action >= CALL_ALONE_BASE:
            return f"call {SUIT_NAMES[action - CALL_ALONE_BASE]} alone"
        if action >= CALL_BASE:
            return f"call {SUIT_NAMES[action - CALL_BASE]}"
        return EUCHRE_SPEC.name(action)

    # ------------------------------------------------------ hidden information
    def _layout(self, state: FourHandedState, player: int) -> _Layout:
        """Return the hidden-card structure from ``player``'s point of view."""
        known_in = [0, 0, 0, 0]
        known_kitty = 0
        up = bit(state.upcard)
        if state.picked_up:
            if not state.played & up:
                known_in[state.dealer] = up
        elif state.phase != Phase.BID_R1:
            known_kitty |= up  # turned down, or buried because the dealer sits out
        if player == state.dealer and state.discard >= 0:
            known_kitty |= bit(state.discard)
        others = [q for q in range(4) if q != player]
        unknown = (sum(state.hands[q] for q in others) | state.kitty) & ~(
            sum(known_in) | known_kitty
        )
        if state.phase == Phase.BID_R1:
            unknown &= ~up
        tables = trump_tables(state.trump) if state.trump >= 0 else None
        groups = []
        for s in range(4):
            gm = tables.suit_masks[s] if tables else EUCHRE_SPEC.suit_mask(s)
            groups.append(tuple(iter_bits(unknown & gm)))
        needs, allowed = [], []
        for q in others:
            needs.append(popcount(state.hands[q]) - popcount(known_in[q]))
            allowed.append(0xF & ~state.shown_out[q])
        needs.append(popcount(state.kitty) - popcount(known_kitty))
        allowed.append(0xF)
        return _Layout(tuple(others), tuple(known_in), known_kitty, tuple(groups),
                       tuple(needs), tuple(allowed))  # fmt: skip

    def _assign(
        self, state: FourHandedState, player: int, lay: _Layout, parts: list[int]
    ) -> FourHandedState:
        hands = list(state.hands)
        for q, m in zip(lay.others, parts[:3], strict=True):
            hands[q] = lay.known_in[q] | m
        kitty = lay.known_kitty | parts[3]
        if player == state.dealer:
            return replace(state, hands=tuple(hands), kitty=kitty)
        history = _public_history(state, player)
        return replace(state, hands=tuple(hands), kitty=kitty, discard=-1, history=history)

    def count_worlds(self, state: FourHandedState, player: int) -> int:
        """Count the full states consistent with ``player``'s observation.

        Parameters
        ----------
        state : FourHandedState
            True state.
        player : int
            Observing seat.

        Returns
        -------
        int
            Number of ways to place the unseen cards in the other hands and the kitty.
        """
        lay = self._layout(state, player)
        return _count(tuple(len(g) for g in lay.groups), lay.allowed, lay.needs)

    def determinize(
        self,
        state: FourHandedState,
        player: int,
        rng: np.random.Generator,
        *,
        holds: tuple[int, int] | None = None,
        no_suits: tuple[int, int] | None = None,
        world_weight: Callable[[FourHandedState], float] | None = None,
        candidates: int = 8,
    ) -> FourHandedState:
        """Sample a full state consistent with ``player``'s observation.

        Every placement of the unseen cards into the other three hands and the kitty
        that respects the hand sizes, the known cards (a picked-up upcard is in the
        dealer's hand; the dealer knows their discard) and the suits each seat has shown
        out of is equally likely. The draw is exact: the number of cards of each
        effective suit going to each place is drawn from its exact distribution, then
        the cards themselves uniformly.

        Parameters
        ----------
        state : FourHandedState
            True state.
        player : int
            Observing seat.
        rng : numpy.random.Generator
            Random source.
        holds : tuple of int, optional
            ``(seat, card)``: also require another seat to hold an unseen card (a
            tracker uses this when that seat plays it).
        no_suits : tuple of int, optional
            ``(seat, mask)``: also require a seat to hold no card of the effective suits
            in the 4-bit ``mask`` (it is about to show out of them).
        world_weight : callable, optional
            ``world_weight(world) -> float``, a relative likelihood of each world (e.g.
            :func:`~cardsim.games.euchre.four_handed.cfr_bidding.bid_likelihood`, how
            likely the other seats' bids are with the hands this world gives them).
            When given, ``candidates`` uniform worlds are drawn and one is returned
            with probability proportional to its weight (sampling-importance
            resampling): approximately a draw from the weighted distribution, exact as
            ``candidates`` grows. Without it the draw is uniform (the default).
        candidates : int, default 8
            Uniform worlds drawn per returned world when ``world_weight`` is given.

        Returns
        -------
        FourHandedState
            A consistent full state. For an observer other than the dealer, the
            world's ``discard`` is unknown (``-1``) and the history hides it.

        Raises
        ------
        ValueError
            If no world satisfies the constraints.
        """
        if world_weight is not None:
            worlds = [self.determinize(state, player, rng, holds=holds, no_suits=no_suits)
                      for _ in range(max(1, candidates))]  # fmt: skip
            w = np.array([world_weight(x) for x in worlds], dtype=float)
            if not w.sum() > 0:
                return worlds[0]
            return worlds[int(rng.choice(len(worlds), p=w / w.sum()))]
        lay = self._layout(state, player)
        extra = 0
        if holds is not None or no_suits is not None:
            lay, extra = _constrain(lay, holds, no_suits)
        sizes = tuple(len(g) for g in lay.groups)
        needs = lay.needs
        if _count(sizes, lay.allowed, needs) == 0:
            raise ValueError("no deal of the unseen cards fits what has been seen")
        parts = [0, 0, 0, 0]
        if holds is not None:
            parts[lay.others.index(holds[0])] = extra
        for gi, cards in enumerate(lay.groups):
            dists = _dists(len(cards), lay.allowed, gi, needs)
            w = np.array(
                [_multinomial(x) * _count(sizes, lay.allowed, _sub(needs, x), gi + 1)
                 for x in dists], dtype=float,
            )  # fmt: skip
            x = dists[int(rng.choice(len(dists), p=w / w.sum()))]
            perm = [cards[int(i)] for i in rng.permutation(len(cards))]
            k = 0
            for j, n in enumerate(x):
                parts[j] |= mask_of(perm[k : k + n])
                k += n
            needs = _sub(needs, x)
        return self._assign(state, player, lay, parts)

    def enumerate_worlds(self, state: FourHandedState, player: int) -> Iterator[FourHandedState]:
        """Yield every full state consistent with ``player``'s observation.

        Parameters
        ----------
        state : FourHandedState
            True state.
        player : int
            Observing seat.

        Yields
        ------
        FourHandedState
            Each consistent full state exactly once (see :meth:`count_worlds`).
        """
        lay = self._layout(state, player)

        def rec(gi: int, needs: tuple[int, ...], parts: list[int]) -> Iterator[list[int]]:
            if gi == 4:
                if not any(needs):
                    yield parts
                return
            cards = lay.groups[gi]
            for x in _dists(len(cards), lay.allowed, gi, needs):
                for split in _splits(cards, x):
                    yield from rec(gi + 1, _sub(needs, x),
                                   [p | m for p, m in zip(parts, split, strict=True)])  # fmt: skip

        for parts in rec(0, lay.needs, [0, 0, 0, 0]):
            yield self._assign(state, player, lay, parts)


@dataclass(frozen=True)
class _Layout:
    others: tuple[int, ...]
    known_in: tuple[int, ...]
    known_kitty: int
    groups: tuple[tuple[int, ...], ...]
    needs: tuple[int, ...]  # the three other hands, then the kitty
    allowed: tuple[int, ...]  # per place, a 4-bit mask of groups it may hold


def _constrain(
    lay: _Layout, holds: tuple[int, int] | None, no_suits: tuple[int, int] | None
) -> tuple[_Layout, int]:
    """Return ``lay`` with a card fixed in a seat and suits barred, and the fixed card's mask."""
    groups = [list(g) for g in lay.groups]
    needs, allowed = list(lay.needs), list(lay.allowed)
    extra = 0
    if holds is not None:
        seat, card = holds
        if seat not in lay.others or not any(card in g for g in groups):
            raise ValueError("that card cannot be in that hand")
        j = lay.others.index(seat)
        gi = next(i for i, g in enumerate(groups) if card in g)
        if not allowed[j] >> gi & 1:
            raise ValueError("that seat has shown out of that card's suit")
        groups[gi].remove(card)
        needs[j] -= 1
        extra = 1 << card
    if no_suits is not None:
        seat, mask = no_suits
        if seat in lay.others:
            allowed[lay.others.index(seat)] &= ~mask
    out = replace(lay, groups=tuple(tuple(g) for g in groups), needs=tuple(needs),
                  allowed=tuple(allowed))  # fmt: skip
    return out, extra


def _discard_index(state: FourHandedState) -> int:
    """Return the history index of the dealer's discard, or ``-1``."""
    if not state.picked_up or state.discard < 0:
        return -1
    for i, (_, a) in enumerate(state.history):
        if a in (ORDER_UP, ORDER_ALONE):
            return i + 1  # the dealer discards right after the upcard is ordered
    return -1


def _public_history(state: FourHandedState, player: int) -> tuple[tuple[int, int], ...]:
    i = _discard_index(state)
    if player == state.dealer or i < 0:
        return state.history
    h = list(state.history)
    h[i] = (state.dealer, HIDDEN)
    return tuple(h)


def _sub(needs: tuple[int, ...], x: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(n - k for n, k in zip(needs, x, strict=True))


def _multinomial(x: tuple[int, ...]) -> int:
    out, total = 1, 0
    for k in x:
        total += k
        out *= math.comb(total, k)
    return out


def _dists(k: int, allowed: tuple[int, ...], gi: int, needs: tuple[int, ...]) -> list[tuple]:
    """Return every way to split ``k`` cards of group ``gi`` among the places."""
    caps = [min(n, k) if allowed[j] >> gi & 1 else 0 for j, n in enumerate(needs)]
    out = []
    for x in itertools.product(*(range(c + 1) for c in caps[:-1])):
        rest = k - sum(x)
        if 0 <= rest <= caps[-1]:
            out.append((*x, rest))
    return out


@cache
def _count(sizes: tuple[int, ...], allowed: tuple[int, ...], needs: tuple[int, ...],
           gi: int = 0) -> int:  # fmt: skip
    """Return the number of placements of groups ``gi..3`` filling ``needs`` exactly."""
    if any(n < 0 for n in needs):
        return 0
    if gi == len(sizes):
        return int(not any(needs))
    return sum(
        _multinomial(x) * _count(sizes, allowed, _sub(needs, x), gi + 1)
        for x in _dists(sizes[gi], allowed, gi, needs)
    )


def _splits(cards: tuple[int, ...], x: tuple[int, ...]) -> Iterator[list[int]]:
    """Yield every assignment of ``cards`` to places with ``x[j]`` cards in place ``j``."""
    if len(x) == 1:
        yield [mask_of(cards)]
        return
    for first in itertools.combinations(cards, x[0]):
        rest = tuple(c for c in cards if c not in first)
        for tail in _splits(rest, x[1:]):
            yield [mask_of(first), *tail]
