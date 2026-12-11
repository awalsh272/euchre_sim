"""Two-handed euchre.

Layout: each player has 4 *stacks* on the table (a face-down card under a face-up
card) plus a 4-card hand. Playable cards are the hand plus the current face-up tops.
When a face-up card is played, the face-down card beneath it is turned up (after the
trick by default, see :attr:`TwoHandedEuchreConfig.flip_timing`).

Hidden information: a player sees their own hand and every face-up card. They do
**not** see the opponent's hand, the opponent's face-down cards, *or their own*
face-down cards.

Action encoding
---------------
* ``0 .. 23``: play that card id.
* ``24 .. 27``: call trump suit ``action - 24``.
* ``28``: pass.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from cardsim.core.cards import Deck, bit, iter_bits, mask_of, popcount
from cardsim.games.euchre.rules import (
    EUCHRE_SPEC,
    SUIT_NAMES,
    legal_follow_mask,
    trump_tables,
)
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig

__all__ = [
    "CALL_BASE",
    "PASS",
    "Phase",
    "TwoHandedEuchre",
    "TwoHandedObservation",
    "TwoHandedState",
]

CALL_BASE = 24
PASS = 28
N_STACKS = 4
NO_CARD = -1


class Phase:
    """Phase constants for :class:`TwoHandedState`."""

    BID_NON_DEALER = 0
    BID_DEALER = 1
    PLAY = 2
    DONE = 3


@dataclass(frozen=True, slots=True)
class TwoHandedState:
    """Immutable two-handed euchre state.

    Parameters
    ----------
    dealer : int
        Dealer seat (0 or 1).
    hands : tuple of int
        Bitmask of each player's hand.
    up : tuple of tuple of int
        ``up[p][i]`` is the face-up card on player ``p``'s stack ``i``, or ``-1``.
    down : tuple of tuple of int
        ``down[p][i]`` is the unturned face-down card under stack ``i``, or ``-1``.
    phase : int
        One of the :class:`Phase` constants.
    to_act : int
        Seat to act (``-1`` when done).
    trump : int, default -1
        Trump suit index once called.
    caller : int, default -1
        Seat that called trump.
    leader : int, default -1
        Seat that led (or will lead) the current trick.
    trick : tuple of int, default ()
        Cards played to the current trick, in order.
    tricks_won : tuple of int, default (0, 0)
        Tricks won by each seat.
    played : int, default 0
        Bitmask of every card played so far (including the current trick).
    pending_flips : tuple of tuple of int, default ()
        ``(player, stack)`` pairs to turn up when the current trick completes.
    shown_out : tuple of int, default (0, 0)
        Per player, a 4-bit mask of effective suits they failed to follow. A player
        who showed out of a suit holds no card of it in hand (face-down cards may
        still contain it).
    history : tuple of tuple of int, default ()
        ``(player, action)`` for every action taken.
    """

    dealer: int
    hands: tuple[int, int]
    up: tuple[tuple[int, ...], tuple[int, ...]]
    down: tuple[tuple[int, ...], tuple[int, ...]]
    phase: int
    to_act: int
    trump: int = -1
    caller: int = -1
    leader: int = -1
    trick: tuple[int, ...] = ()
    tricks_won: tuple[int, int] = (0, 0)
    played: int = 0
    pending_flips: tuple[tuple[int, int], ...] = ()
    shown_out: tuple[int, int] = (0, 0)
    history: tuple[tuple[int, int], ...] = field(default=())

    @property
    def non_dealer(self) -> int:
        """int: The non-dealer seat."""
        return 1 - self.dealer

    def up_mask(self, player: int) -> int:
        """Return the bitmask of ``player``'s visible face-up cards.

        Parameters
        ----------
        player : int
            Seat.

        Returns
        -------
        int
            Bitmask of face-up tops.
        """
        return mask_of(c for c in self.up[player] if c != NO_CARD)

    def down_mask(self, player: int) -> int:
        """Return the bitmask of ``player``'s unturned face-down cards.

        Parameters
        ----------
        player : int
            Seat.

        Returns
        -------
        int
            Bitmask of face-down cards.
        """
        return mask_of(c for c in self.down[player] if c != NO_CARD)

    def available(self, player: int) -> int:
        """Return the bitmask of cards ``player`` may currently play from.

        Parameters
        ----------
        player : int
            Seat.

        Returns
        -------
        int
            Hand plus face-up tops.
        """
        return self.hands[player] | self.up_mask(player)


@dataclass(frozen=True)
class TwoHandedObservation:
    """What one player can see.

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
    trump : int
        Trump suit or ``-1``.
    caller : int
        Calling seat or ``-1``.
    hand : int
        Observer's hand bitmask.
    up : tuple of tuple of int
        Face-up tops for both players (``-1`` for none).
    hidden_down : tuple of tuple of bool
        ``hidden_down[p][i]`` is ``True`` if stack ``i`` of player ``p`` still has an
        unseen face-down card.
    opp_hand_size : int
        Number of cards in the opponent's hand.
    trick : tuple of int
        Cards in the current trick.
    leader : int
        Seat leading the current trick.
    tricks_won : tuple of int
        Tricks won so far.
    played : int
        Bitmask of played cards.
    shown_out : tuple of int
        Effective suits each player has shown out of.
    """

    player: int
    dealer: int
    phase: int
    to_act: int
    trump: int
    caller: int
    hand: int
    up: tuple[tuple[int, ...], tuple[int, ...]]
    hidden_down: tuple[tuple[bool, ...], tuple[bool, ...]]
    opp_hand_size: int
    trick: tuple[int, ...]
    leader: int
    tricks_won: tuple[int, int]
    played: int
    shown_out: tuple[int, int]

    def __str__(self) -> str:
        n = EUCHRE_SPEC.names
        opp = 1 - self.player
        trump = SUIT_NAMES[self.trump] if self.trump >= 0 else "-"

        def stacks(p: int) -> str:
            parts = []
            for c, hid in zip(self.up[p], self.hidden_down[p], strict=True):
                top = EUCHRE_SPEC.name(c) if c >= 0 else "--"
                parts.append(f"{top}{'/?' if hid else ''}")
            return " ".join(parts)

        return (
            f"P{self.player} (dealer=P{self.dealer}) trump={trump} caller=P{self.caller}\n"
            f"  your hand : {' '.join(n(self.hand))}\n"
            f"  your table: {stacks(self.player)}\n"
            f"  opp table : {stacks(opp)}   opp hand: {self.opp_hand_size} cards\n"
            f"  trick: {' '.join(n(list(self.trick)))}   tricks won: {self.tricks_won}"
        )


class TwoHandedEuchre:
    """Two-handed euchre implementing :class:`cardsim.core.game.Game`.

    Parameters
    ----------
    config : TwoHandedEuchreConfig, optional
        Rule options; defaults to the standard rules.
    """

    name = "two_handed_euchre"
    num_players = 2
    spec = EUCHRE_SPEC

    def __init__(self, config: TwoHandedEuchreConfig | None = None) -> None:
        self.config = config or TwoHandedEuchreConfig()

    # ------------------------------------------------------------------ setup
    def new_state(self, rng: np.random.Generator, dealer: int | None = None) -> TwoHandedState:
        """Deal a new hand.

        Cards are dealt 4 face-down to each player, then 4 face-up on top, then 4
        to each hand.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source.
        dealer : int, optional
            Dealer seat; random if omitted.

        Returns
        -------
        TwoHandedState
            State at the start of bidding.
        """
        if dealer is None:
            dealer = int(rng.integers(2))
        d0, d1, u0, u1, h0, h1 = Deck(EUCHRE_SPEC).deal(rng, [4] * 6)
        return self.state_from_cards(dealer, (h0, h1), (u0, u1), (d0, d1))

    def state_from_cards(
        self,
        dealer: int,
        hands: tuple[list[int], list[int]],
        up: tuple[list[int], list[int]],
        down: tuple[list[int], list[int]],
    ) -> TwoHandedState:
        """Build a bidding-phase state from explicit card lists.

        Parameters
        ----------
        dealer : int
            Dealer seat.
        hands : tuple of list of int
            Each player's 4 hand cards.
        up : tuple of list of int
            Each player's 4 face-up cards (stack order).
        down : tuple of list of int
            Each player's 4 face-down cards (same stack order as ``up``).

        Returns
        -------
        TwoHandedState
            State at the start of bidding.

        Raises
        ------
        ValueError
            If the cards are not exactly the 24-card deck.
        """
        everything = [*hands[0], *hands[1], *up[0], *up[1], *down[0], *down[1]]
        if sorted(everything) != list(range(EUCHRE_SPEC.size)):
            raise ValueError("cards must be a partition of the 24-card deck")
        return TwoHandedState(
            dealer=dealer,
            hands=(mask_of(hands[0]), mask_of(hands[1])),
            up=(tuple(up[0]), tuple(up[1])),
            down=(tuple(down[0]), tuple(down[1])),
            phase=Phase.BID_NON_DEALER,
            to_act=1 - dealer,
        )

    # ------------------------------------------------------------ protocol
    def current_player(self, state: TwoHandedState) -> int:
        """Return the seat to act, or ``-1`` if the hand is over.

        Parameters
        ----------
        state : TwoHandedState
            Game state.

        Returns
        -------
        int
            Seat index.
        """
        return state.to_act

    def is_terminal(self, state: TwoHandedState) -> bool:
        """Return whether the hand is over.

        Parameters
        ----------
        state : TwoHandedState
            Game state.

        Returns
        -------
        bool
            ``True`` once all tricks are played (or both players passed).
        """
        return state.phase == Phase.DONE

    def legal_actions(self, state: TwoHandedState) -> list[int]:
        """Return legal actions.

        Parameters
        ----------
        state : TwoHandedState
            Game state.

        Returns
        -------
        list of int
            Legal actions (see module docstring for the encoding).
        """
        if state.phase == Phase.BID_NON_DEALER:
            return [CALL_BASE + s for s in range(4)] + [PASS]
        if state.phase == Phase.BID_DEALER:
            calls = [CALL_BASE + s for s in range(4)]
            return calls if self.config.stick_the_dealer else [*calls, PASS]
        if state.phase == Phase.PLAY:
            avail = state.available(state.to_act)
            if state.trick:
                avail = legal_follow_mask(avail, state.trick[0], trump_tables(state.trump))
            return list(iter_bits(avail))
        return []

    def apply(self, state: TwoHandedState, action: int) -> TwoHandedState:
        """Return the state after ``action``.

        Parameters
        ----------
        state : TwoHandedState
            Game state.
        action : int
            A legal action.

        Returns
        -------
        TwoHandedState
            New state.

        Raises
        ------
        ValueError
            If ``action`` is illegal.
        """
        if action not in self.legal_actions(state):
            raise ValueError(f"illegal action {action} in phase {state.phase}")
        p = state.to_act
        history = (*state.history, (p, action))
        if state.phase in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
            return self._apply_bid(state, action, history)
        return self._apply_play(state, action, history)

    def _apply_bid(
        self, state: TwoHandedState, action: int, history: tuple[tuple[int, int], ...]
    ) -> TwoHandedState:
        p = state.to_act
        if action == PASS:
            if state.phase == Phase.BID_NON_DEALER:
                return replace(state, phase=Phase.BID_DEALER, to_act=state.dealer, history=history)
            return replace(state, phase=Phase.DONE, to_act=-1, history=history)
        lead = {
            "non_dealer": state.non_dealer,
            "dealer": state.dealer,
            "caller": p,
        }[self.config.first_lead]
        return replace(
            state,
            phase=Phase.PLAY,
            trump=action - CALL_BASE,
            caller=p,
            leader=lead,
            to_act=lead,
            history=history,
        )

    def _apply_play(
        self, state: TwoHandedState, card: int, history: tuple[tuple[int, int], ...]
    ) -> TwoHandedState:
        p = state.to_act
        hands = list(state.hands)
        up = [list(state.up[0]), list(state.up[1])]
        down = [list(state.down[0]), list(state.down[1])]
        pending = list(state.pending_flips)
        shown_out = list(state.shown_out)
        tables = trump_tables(state.trump)

        if hands[p] & bit(card):
            hands[p] &= ~bit(card)
        else:
            i = up[p].index(card)
            up[p][i] = NO_CARD
            if down[p][i] != NO_CARD:
                if self.config.flip_timing == "immediate":
                    up[p][i], down[p][i] = down[p][i], NO_CARD
                else:
                    pending.append((p, i))

        if state.trick:
            led = tables.eff_suit[state.trick[0]]
            if tables.eff_suit[card] != led:
                shown_out[p] |= 1 << led

        trick = (*state.trick, card)
        played = state.played | bit(card)
        tricks_won = state.tricks_won
        leader, to_act, phase = state.leader, 1 - p, Phase.PLAY

        if len(trick) == 2:
            winner = 1 - leader if tables.beats(trick[0], trick[1]) else leader
            won = list(tricks_won)
            won[winner] += 1
            tricks_won = (won[0], won[1])
            for q, i in pending:
                up[q][i], down[q][i] = down[q][i], NO_CARD
            pending = []
            trick = ()
            leader = to_act = winner
            if sum(tricks_won) == self.config.total_tricks:
                phase, to_act = Phase.DONE, -1

        return replace(
            state,
            hands=(hands[0], hands[1]),
            up=(tuple(up[0]), tuple(up[1])),
            down=(tuple(down[0]), tuple(down[1])),
            phase=phase,
            to_act=to_act,
            leader=leader,
            trick=trick,
            tricks_won=tricks_won,
            played=played,
            pending_flips=tuple(pending),
            shown_out=(shown_out[0], shown_out[1]),
            history=history,
        )

    def returns(self, state: TwoHandedState) -> tuple[float, float]:
        """Return points scored by each seat.

        Parameters
        ----------
        state : TwoHandedState
            Terminal state.

        Returns
        -------
        tuple of float
            Points for seat 0 and seat 1 (``(0, 0)`` if nobody called).
        """
        if state.caller < 0:
            return (0.0, 0.0)
        c_pts, d_pts = self.config.score(state.tricks_won[state.caller])
        out = [0.0, 0.0]
        out[state.caller] = float(c_pts)
        out[1 - state.caller] = float(d_pts)
        return (out[0], out[1])

    def summary(self, state: TwoHandedState) -> dict[str, Any]:
        """Return a flat summary of a finished hand.

        Parameters
        ----------
        state : TwoHandedState
            Terminal state.

        Returns
        -------
        dict
            Dealer, caller, trump and tricks won.
        """
        return {
            "dealer": state.dealer,
            "caller": state.caller,
            "trump": EUCHRE_SPEC.suits[state.trump] if state.trump >= 0 else "",
            "caller_tricks": state.tricks_won[state.caller] if state.caller >= 0 else -1,
            "stuck": int(state.caller == state.dealer),
        }

    def observation(self, state: TwoHandedState, player: int) -> TwoHandedObservation:
        """Return what ``player`` can see.

        Parameters
        ----------
        state : TwoHandedState
            Game state.
        player : int
            Observing seat.

        Returns
        -------
        TwoHandedObservation
            The observation.
        """
        return TwoHandedObservation(
            player=player,
            dealer=state.dealer,
            phase=state.phase,
            to_act=state.to_act,
            trump=state.trump,
            caller=state.caller,
            hand=state.hands[player],
            up=state.up,
            hidden_down=tuple(tuple(c != NO_CARD for c in state.down[q]) for q in (0, 1)),
            opp_hand_size=popcount(state.hands[1 - player]),
            trick=state.trick,
            leader=state.leader,
            tricks_won=state.tricks_won,
            played=state.played,
            shown_out=state.shown_out,
        )

    def state_key(self, state: TwoHandedState) -> tuple:
        """Return a hashable key for transposition tables.

        Parameters
        ----------
        state : TwoHandedState
            Game state.

        Returns
        -------
        tuple
            Key capturing everything that affects future play.
        """
        return (
            state.phase,
            state.hands,
            state.up,
            state.down,
            state.trump,
            state.caller,
            state.leader,
            state.trick,
            state.tricks_won,
        )

    def action_name(self, state: TwoHandedState, action: int) -> str:
        """Render an action.

        Parameters
        ----------
        state : TwoHandedState
            Game state (unused).
        action : int
            Action.

        Returns
        -------
        str
            ``"pass"``, ``"call hearts"`` or a card name like ``"JH"``.
        """
        if action == PASS:
            return "pass"
        if action >= CALL_BASE:
            return f"call {SUIT_NAMES[action - CALL_BASE]}"
        return EUCHRE_SPEC.name(action)

    # ------------------------------------------------------ hidden information
    def _unknown_slots(
        self, state: TwoHandedState, player: int
    ) -> tuple[int, int, list[tuple[int, int]], int]:
        """Return the hidden-card structure from ``player``'s point of view.

        Returns
        -------
        tuple
            ``(unknown_mask, opp_hand_size, down_slots, opp_forbidden_mask)`` where
            ``down_slots`` lists ``(owner, stack)`` for every unseen face-down card.
        """
        opp = 1 - player
        unknown = state.hands[opp] | state.down_mask(0) | state.down_mask(1)
        slots = [(q, i) for q in (0, 1) for i in range(N_STACKS) if state.down[q][i] != NO_CARD]
        forbidden = 0
        if state.trump >= 0 and state.shown_out[opp]:
            tables = trump_tables(state.trump)
            for s in range(4):
                if state.shown_out[opp] >> s & 1:
                    forbidden |= tables.suit_masks[s]
        return unknown, popcount(state.hands[opp]), slots, forbidden

    def _assign(
        self,
        state: TwoHandedState,
        player: int,
        opp_hand: int,
        slots: list[tuple[int, int]],
        rest: list[int],
    ) -> TwoHandedState:
        opp = 1 - player
        down = [list(state.down[0]), list(state.down[1])]
        for (q, i), c in zip(slots, rest, strict=True):
            down[q][i] = c
        hands = list(state.hands)
        hands[opp] = opp_hand
        return replace(
            state,
            hands=(hands[0], hands[1]),
            down=(tuple(down[0]), tuple(down[1])),
        )

    def count_worlds(self, state: TwoHandedState, player: int) -> int:
        """Count the full states consistent with ``player``'s observation.

        Parameters
        ----------
        state : TwoHandedState
            True state.
        player : int
            Observing seat.

        Returns
        -------
        int
            Number of distinct consistent deals of the hidden cards.
        """
        unknown, k, slots, forbidden = self._unknown_slots(state, player)
        allowed = popcount(unknown & ~forbidden)
        return math.comb(allowed, k) * math.factorial(len(slots))

    def determinize(
        self, state: TwoHandedState, player: int, rng: np.random.Generator
    ) -> TwoHandedState:
        """Sample uniformly a full state consistent with ``player``'s observation.

        The opponent's hand is drawn uniformly from unseen cards outside suits the
        opponent has shown out of; the remaining unseen cards are shuffled into
        every unseen face-down slot (the observer's own included).

        Parameters
        ----------
        state : TwoHandedState
            True state.
        player : int
            Observing seat.
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        TwoHandedState
            A consistent full state.
        """
        unknown, k, slots, forbidden = self._unknown_slots(state, player)
        allowed = list(iter_bits(unknown & ~forbidden))
        picks = rng.choice(len(allowed), size=k, replace=False) if k else []
        opp_hand = mask_of(allowed[int(i)] for i in picks)
        rest = [int(c) for c in rng.permutation(list(iter_bits(unknown & ~opp_hand)))]
        return self._assign(state, player, opp_hand, slots, rest)

    def determinize_trump_weighted(
        self, state: TwoHandedState, player: int, rng: np.random.Generator, trump_weight: float
    ) -> TwoHandedState:
        """Sample a consistent full state with the opponent's trumps weighted.

        Each world of :meth:`determinize` is drawn with probability proportional to
        ``trump_weight ** t``, where ``t`` is the number of trumps in the opponent's
        hand: the opponent's hand follows Fisher's noncentral hypergeometric
        distribution (each allowed trump ``trump_weight`` times as likely as another
        allowed card). The draw is exact: first the trump count ``t`` from its
        distribution, then ``t`` trumps and the other cards uniformly, then the rest
        shuffled into the face-down slots as in :meth:`determinize`.

        Parameters
        ----------
        state : TwoHandedState
            True play-phase state (trump called).
        player : int
            Observing seat.
        rng : numpy.random.Generator
            Random source.
        trump_weight : float
            Relative weight of a trump (1 is uniform, but draws a different stream of
            random numbers from :meth:`determinize`).

        Returns
        -------
        TwoHandedState
            A consistent full state.
        """
        unknown, k, slots, forbidden = self._unknown_slots(state, player)
        trump_mask = trump_tables(state.trump).trump_mask
        allowed = unknown & ~forbidden
        trumps = list(iter_bits(allowed & trump_mask))
        others = list(iter_bits(allowed & ~trump_mask))
        lo, hi = max(0, k - len(others)), min(k, len(trumps))
        xs = np.arange(lo, hi + 1)
        n_t, n_o = len(trumps), len(others)
        pmf = np.array([math.comb(n_t, x) * math.comb(n_o, k - x) * trump_weight**x for x in xs])
        t = int(rng.choice(xs, p=pmf / pmf.sum()))
        pick_t = rng.choice(len(trumps), size=t, replace=False) if t else []
        pick_o = rng.choice(len(others), size=k - t, replace=False) if k - t else []
        opp_hand = mask_of(trumps[int(i)] for i in pick_t) | mask_of(others[int(i)] for i in pick_o)
        rest = [int(c) for c in rng.permutation(list(iter_bits(unknown & ~opp_hand)))]
        return self._assign(state, player, opp_hand, slots, rest)

    def enumerate_worlds(self, state: TwoHandedState, player: int) -> Iterator[TwoHandedState]:
        """Yield every full state consistent with ``player``'s observation.

        Parameters
        ----------
        state : TwoHandedState
            True state.
        player : int
            Observing seat.

        Yields
        ------
        TwoHandedState
            Each consistent full state exactly once (see :meth:`count_worlds`).
        """
        unknown, k, slots, forbidden = self._unknown_slots(state, player)
        allowed = list(iter_bits(unknown & ~forbidden))
        for combo in itertools.combinations(allowed, k):
            opp_hand = mask_of(combo)
            rest = list(iter_bits(unknown & ~opp_hand))
            for perm in itertools.permutations(rest):
                yield self._assign(state, player, opp_hand, slots, list(perm))
