"""Follow a real four-handed euchre hand from one seat.

:class:`FourHandedTracker` has the same shape as the two-handed
:class:`~cardsim.games.euchre.two_handed.tracker.TableTracker`: start it with
:meth:`~FourHandedTracker.new` from what the player sees (their hand, the upcard, the
dealer), then record every event in order (:meth:`~FourHandedTracker.bid`,
:meth:`~FourHandedTracker.discard`, :meth:`~FourHandedTracker.play`). Cards the player
cannot see are placeholders, re-dealt whenever an event contradicts them (another seat
plays a card its placeholder hand lacks, or shows out of a suit), so
``tracker.state`` is always a legal full state and works with every analysis function.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from cardsim.core.cards import iter_bits, popcount
from cardsim.games.euchre.four_handed.agents import choose_discard
from cardsim.games.euchre.four_handed.config import FourHandedEuchreConfig
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    ORDER_ALONE,
    ORDER_UP,
    PASS,
    SEAT_NAMES,
    FourHandedEuchre,
    FourHandedObservation,
    FourHandedState,
    Phase,
    trick_seats,
)
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.tracker import parse_card

__all__ = ["FourHandedTracker", "bid_name", "parse_bid"]

PHASE_NAMES = {Phase.BID_R1: "bid_round1", Phase.DISCARD: "discard", Phase.BID_R2: "bid_round2",
               Phase.PLAY: "play", Phase.DONE: "done"}  # fmt: skip


def bid_name(action: int) -> str:
    """Return the text of a bid action.

    Parameters
    ----------
    action : int
        A bid action.

    Returns
    -------
    str
        ``"pass"``, ``"order up"``, ``"order up alone"``, a suit name such as
        ``"hearts"``, or ``"hearts alone"``.
    """
    if action == PASS:
        return "pass"
    if action == ORDER_UP:
        return "order up"
    if action == ORDER_ALONE:
        return "order up alone"
    if action >= CALL_ALONE_BASE:
        return f"{SUIT_NAMES[action - CALL_ALONE_BASE]} alone"
    if action >= CALL_BASE:
        return SUIT_NAMES[action - CALL_BASE]
    raise ValueError(f"{action} is not a bid")


def parse_bid(bid: int | str) -> int:
    """Return the action for a bid given as text or an action id.

    Parameters
    ----------
    bid : int or str
        ``"pass"``, ``"order up"`` (or ``"order"``, ``"pick it up"``),
        ``"order up alone"``, a suit name or letter (``"hearts"``, ``"H"``), optionally
        followed by ``"alone"``; or an action id.

    Returns
    -------
    int
        The action.

    Raises
    ------
    ValueError
        If the text is not a bid.
    """
    if isinstance(bid, int):
        return bid
    text = " ".join(str(bid).strip().lower().split())
    alone = text.endswith(" alone") or text == "alone"
    base = text.removesuffix(" alone").removesuffix("alone").strip()
    if base == "pass":
        return PASS
    if base in ("order up", "order", "pick it up", "pick up", "") and (base or alone):
        return ORDER_ALONE if alone else ORDER_UP
    for s, name in enumerate(SUIT_NAMES):
        if base in (name, name[:-1], EUCHRE_SPEC.suits[s].lower()):
            return (CALL_ALONE_BASE if alone else CALL_BASE) + s
    raise ValueError(f"not a bid: {bid!r}")


def _cards(spec: str | Sequence[int | str]) -> list[int]:
    items = spec.split() if isinstance(spec, str) else list(spec)
    return [parse_card(c) for c in items]


class FourHandedTracker:
    """A four-handed hand followed from one seat, with placeholders for unseen cards.

    Parameters
    ----------
    game : FourHandedEuchre
        Game (rules).
    seat : int
        The tracked player's seat.
    state : FourHandedState
        Initial full state, with placeholders for unseen cards.

    Notes
    -----
    Use :meth:`new` rather than this constructor.
    """

    def __init__(self, game: FourHandedEuchre, seat: int, state: FourHandedState) -> None:
        self.game = game
        self.seat = seat
        self.state = state
        self.events: list[dict[str, Any]] = []
        self._initial: dict[str, Any] = {}

    # ------------------------------------------------------------ construction
    @classmethod
    def new(
        cls,
        seat: int,
        dealer: int,
        hand: str | Sequence[int | str],
        upcard: int | str,
        game: FourHandedEuchre | None = None,
    ) -> FourHandedTracker:
        """Start tracking a hand from the player's view of the deal.

        Parameters
        ----------
        seat : int
            The player's seat (0-3; 0 and 2 are partners).
        dealer : int
            Dealer seat.
        hand : str or sequence
            The player's 5 cards, e.g. ``"JH JD AH KH 9C"``.
        upcard : int or str
            The turned-up card.
        game : FourHandedEuchre, optional
            Game; defaults to the standard rules.

        Returns
        -------
        FourHandedTracker
            Tracker at the start of bidding.

        Raises
        ------
        ValueError
            If the cards are not 6 distinct cards (5 in hand) or a seat is out of range.
        """
        game = game or FourHandedEuchre()
        h = _cards(hand)
        up = parse_card(upcard)
        if len(h) != 5 or len({*h, up}) != 6:
            raise ValueError("hand must be 5 distinct cards, and the upcard another")
        if seat not in range(4) or dealer not in range(4):
            raise ValueError("seat and dealer must be 0-3")
        rest = [c for c in range(EUCHRE_SPEC.size) if c not in (*h, up)]
        hands: list[list[int]] = [[], [], [], []]
        hands[seat] = h
        others = [q for q in range(4) if q != seat]
        for k, q in enumerate(others):
            hands[q] = rest[5 * k : 5 * k + 5]
        state = game.state_from_cards(dealer, tuple(hands), up, rest[15:])  # type: ignore[arg-type]
        t = cls(game, seat, state)
        t._initial = {"seat": seat, "dealer": dealer, "hand": [EUCHRE_SPEC.name(c) for c in h],
                      "upcard": EUCHRE_SPEC.name(up)}  # fmt: skip
        return t

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record of the deal, rules and events.

        Returns
        -------
        dict
            ``variant``, ``rules`` (config fields), the initial view and ``events``;
            replayed by :meth:`from_dict`.
        """
        from cardsim.core.config import config_to_dict

        return {"variant": "four_handed", "rules": config_to_dict(self.game.config),
                **self._initial, "events": [dict(e) for e in self.events]}  # fmt: skip

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FourHandedTracker:
        """Rebuild a tracker by replaying a record from :meth:`to_dict`.

        Parameters
        ----------
        data : dict
            Saved record.

        Returns
        -------
        FourHandedTracker
            Tracker in the saved position.
        """
        game = FourHandedEuchre(FourHandedEuchreConfig(**data.get("rules", {})))
        t = cls.new(data["seat"], data["dealer"], data["hand"], data["upcard"], game=game)
        for e in data.get("events", []):
            kind = e["type"]
            if kind == "bid":
                t.bid(e["bid"])
            elif kind == "discard":
                t.discard(e.get("card"))
            elif kind == "play":
                t.play(e["card"])
            else:
                raise ValueError(f"unknown event type {kind!r}")
        return t

    # ---------------------------------------------------------------- queries
    @property
    def partner(self) -> int:
        """int: The tracked player's partner."""
        return (self.seat + 2) & 3

    def observation(self) -> FourHandedObservation:
        """Return the tracked player's observation.

        Returns
        -------
        FourHandedObservation
            What the player sees.
        """
        return self.game.observation(self.state, self.seat)

    def pending_reveals(self) -> list[tuple[int, int]]:
        """Return no pending reveals (four-handed euchre has no face-down stacks).

        Returns
        -------
        list
            Always empty; kept for the two-handed tracker's interface.
        """
        return []

    def to_act(self) -> int:
        """Return the seat to act, or ``-1`` once the hand is over.

        Returns
        -------
        int
            Seat.
        """
        return self.state.to_act

    def legal_moves(self) -> list[str]:
        """Return the tracked player's legal moves when it is their turn.

        Returns
        -------
        list of str
            Bids (see :func:`bid_name`) or card names (to play or, for the dealer
            after an order-up, to discard); empty when it is not their turn.
        """
        if self.state.to_act != self.seat:
            return []
        acts = self.game.legal_actions(self.state)
        if self.state.phase in (Phase.BID_R1, Phase.BID_R2):
            return [bid_name(a) for a in acts]
        return [EUCHRE_SPEC.name(a) for a in acts]

    def rel(self, seat: int) -> str:
        """Return ``seat`` relative to the player: ``you``, ``partner``, ``left`` or ``right``.

        Parameters
        ----------
        seat : int
            Seat.

        Returns
        -------
        str
            The label (``left`` plays right after the player).
        """
        return ("you", "left", "partner", "right")[(seat - self.seat) & 3]

    def summary(self) -> dict[str, Any]:
        """Return the player's view as a JSON-serializable dict.

        Returns
        -------
        dict
            Phase, seats (relative to the player), dealer, upcard, trump, maker, alone,
            who sits out, the player's hand (and, for the dealer, their discard), each
            seat's card count, the current trick (with who played each card), tricks
            won by each side, who is to act, legal moves, and points once done.
        """
        s = self.state
        n = EUCHRE_SPEC.name
        seats = trick_seats(s.leader, s.out) if s.leader >= 0 else ()
        us, them = self.seat & 1, 1 - (self.seat & 1)
        return {
            "variant": "four_handed",
            "phase": PHASE_NAMES[s.phase],
            "you": self.seat,
            "seat_names": {self.rel(q): SEAT_NAMES[q] for q in range(4)},
            "dealer": self.rel(s.dealer),
            "upcard": n(s.upcard),
            "upcard_state": (
                "picked up" if s.picked_up else "turned down" if s.phase != Phase.BID_R1 else "up"
            ),
            "trump": SUIT_NAMES[s.trump] if s.trump >= 0 else None,
            "maker": self.rel(s.maker) if s.maker >= 0 else None,
            "alone": s.alone,
            "sitting_out": self.rel(s.out) if s.out >= 0 else None,
            "your_hand": [n(c) for c in iter_bits(s.hands[self.seat])],
            "your_discard": n(s.discard) if s.discard >= 0 and s.dealer == self.seat else None,
            "hand_sizes": {self.rel(q): popcount(s.hands[q]) for q in range(4)},
            "trick": [
                {"who": self.rel(q), "card": n(c)} for q, c in zip(seats, s.trick, strict=False)
            ],
            "leader": self.rel(s.leader) if s.leader >= 0 else None,
            "tricks_won": {"us": s.tricks_won[us], "them": s.tricks_won[them]},
            "to_act": self.rel(s.to_act) if s.to_act >= 0 else None,
            "legal_moves": self.legal_moves(),
            "bids": [
                {"who": self.rel(q), "bid": bid_name(a)} for q, a in s.history if a >= ORDER_UP
            ],
            "points": (
                {
                    "us": self.game.returns(s)[self.seat],
                    "them": self.game.returns(s)[(self.seat + 1) & 3],
                }
                if s.phase == Phase.DONE
                else None
            ),
        }

    # ----------------------------------------------------------------- events
    def bid(self, bid: int | str) -> None:
        """Record the bid of the seat to act.

        Parameters
        ----------
        bid : int or str
            See :func:`parse_bid`.

        Raises
        ------
        ValueError
            If it is not a bidding phase or the bid is illegal.
        """
        action = parse_bid(bid)
        if self.state.phase not in (Phase.BID_R1, Phase.BID_R2):
            raise ValueError("bidding is over")
        if action not in self.game.legal_actions(self.state):
            raise ValueError(f"{bid_name(action)!r} is not a legal bid now")
        self.state = self.game.apply(self.state, action)
        self.events.append({"type": "bid", "bid": bid_name(action)})

    def discard(self, card: int | str | None = None) -> None:
        """Record the dealer's discard.

        Parameters
        ----------
        card : int or str, optional
            The card, when the tracked player is the dealer. Another dealer's discard
            is unseen: leave it out (a placeholder card is buried).

        Raises
        ------
        ValueError
            If it is not the discard phase, or the card is missing or illegal.
        """
        s = self.state
        if s.phase != Phase.DISCARD:
            raise ValueError("not the discard phase")
        if s.dealer == self.seat:
            if card is None:
                raise ValueError("say which card you discard")
            c = parse_card(card)
            if c not in self.game.legal_actions(s):
                raise ValueError(f"{EUCHRE_SPEC.name(c)} cannot be discarded")
            name: str | None = EUCHRE_SPEC.name(c)
        else:
            if card is not None:
                raise ValueError("another seat's discard is not seen; leave it out")
            c = choose_discard(s.hands[s.dealer], s.trump, s.upcard)
            name = None
        self.state = self.game.apply(s, c)
        self.events.append({"type": "discard", "card": name})

    def play(self, card: int | str) -> None:
        """Record a card played by the seat to act.

        Parameters
        ----------
        card : int or str
            Card id or name.

        Raises
        ------
        ValueError
            If it is not the play phase or the card cannot have been played (already
            seen elsewhere, or illegal for that seat).
        """
        c = parse_card(card)
        s = self.state
        if s.phase != Phase.PLAY:
            raise ValueError("not in the play phase")
        p = s.to_act
        if p != self.seat:
            in_hand = s.hands[p] >> c & 1
            no_suits = 0
            if s.trick:
                t = trump_tables(s.trump)
                led = t.eff_suit[s.trick[0]]
                if t.eff_suit[c] != led:
                    no_suits = 1 << led
            if not in_hand or (no_suits and s.hands[p] & t.suit_masks[led]):
                upcard = s.picked_up and p == s.dealer and c == s.upcard  # known to be there
                if self._known_mask() >> c & 1 and not upcard:
                    raise ValueError(f"{EUCHRE_SPEC.name(c)} cannot be in that hand")
                rng = np.random.default_rng(len(self.events))
                world = self.game.determinize(
                    s, self.seat, rng, holds=None if upcard else (p, c),
                    no_suits=(p, no_suits) if no_suits else None,
                )  # fmt: skip
                # keep the true history and discard: only placeholders move
                s = replace(world, history=s.history, discard=s.discard)
                if s.discard >= 0 and not s.kitty >> s.discard & 1:
                    s = replace(s, discard=next(iter_bits(s.kitty & ~(1 << s.upcard))))
        if c not in self.game.legal_actions(s):
            raise ValueError(f"{EUCHRE_SPEC.name(c)} is not a legal play now")
        self.state = self.game.apply(s, c)
        self.events.append({"type": "play", "card": EUCHRE_SPEC.name(c)})

    def _known_mask(self) -> int:
        """Cards whose place the player knows."""
        s = self.state
        known = s.hands[self.seat] | s.played
        if s.picked_up or s.phase == Phase.BID_R1:
            known |= 1 << s.upcard
        if s.phase != Phase.BID_R1 and not s.picked_up:
            known |= 1 << s.upcard
        if s.dealer == self.seat and s.discard >= 0:
            known |= 1 << s.discard
        return known
