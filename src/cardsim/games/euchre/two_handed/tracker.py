"""Follow a real two-handed euchre hand from one player's seat.

The analysis functions need a full :class:`TwoHandedState`, but at a real table a
player only knows their hand, the face-up cards, the cards played and each face-down
card once it turns up. :class:`TableTracker` keeps a full state in which every card the
player cannot see is a *placeholder*: some card consistent with everything seen so far.
Placeholder identities do not matter to the analysis, which only uses the player's
observation and resamples the hidden cards, but they keep the state legal.

When an event contradicts a placeholder (the opponent plays a card that was sitting in
a face-down slot, or a face-down card turns up as something else), the hidden cards are
reassigned so that the state matches what was seen.

Example
-------
>>> t = TableTracker.new(seat=1, dealer=0, hand="JH JD AH 9C", up="KH TS QD 9S",
...                      opp_up="AS KC 9H TD")
>>> t.bid("pass"); t.bid("hearts")            # non-dealer passes, dealer calls hearts
>>> t.play("JH")                              # we lead (non-dealer leads)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from cardsim.core.cards import iter_bits, mask_of
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import (
    CALL_BASE,
    NO_CARD,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedObservation,
    TwoHandedState,
)

__all__ = ["TableTracker", "parse_bid", "parse_card"]

_N_STACKS = 4


def parse_card(card: int | str) -> int:
    """Return a card id from an id or a name such as ``"JH"`` (case-insensitive).

    Parameters
    ----------
    card : int or str
        Card id or name; ``10`` may be written ``T`` or ``10``.

    Returns
    -------
    int
        Card id.

    Raises
    ------
    ValueError
        If the card is unknown.
    """
    if isinstance(card, int):
        if not 0 <= card < EUCHRE_SPEC.size:
            raise ValueError(f"no card with id {card}")
        return card
    name = card.strip().upper().replace("10", "T")
    try:
        return EUCHRE_SPEC.parse(name)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"unknown card {card!r}") from exc


def parse_bid(bid: int | str) -> int:
    """Return a bid action from an action id, ``"pass"`` or a suit name or letter.

    Parameters
    ----------
    bid : int or str
        ``"pass"``, ``"hearts"``, ``"H"``, or an action id.

    Returns
    -------
    int
        ``PASS`` or ``CALL_BASE + suit``.

    Raises
    ------
    ValueError
        If the bid is unknown.
    """
    if isinstance(bid, int):
        if bid == PASS or CALL_BASE <= bid < CALL_BASE + 4:
            return bid
        raise ValueError(f"not a bid action: {bid}")
    b = bid.strip().lower()
    if b == "pass":
        return PASS
    for s, name in enumerate(SUIT_NAMES):
        if b in (name, name[:-1], name[0], EUCHRE_SPEC.suits[s].lower()):
            return CALL_BASE + s
    raise ValueError(f"unknown bid {bid!r}; use pass or a suit")


def _cards(spec: str | Sequence[int | str]) -> list[int]:
    items = spec.replace(",", " ").split() if isinstance(spec, str) else list(spec)
    return [parse_card(c) for c in items]


class TableTracker:
    """A hand followed from one seat, with placeholders for unseen cards.

    Build one with :meth:`new` (or :meth:`from_dict`), then record events in order
    with :meth:`bid`, :meth:`play` and :meth:`reveal`. Whenever a face-down card turns
    up, its identity must be given with :meth:`reveal` before the next event;
    :meth:`pending_reveals` lists the stacks waiting for one.

    Parameters
    ----------
    game : TwoHandedEuchre
        Game (rules).
    seat : int
        The tracked player's seat.
    state : TwoHandedState
        Initial full state, with placeholders for unseen cards.

    Notes
    -----
    Use :meth:`new` rather than this constructor.
    """

    def __init__(self, game: TwoHandedEuchre, seat: int, state: TwoHandedState) -> None:
        self.game = game
        self.seat = seat
        self.state = state
        self.events: list[dict[str, Any]] = []
        self._initial: dict[str, Any] = {}
        # Face-up positions whose card has not been confirmed by the player yet.
        self._unconfirmed: set[tuple[int, int]] = set()

    # ------------------------------------------------------------ construction
    @classmethod
    def new(
        cls,
        seat: int,
        dealer: int,
        hand: str | Sequence[int | str],
        up: str | Sequence[int | str],
        opp_up: str | Sequence[int | str],
        game: TwoHandedEuchre | None = None,
    ) -> TableTracker:
        """Start tracking a hand from the player's view of the deal.

        Parameters
        ----------
        seat : int
            The player's seat (0 or 1).
        dealer : int
            Dealer seat.
        hand : str or sequence
            The player's 4 hand cards, e.g. ``"JH JD AH 9C"``.
        up : str or sequence
            The player's 4 face-up cards, in stack order.
        opp_up : str or sequence
            The opponent's 4 face-up cards, in stack order.
        game : TwoHandedEuchre, optional
            Game; defaults to the standard rules.

        Returns
        -------
        TableTracker
            Tracker at the start of bidding.

        Raises
        ------
        ValueError
            If the cards are not 12 distinct cards, 4 in each group.
        """
        game = game or TwoHandedEuchre()
        h, u, o = _cards(hand), _cards(up), _cards(opp_up)
        seen = [*h, *u, *o]
        if len(h) != 4 or len(u) != 4 or len(o) != 4 or len(set(seen)) != 12:
            raise ValueError("hand, up and opp_up must be 12 distinct cards, 4 each")
        if seat not in (0, 1) or dealer not in (0, 1):
            raise ValueError("seat and dealer must be 0 or 1")
        rest = [c for c in range(EUCHRE_SPEC.size) if c not in seen]
        opp = 1 - seat
        hands: list[list[int]] = [[], []]
        ups: list[list[int]] = [[], []]
        downs: list[list[int]] = [[], []]
        hands[seat], ups[seat], ups[opp] = h, u, o
        hands[opp], downs[seat], downs[opp] = rest[:4], rest[4:8], rest[8:]
        state = game.state_from_cards(dealer, (hands[0], hands[1]), (ups[0], ups[1]),
                                      (downs[0], downs[1]))  # fmt: skip
        t = cls(game, seat, state)
        t._initial = {
            "seat": seat,
            "dealer": dealer,
            "hand": [EUCHRE_SPEC.name(c) for c in h],
            "up": [EUCHRE_SPEC.name(c) for c in u],
            "opp_up": [EUCHRE_SPEC.name(c) for c in o],
        }
        return t

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record of the deal, rules and events.

        Returns
        -------
        dict
            ``rules`` (config fields), the initial view and ``events``; replayed by
            :meth:`from_dict`.
        """
        from cardsim.core.config import config_to_dict

        return {
            "rules": config_to_dict(self.game.config),
            **self._initial,
            "events": [dict(e) for e in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableTracker:
        """Rebuild a tracker by replaying a record from :meth:`to_dict`.

        Parameters
        ----------
        data : dict
            Saved record.

        Returns
        -------
        TableTracker
            Tracker in the saved position.
        """
        game = TwoHandedEuchre(TwoHandedEuchreConfig(**data.get("rules", {})))
        t = cls.new(data["seat"], data["dealer"], data["hand"], data["up"], data["opp_up"],
                    game=game)  # fmt: skip
        for e in data.get("events", []):
            kind = e["type"]
            if kind == "bid":
                t.bid(e["bid"])
            elif kind == "play":
                t.play(e["card"])
            elif kind == "reveal":
                t.reveal(e["seat"], e["stack"], e["card"])
            else:
                raise ValueError(f"unknown event type {kind!r}")
        return t

    # ---------------------------------------------------------------- queries
    @property
    def opponent(self) -> int:
        """int: The opponent's seat."""
        return 1 - self.seat

    def observation(self) -> TwoHandedObservation:
        """Return the tracked player's observation.

        Returns
        -------
        TwoHandedObservation
            What the player sees.
        """
        return self.game.observation(self.state, self.seat)

    def pending_reveals(self) -> list[tuple[int, int]]:
        """List face-up positions whose newly turned card has not been given yet.

        Returns
        -------
        list of tuple of int
            ``(seat, stack)`` pairs, sorted.
        """
        return sorted(self._unconfirmed)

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
            Bids (``"pass"``, suit names) or card names; empty if it is not the
            player's turn or a turned-up card has not been given yet.
        """
        if self.state.to_act != self.seat or self._unconfirmed:
            return []
        out = []
        for a in self.game.legal_actions(self.state):
            if a == PASS:
                out.append("pass")
            elif a >= CALL_BASE:
                out.append(SUIT_NAMES[a - CALL_BASE])
            else:
                out.append(EUCHRE_SPEC.name(a))
        return out

    def summary(self) -> dict[str, Any]:
        """Return the player's view as a JSON-serializable dict.

        Returns
        -------
        dict
            Phase, seats, trump, caller, the player's hand and both tables (hidden
            face-down cards shown as ``"/??"``; a card that has turned up but not been
            given yet as ``"??"``), the trick, tricks won, who is to act,
            legal moves and pending reveals.
        """
        s = self.state
        obs = self.observation()
        n = EUCHRE_SPEC.name

        def table(p: int) -> list[str]:
            out = []
            for i in range(_N_STACKS):
                top = obs.up[p][i]
                label = n(top) if top != NO_CARD else "--"
                if (p, i) in self._unconfirmed:
                    label = "??"  # turned up, but the player has not said what it is
                if obs.hidden_down[p][i]:
                    label += "/??"
                out.append(label)
            return out

        phase = {Phase.BID_NON_DEALER: "bid_non_dealer", Phase.BID_DEALER: "bid_dealer",
                 Phase.PLAY: "play", Phase.DONE: "done"}[s.phase]  # fmt: skip
        return {
            "phase": phase,
            "you": self.seat,
            "dealer": s.dealer,
            "trump": SUIT_NAMES[s.trump] if s.trump >= 0 else None,
            "caller": s.caller if s.caller >= 0 else None,
            "your_hand": [n(c) for c in iter_bits(s.hands[self.seat])],
            "your_table": table(self.seat),
            "opp_table": table(self.opponent),
            "opp_hand_size": obs.opp_hand_size,
            "trick": [n(c) for c in s.trick],
            "leader": s.leader if s.leader >= 0 else None,
            "tricks_won": {"you": s.tricks_won[self.seat], "opp": s.tricks_won[self.opponent]},
            "to_act": "you" if s.to_act == self.seat else ("opp" if s.to_act >= 0 else None),
            "legal_moves": self.legal_moves(),
            "pending_reveals": [{"seat": q, "stack": i} for q, i in self.pending_reveals()],
            "points": list(self.game.returns(s)) if s.phase == Phase.DONE else None,
        }

    # ----------------------------------------------------------------- events
    def _require_no_reveals(self) -> None:
        if self._unconfirmed:
            pos = ", ".join(f"seat {q} stack {i}" for q, i in self.pending_reveals())
            raise ValueError(f"give the newly turned face-down card(s) first: {pos}")

    def bid(self, bid: int | str) -> None:
        """Record the bid of the seat to act.

        Parameters
        ----------
        bid : int or str
            ``"pass"``, a suit, or an action id.

        Raises
        ------
        ValueError
            If it is not a bidding phase or the bid is illegal.
        """
        action = parse_bid(bid)
        if self.state.phase not in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
            raise ValueError("bidding is over")
        if action not in self.game.legal_actions(self.state):
            raise ValueError("the dealer must call a suit (stick the dealer)")
        self.state = self.game.apply(self.state, action)
        self.events.append({"type": "bid", "bid": "pass" if action == PASS
                            else SUIT_NAMES[action - CALL_BASE]})  # fmt: skip

    def play(self, card: int | str) -> None:
        """Record a card played by the seat to act.

        For the opponent, a card that is not one of their face-up cards is taken to
        come from their hand.

        Parameters
        ----------
        card : int or str
            Card id or name.

        Raises
        ------
        ValueError
            If it is not the play phase, a reveal is pending, or the card cannot have
            been played (already seen elsewhere, or illegal).
        """
        c = parse_card(card)
        s = self.state
        if s.phase != Phase.PLAY:
            raise ValueError("not in the play phase")
        self._require_no_reveals()
        p = s.to_act
        if p == self.opponent:
            from_hand = not s.up_mask(p) >> c & 1
            if from_hand and self._known_mask() >> c & 1:
                raise ValueError(f"{EUCHRE_SPEC.name(c)} is not in the opponent's hand")
            forbidden = 0
            if s.trick:
                t = trump_tables(s.trump)
                led = t.eff_suit[s.trick[0]]
                if t.eff_suit[c] != led:
                    forbidden |= t.suit_masks[led]  # showing out of the led suit
            if from_hand or forbidden:
                self._reassign(require_in_opp_hand=c if from_hand else None,
                               extra_forbidden=forbidden)  # fmt: skip
                s = self.state
        if c not in self.game.legal_actions(s):
            raise ValueError(f"{EUCHRE_SPEC.name(c)} is not a legal play now")
        before = s
        self.state = self.game.apply(s, c)
        self.events.append({"type": "play", "card": EUCHRE_SPEC.name(c)})
        self._note_flips(before, self.state)

    def reveal(self, seat: int, stack: int, card: int | str) -> None:
        """Give the identity of a face-down card that has just turned up.

        Parameters
        ----------
        seat : int
            Owner of the stack.
        stack : int
            Stack index (0-3, in the order the face-up cards were given).
        card : int or str
            The card that turned up.

        Raises
        ------
        ValueError
            If that stack is not waiting for a reveal or the card was already seen.
        """
        c = parse_card(card)
        if (seat, stack) not in self._unconfirmed:
            raise ValueError(f"seat {seat} stack {stack} has no newly turned card to give")
        placeholder = self.state.up[seat][stack]
        self._unconfirmed.discard((seat, stack))
        if c != placeholder:
            if self._known_mask() >> c & 1:
                self._unconfirmed.add((seat, stack))
                raise ValueError(f"{EUCHRE_SPEC.name(c)} has already been seen elsewhere")
            self._swap(placeholder, c)
        if not self._unconfirmed:
            # Re-deal once every card turned up this trick is known: until then the
            # card the opponent must hold can still sit under another unconfirmed
            # stack (both stacks flip when a trick ends), and re-dealing early can find
            # no deal that fits.
            self._reassign()
        self.events.append(
            {"type": "reveal", "seat": seat, "stack": stack, "card": EUCHRE_SPEC.name(c)}
        )

    # ------------------------------------------------------------ internals
    def _known_mask(self) -> int:
        """Cards whose position the player knows."""
        s = self.state
        known = s.hands[self.seat] | s.played
        for q in (0, 1):
            for i in range(_N_STACKS):
                if s.up[q][i] != NO_CARD and (q, i) not in self._unconfirmed:
                    known |= 1 << s.up[q][i]
        return known

    def _note_flips(self, before: TwoHandedState, after: TwoHandedState) -> None:
        for q in (0, 1):
            for i in range(_N_STACKS):
                turned = before.down[q][i] != NO_CARD and after.down[q][i] == NO_CARD
                if turned and after.up[q][i] != NO_CARD:
                    self._unconfirmed.add((q, i))

    def _swap(self, a: int, b: int) -> None:
        """Exchange the positions of cards ``a`` and ``b`` in the state."""
        s = self.state

        def sub(c: int) -> int:
            return b if c == a else a if c == b else c

        def sub_mask(m: int) -> int:
            return mask_of(sub(c) for c in iter_bits(m))

        self.state = replace(
            s,
            hands=(sub_mask(s.hands[0]), sub_mask(s.hands[1])),
            up=tuple(tuple(sub(c) if c != NO_CARD else c for c in row) for row in s.up),
            down=tuple(tuple(sub(c) if c != NO_CARD else c for c in row) for row in s.down),
        )

    def _reassign(self, require_in_opp_hand: int | None = None, extra_forbidden: int = 0) -> None:
        """Re-deal hidden cards so the opponent's hand obeys every constraint.

        Hidden cards are the opponent's hand and every unrevealed face-down card;
        unconfirmed face-up cards are left alone. The opponent's hand must avoid suits
        they have shown out of (plus ``extra_forbidden``) and contain
        ``require_in_opp_hand``.
        """
        s = self.state
        opp = self.opponent
        forbidden = extra_forbidden
        if s.trump >= 0 and s.shown_out[opp]:
            t = trump_tables(s.trump)
            for e in range(4):
                if s.shown_out[opp] >> e & 1:
                    forbidden |= t.suit_masks[e]
        slots = [(q, i) for q in (0, 1) for i in range(_N_STACKS) if s.down[q][i] != NO_CARD]
        current_hand = list(iter_bits(s.hands[opp]))
        current_down = [s.down[q][i] for q, i in slots]
        pool = current_hand + current_down
        k = len(current_hand)
        new_hand: list[int] = []
        if require_in_opp_hand is not None:
            if require_in_opp_hand not in pool or forbidden >> require_in_opp_hand & 1:
                raise ValueError("that card cannot be in the opponent's hand")
            new_hand.append(require_in_opp_hand)
        for c in current_hand + current_down:  # prefer keeping current hand cards
            if len(new_hand) == k:
                break
            if c not in new_hand and not forbidden >> c & 1:
                new_hand.append(c)
        if len(new_hand) < k:
            raise ValueError("no deal of the hidden cards fits what has been seen")
        rest = [c for c in current_down if c not in new_hand]
        rest += [c for c in current_hand if c not in new_hand]
        down = [list(s.down[0]), list(s.down[1])]
        for (q, i), c in zip(slots, rest, strict=True):
            down[q][i] = c
        hands = list(s.hands)
        hands[opp] = mask_of(new_hand)
        self.state = replace(
            s,
            hands=(hands[0], hands[1]),
            down=(tuple(down[0]), tuple(down[1])),
        )
