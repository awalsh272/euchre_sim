"""Visible-card features of a two-handed euchre play decision.

Everything here uses only what the player to act can see: their hand, both players'
face-up cards, the cards played so far and the suits the opponent has shown out of. The
play study logs these features for every decision, and the coach can use the same
functions on a live hand, so a rule fitted on the study can be matched to the table.

Card sources
------------
A card the player can play comes from one of three places:

- ``"hand"``: the four-card hand;
- ``"covered"``: a face-up card with an unturned face-down card under it (playing it
  turns that card up, for both players to see);
- ``"bare"``: a face-up card whose face-down card has already been turned up.
"""

from __future__ import annotations

from math import comb
from typing import Any

from cardsim.core.cards import iter_bits, popcount
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.game import N_STACKS, NO_CARD, TwoHandedState

__all__ = [
    "SOURCES",
    "TRUMP_WEIGHTS",
    "candidate_features",
    "card_class",
    "card_source",
    "decision_features",
    "opponent_bid",
    "opponent_trump_odds",
    "weighted_trump_odds",
]

SOURCES = ("hand", "covered", "bare")
"""tuple of str: Where a playable card sits (see the module docstring)."""

_ACE = 5

TRUMP_WEIGHTS = {"called": 2.83, "stuck": 2.63, "passed": 1.28, "never bid": 0.84}
"""dict: How much likelier each unseen trump is to be in the opponent's hand than another
unseen card, by how the opponent bid (``docs/findings/play_rules.md``, section e:
maximum-likelihood fits on 20,000 self-play deals, scored out of sample)."""


def card_source(state: TwoHandedState, player: int, card: int) -> str:
    """Return where ``card`` sits for ``player``: ``"hand"``, ``"covered"`` or ``"bare"``.

    Parameters
    ----------
    state : TwoHandedState
        Game state.
    player : int
        Seat holding the card.
    card : int
        A card in the player's hand or on one of their face-up stacks.

    Returns
    -------
    str
        One of :data:`SOURCES`.

    Raises
    ------
    ValueError
        If the player cannot play ``card``.
    """
    if state.hands[player] >> card & 1:
        return "hand"
    for i in range(N_STACKS):
        if state.up[player][i] == card:
            return "covered" if state.down[player][i] != NO_CARD else "bare"
    raise ValueError(f"{EUCHRE_SPEC.name(card)} is not playable by seat {player}")


def _higher_out(state: TwoHandedState, player: int, card: int) -> int:
    """Count unplayed cards of ``card``'s effective suit that beat it and ``player`` lacks."""
    t = trump_tables(state.trump)
    mine = state.available(player)
    suit = t.suit_masks[t.eff_suit[card]] & ~state.played & ~mine
    return sum(1 for c in iter_bits(suit) if t.strength[c] > t.strength[card])


def card_class(state: TwoHandedState, player: int, card: int) -> str:
    """Return a player-readable class for ``card``.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state (trump called).
    player : int
        Seat holding the card.
    card : int
        The card.

    Returns
    -------
    str
        ``"trump_boss"`` (a trump no unplayed card outside the player's own can beat),
        ``"trump"``, ``"off_boss"`` (the same for a non-trump suit, e.g. an ace, or a
        king once the ace is gone) or ``"off_low"``.
    """
    t = trump_tables(state.trump)
    boss = _higher_out(state, player, card) == 0
    if t.eff_suit[card] == t.trump:
        return "trump_boss" if boss else "trump"
    return "off_boss" if boss else "off_low"


def opponent_trump_odds(state: TwoHandedState, player: int) -> dict[str, float]:
    """Return the chance the opponent's hand holds trump, under uniform worlds.

    The opponent's hand is a uniform draw from the cards ``player`` cannot see, minus
    any suit the opponent has shown out of (the model :meth:`determinize` samples).
    Face-down cards, the player's own included, hold the rest.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state.
    player : int
        Observing seat.

    Returns
    -------
    dict
        ``unseen`` (cards ``player`` cannot see), ``unseen_trumps``, ``opp_hand``
        (cards in the opponent's hand), ``opp_allowed`` (unseen cards their hand can
        hold, after shown-out suits), ``opp_allowed_trumps``, ``p_opp_trump`` (chance
        of at least one trump in their hand) and ``exp_opp_trumps`` (expected trumps in
        their hand).
    """
    t = trump_tables(state.trump)
    opp = 1 - player
    unknown = state.hands[opp] | state.down_mask(0) | state.down_mask(1)
    forbidden = 0
    for s in range(4):
        if state.shown_out[opp] >> s & 1:
            forbidden |= t.suit_masks[s]
    allowed = unknown & ~forbidden
    k = popcount(state.hands[opp])
    a = popcount(allowed)
    u = popcount(allowed & t.trump_mask)
    p_none = comb(a - u, k) / comb(a, k) if a >= k else 1.0
    return {
        "unseen": popcount(unknown),
        "unseen_trumps": popcount(unknown & t.trump_mask),
        "opp_hand": k,
        "opp_allowed": a,
        "opp_allowed_trumps": u,
        "p_opp_trump": 1.0 - p_none,
        "exp_opp_trumps": k * u / a if a else 0.0,
    }


def opponent_bid(state: TwoHandedState, player: int) -> str:
    """Return how the opponent of ``player`` bid this hand.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state (trump called).
    player : int
        Observing seat.

    Returns
    -------
    str
        A key of :data:`TRUMP_WEIGHTS`: ``"called"`` (the non-dealer called),
        ``"stuck"`` (the dealer had to call after a pass), ``"passed"`` (the non-dealer
        passed, so ``player`` was stuck) or ``"never bid"`` (``player`` called as the
        non-dealer, so the dealer never bid).
    """
    opp = 1 - player
    if state.caller == opp:
        return "stuck" if opp == state.dealer else "called"
    return "never bid" if opp == state.dealer else "passed"


def weighted_trump_odds(hand: int, allowed: int, trumps: int, w: float) -> tuple[float, float]:
    """Return the chance a hand holds trump when each trump is ``w`` times as likely.

    Fisher's noncentral hypergeometric: ``hand`` cards drawn from ``allowed`` unseen
    cards of which ``trumps`` are trumps, each trump weighted ``w`` (``w = 1`` is the
    uniform model of :func:`opponent_trump_odds`).

    Parameters
    ----------
    hand : int
        Cards in the opponent's hand.
    allowed : int
        Unseen cards their hand could hold.
    trumps : int
        Trumps among them.
    w : float
        Trump weight (see :data:`TRUMP_WEIGHTS`).

    Returns
    -------
    tuple of (float, float)
        Chance of at least one trump, and the expected number of trumps.
    """
    if hand <= 0 or trumps <= 0 or allowed <= 0:
        return 0.0, 0.0
    lo, hi = max(0, hand - (allowed - trumps)), min(hand, trumps)
    pmf = {x: comb(trumps, x) * comb(allowed - trumps, hand - x) * w**x for x in range(lo, hi + 1)}
    total = sum(pmf.values())
    return 1.0 - pmf.get(0, 0.0) / total, sum(x * v for x, v in pmf.items()) / total


def decision_features(
    state: TwoHandedState, player: int | None = None, *, tricks_to_make: int = 7
) -> dict[str, Any]:
    """Return visible features of the player's current play decision.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state.
    player : int, optional
        Seat to act (the default).
    tricks_to_make : int, default 7
        Tricks the caller needs (``TwoHandedEuchreConfig.tricks_to_make``).

    Returns
    -------
    dict
        Flat, CSV-friendly features: ``trick`` (1-12), ``role`` (``"caller"`` or
        ``"defender"``), ``dealer`` (0/1), ``leading`` (0/1), ``led`` (card name or
        ``""``), ``led_trump``, ``can_follow``, ``tricks_me``, ``tricks_opp``,
        ``need`` (tricks the player still needs: to make if caller, to euchre if
        defender), ``my_trumps`` (``my_trumps_hand`` + ``my_trumps_up``),
        ``my_boss_trumps`` (own trumps no outside card beats, counted from the top),
        ``my_off_bosses``, ``opp_up_trumps``, ``opp_trump_shown_out``, the
        :func:`opponent_trump_odds` fields, ``my_covered``/``opp_covered`` (stacks
        with a face-down card left), ``my_voids``/``opp_voids_shown`` (non-trump suits
        the player has none of available / the opponent showed out of), ``n_legal``.
    """
    if player is None:
        player = state.to_act
    t = trump_tables(state.trump)
    opp = 1 - player
    mine = state.available(player)
    trumps = [c for c in iter_bits(mine & t.trump_mask)]
    outside = [
        c for c in iter_bits(t.trump_mask & ~state.played & ~mine)
    ]  # unplayed trumps the player does not hold
    top_out = max((t.strength[c] for c in outside), default=-1)
    boss_trumps = sum(1 for c in trumps if t.strength[c] > top_out)
    off_bosses = sum(
        1 for c in iter_bits(mine & ~t.trump_mask) if _higher_out(state, player, c) == 0
    )
    lead = state.trick[0] if state.trick else NO_CARD
    caller = state.caller == player
    won = state.tricks_won
    total = 12
    need = tricks_to_make if caller else total - tricks_to_make + 1
    need = max(0, need - won[player])
    voids = sum(1 for s in range(4) if s != t.trump and not mine & t.suit_masks[s])
    opp_voids = sum(1 for s in range(4) if s != t.trump and state.shown_out[opp] >> s & 1)
    feats: dict[str, Any] = {
        "trick": won[0] + won[1] + 1,
        "role": "caller" if caller else "defender",
        "dealer": int(state.dealer == player),
        "trump_suit": SUIT_NAMES[t.trump],
        "leading": int(not state.trick),
        "led": EUCHRE_SPEC.name(lead) if lead != NO_CARD else "",
        "led_trump": int(lead != NO_CARD and t.eff_suit[lead] == t.trump),
        "can_follow": int(lead != NO_CARD and bool(mine & t.suit_masks[t.eff_suit[lead]])),
        "tricks_me": won[player],
        "tricks_opp": won[opp],
        "need": need,
        "my_trumps": len(trumps),
        "my_trumps_hand": popcount(state.hands[player] & t.trump_mask),
        "my_trumps_up": popcount(state.up_mask(player) & t.trump_mask),
        "my_boss_trumps": boss_trumps,
        "my_off_bosses": off_bosses,
        "opp_up_trumps": popcount(state.up_mask(opp) & t.trump_mask),
        "opp_trump_shown_out": int(state.shown_out[opp] >> t.trump & 1),
        **opponent_trump_odds(state, player),
        "my_covered": sum(1 for c in state.down[player] if c != NO_CARD),
        "opp_covered": sum(1 for c in state.down[opp] if c != NO_CARD),
        "my_voids": voids,
        "opp_voids_shown": opp_voids,
    }
    return feats


def candidate_features(state: TwoHandedState, player: int, card: int) -> dict[str, Any]:
    """Return features of one playable card.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state.
    player : int
        Seat to act.
    card : int
        A legal card.

    Returns
    -------
    dict
        ``card`` (name), ``source`` (:func:`card_source`), ``cls``
        (:func:`card_class`), ``trump`` (0/1), ``ace`` (0/1, non-trump ace),
        ``higher_out`` (unplayed cards of its suit that beat it, outside the player's
        own), ``wins`` (1 if it beats the led card; 0 when leading) and
        ``lowest_in_suit`` (1 if it is the player's lowest available card of its
        effective suit).
    """
    t = trump_tables(state.trump)
    mine = state.available(player)
    same = [c for c in iter_bits(mine & t.suit_masks[t.eff_suit[card]])]
    lead = state.trick[0] if state.trick else NO_CARD
    return {
        "card": EUCHRE_SPEC.name(card),
        "source": card_source(state, player, card),
        "cls": card_class(state, player, card),
        "trump": int(t.eff_suit[card] == t.trump),
        "ace": int(t.eff_suit[card] != t.trump and EUCHRE_SPEC.rank(card) == _ACE),
        "higher_out": _higher_out(state, player, card),
        "wins": int(lead != NO_CARD and t.beats(lead, card)),
        "lowest_in_suit": int(t.strength[card] == min(t.strength[c] for c in same)),
    }
