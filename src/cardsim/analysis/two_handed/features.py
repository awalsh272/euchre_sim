"""Hand features for two-handed euchre bidding records.

Features use only cards the bidder can see: their hand, their own face-up cards and the
opponent's face-up cards. They describe each suit as a candidate trump.
"""

from __future__ import annotations

from typing import Any

from cardsim.core.cards import iter_bits
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.agents import pick_suit, suit_strength
from cardsim.games.euchre.two_handed.game import Phase, TwoHandedState

__all__ = ["OPTION_NAMES", "card_list", "hand_features"]

OPTION_NAMES = (*SUIT_NAMES, "pass")
"""tuple of str: Bid option labels used in records (four suits, then ``"pass"``)."""

_ACE = 5


def card_list(mask: int) -> str:
    """Render a card bitmask as a space-separated, sorted string of card names.

    Parameters
    ----------
    mask : int
        Card bitmask.

    Returns
    -------
    str
        For example ``"9C JH AS"`` (ordered by card id).
    """
    return " ".join(EUCHRE_SPEC.name(c) for c in iter_bits(mask))


def hand_features(state: TwoHandedState, player: int) -> dict[str, Any]:
    """Return visible-card features of ``player``'s holding for every candidate trump.

    Parameters
    ----------
    state : TwoHandedState
        Bidding-phase state.
    player : int
        Bidder seat.

    Returns
    -------
    dict
        ``hand``, ``up`` and ``opp_up`` card strings, then for each suit name ``s``:
        ``trumps_s`` (visible own trumps, bowers included), ``right_s`` and ``left_s``
        (own right/left bower visible, 0/1), ``off_aces_s`` (own visible non-trump
        aces), ``opp_trumps_s`` (trumps on the opponent's face-up cards) and
        ``strength_s`` (:func:`cardsim.games.euchre.two_handed.agents.suit_strength`). Finally
        ``best_strength_suit`` and ``best_strength``, and ``linear_suit`` (the linear suit
        rule's pick for the bidder's role, :func:`cardsim.games.euchre.two_handed.agents.pick_suit`;
        the bots' suit since schema 1.2).
    """
    opp = 1 - player
    mine = state.available(player)
    opp_up = state.up_mask(opp)
    out: dict[str, Any] = {
        "hand": card_list(state.hands[player]),
        "up": card_list(state.up_mask(player)),
        "opp_up": card_list(opp_up),
    }
    strengths = {}
    for s, name in enumerate(SUIT_NAMES):
        t = trump_tables(s)
        out[f"trumps_{name}"] = (mine & t.trump_mask).bit_count()
        out[f"right_{name}"] = int(bool(mine >> t.right_bower & 1))
        out[f"left_{name}"] = int(bool(mine >> t.left_bower & 1))
        out[f"off_aces_{name}"] = sum(
            1 for c in iter_bits(mine & ~t.trump_mask) if EUCHRE_SPEC.rank(c) == _ACE
        )
        out[f"opp_trumps_{name}"] = (opp_up & t.trump_mask).bit_count()
        strengths[name] = suit_strength(state, player, s)
        out[f"strength_{name}"] = round(strengths[name], 4)
    best = max(SUIT_NAMES, key=lambda n: strengths[n])
    out["best_strength_suit"] = best
    out["best_strength"] = round(strengths[best], 4)
    role = "non_dealer" if state.phase == Phase.BID_NON_DEALER else "dealer"
    out["linear_suit"] = SUIT_NAMES[pick_suit(state, player, role)]
    return out
