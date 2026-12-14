"""Rebuild the positions of a dataset deal, and what a decision row says about them.

A deal row holds the rules, the whole deal and every action, so replaying
``actions[:at]`` gives the state of any decision. This module does that replay and
derives, from a state, the fields a decision row repeats: the decider's view
(:func:`infoset_from_state`), the decision's kind, bidding round and trick
(:func:`decision_context`), and the legal moves with their names. The checker uses it
to prove every stored decision matches its deal; the dataset generator will use it to
write them.
"""

from __future__ import annotations

from typing import Any

from cardsim.core.config import config_from_dict
from cardsim.variants import get_variant

__all__ = [
    "decision_context",
    "game_for",
    "infoset_from_state",
    "legal_moves",
    "replay_deal",
]

_KINDS = {
    # variant: phase -> (kind, bidding round)
    "two_handed": {0: ("bid", 1), 1: ("bid", 1), 2: ("play", None)},
    "four_handed": {0: ("bid", 1), 1: ("discard", None), 2: ("bid", 2), 3: ("play", None)},
}


def game_for(variant: str, rules: dict[str, Any]) -> Any:
    """Return the game of a variant with the given rules.

    Parameters
    ----------
    variant : str
        Variant name.
    rules : dict
        Config fields (``config_to_dict``).

    Returns
    -------
    TwoHandedEuchre or FourHandedEuchre
        The game.
    """
    v = get_variant(variant)
    return v.load("game_cls")(config_from_dict(v.game, rules))


def replay_deal(
    variant: str, rules: dict[str, Any], deal: dict[str, Any], actions: list[Any]
) -> tuple[Any, list[Any]]:
    """Replay a deal's actions and return the game and the state before each one.

    Parameters
    ----------
    variant : str
        Variant name.
    rules : dict
        Config fields.
    deal : dict
        The deal as the variant's ``deal_record`` writes it.
    actions : list of [int, int]
        ``[seat, action]`` pairs.

    Returns
    -------
    tuple
        ``(game, states)``: ``states[k]`` is the state before action ``k``, and the last
        one is the state after every action (``len(actions) + 1`` states).

    Raises
    ------
    ValueError
        If a seat acts out of turn or an action is not legal.
    """
    game = game_for(variant, rules)
    state = get_variant(variant).load("deal_from_record")(game, deal)
    states = [state]
    for k, (seat, action) in enumerate(actions):
        if state.to_act != seat:
            raise ValueError(f"action {k}: seat {seat} is not to act")
        if action not in game.legal_actions(state):
            raise ValueError(f"action {k}: {action} is not legal")
        state = game.apply(state, action)
        states.append(state)
    return game, states


def decision_context(variant: str, state: Any) -> dict[str, Any]:
    """Return a decision's ``kind``, bidding ``round`` and ``trick`` from its state.

    Parameters
    ----------
    variant : str
        Variant name.
    state : TwoHandedState or FourHandedState
        State before the decision.

    Returns
    -------
    dict
        ``{"kind", "round", "trick"}``; ``round`` only for bids, ``trick`` (0-based)
        only for plays.

    Raises
    ------
    ValueError
        If the hand is over.
    """
    try:
        kind, rnd = _KINDS[variant][state.phase]
    except KeyError:
        raise ValueError("no decision in a finished hand") from None
    trick = int(sum(state.tricks_won)) if kind == "play" else None
    return {"kind": kind, "round": rnd, "trick": trick}


def legal_moves(game: Any, state: Any) -> tuple[list[int], list[str]]:
    """Return the legal action ids, sorted, and their names.

    Parameters
    ----------
    game : TwoHandedEuchre or FourHandedEuchre
        The game.
    state : TwoHandedState or FourHandedState
        State before the decision.

    Returns
    -------
    tuple of list
        ``(legal, legal_names)``.
    """
    legal = sorted(int(a) for a in game.legal_actions(state))
    return legal, [game.action_name(state, a) for a in legal]


def infoset_from_state(variant: str, game: Any, state: Any, seat: int) -> dict[str, Any]:
    """Return what ``seat`` sees in ``state``, as a decision row's ``infoset``.

    Only what the seat can see goes in, seats relative to it, so every world consistent
    with its view gives the same infoset.

    Parameters
    ----------
    variant : str
        Variant name.
    game : TwoHandedEuchre or FourHandedEuchre
        The game.
    state : TwoHandedState or FourHandedState
        State before the decision.
    seat : int
        The decider.

    Returns
    -------
    dict
        Fields of :class:`cardsim.data.schemas.Infoset2H` or
        :class:`~cardsim.data.schemas.Infoset4H`.

    Raises
    ------
    NotImplementedError
        For a variant without an infoset layout yet.
    """
    if variant == "four_handed":
        return _infoset_4h(game, state, seat)
    if variant != "two_handed":
        raise NotImplementedError(f"no infoset layout for {variant} yet")
    obs = game.observation(state, seat)
    me, opp = seat, 1 - seat

    def rel(s: int) -> int:
        return -1 if s < 0 else int(s != seat)

    follows = state.leader != seat and len(obs.trick) == 1
    return {
        "am_dealer": obs.dealer == seat,
        "phase": int(obs.phase),
        "trump": int(obs.trump),
        "caller": rel(obs.caller),
        "hand": int(obs.hand),
        "my_up": [int(c) for c in obs.up[me]],
        "opp_up": [int(c) for c in obs.up[opp]],
        "my_covered": [bool(h) for h in obs.hidden_down[me]],
        "opp_covered": [bool(h) for h in obs.hidden_down[opp]],
        "opp_hand_size": int(obs.opp_hand_size),
        "trick_lead": int(obs.trick[0]) if follows else -1,
        "leader": rel(obs.leader) if obs.phase == 2 else -1,
        "tricks_won": [int(obs.tricks_won[me]), int(obs.tricks_won[opp])],
        "played": int(obs.played),
        "shown_out": [int(obs.shown_out[me]), int(obs.shown_out[opp])],
        "hist_seat": [rel(p) for p, _ in state.history],
        "hist_action": [int(a) for _, a in state.history],
    }


def _infoset_4h(game: Any, state: Any, seat: int) -> dict[str, Any]:
    obs = game.observation(state, seat)

    def rel(s: int) -> int:
        return -1 if s < 0 else (s - seat) & 3

    def rot(xs: Any) -> list[int]:
        return [int(xs[(seat + k) & 3]) for k in range(4)]

    mine = seat & 1
    return {
        "dealer": rel(obs.dealer),
        "phase": int(obs.phase),
        "upcard": int(obs.upcard),
        "picked_up": bool(obs.picked_up),
        "trump": int(obs.trump),
        "maker": rel(obs.maker),
        "alone": bool(obs.alone),
        "out": rel(obs.out),
        "hand": int(obs.hand),
        "discard": int(obs.discard),
        "hand_sizes": rot(obs.hand_sizes),
        "trick": [int(c) for c in obs.trick],
        "leader": rel(obs.leader) if obs.phase == 3 else -1,
        "tricks_won": [int(obs.tricks_won[mine]), int(obs.tricks_won[1 - mine])],
        "played": int(obs.played),
        "shown_out": rot(obs.shown_out),
        "hist_seat": [rel(p) for p, _ in obs.history],
        "hist_action": [int(a) for _, a in obs.history],
    }
