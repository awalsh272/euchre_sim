"""Bidding-study records for four-handed euchre.

The shared runner (:func:`cardsim.analysis.study.run_study`) calls :func:`deal_records`
once per deal when the study's game is ``four_handed_euchre``.

Sampling positions for each role
--------------------------------
Each deal gives eight decisions, one per seat and round (:data:`ROLES`): the seat left
of the dealer in round 1 (``r1_seat1``), then each later seat **after every earlier
seat has passed**, through round 2 to the stuck dealer (``r2_dealer_stuck``). The
earlier passes are forced, whatever those seats hold, just as the two-handed study
evaluates the stuck dealer on every deal. So every role sees an unbiased sample of
random hands, and each row is valued with
:func:`cardsim.analysis.four_handed.bidding.evaluate_bid` over uniform worlds (no
inference from the passes).

At a real table a seat only bids after the earlier seats chose to pass, which makes
their hands weaker than random. The ``reached`` column marks the rows where every
earlier seat's :class:`~cardsim.games.euchre.four_handed.agents.HeuristicAgent` bid is
a pass (with that agent's thresholds), so the rows a table of heuristic bots would
actually reach can be read on their own. The worlds stay uniform either way;
inference-weighted worlds are a later method (M3 in ``docs/four_handed_plan.md``) and
the manifest's ``worlds`` field (``"uniform"``) leaves room for runs that use them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cardsim.analysis.four_handed.bidding import (
    _PLAY_NOTE,
    _WORLDS_NOTE,
    PASS_MODES,
    PASS_NOTES,
    evaluate_bid,
)
from cardsim.core.cards import iter_bits
from cardsim.games.euchre.four_handed.agents import HeuristicAgent, bid_count, hand_count
from cardsim.games.euchre.four_handed.config import FourHandedEuchreConfig
from cardsim.games.euchre.four_handed.game import (
    PASS,
    FourHandedEuchre,
    FourHandedState,
    Phase,
)
from cardsim.games.euchre.four_handed.tracker import bid_name
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables

__all__ = [
    "OPTIONS",
    "ROLES",
    "WORLDS",
    "column_name",
    "deal_records",
    "decision_record",
    "manifest_extras",
    "role_name",
]

ROLES = (
    "r1_seat1",
    "r1_seat2",
    "r1_seat3",
    "r1_dealer",
    "r2_seat1",
    "r2_seat2",
    "r2_seat3",
    "r2_dealer_stuck",
)
"""tuple of str: Decision roles in bidding order (seat 1 sits left of the dealer)."""

OPTIONS = (
    "order_up",
    "order_up_alone",
    *(f"{s}{a}" for s in SUIT_NAMES for a in ("", "_alone")),
    "pass",
)
"""tuple of str: Option labels used in record columns, in a fixed order."""

WORLDS = "uniform"
"""str: How a study's worlds are drawn (recorded in the manifest as ``worlds``)."""

_ACE = 5
_METRICS = (("ev", "ev"), ("make", "p_make"), ("march", "p_march"), ("euchred", "p_euchred"),
            ("win", "p_win"))  # fmt: skip


def column_name(action: int) -> str:
    """Return the record label of a bid action (``bid_name`` with ``_`` for spaces).

    Parameters
    ----------
    action : int
        A bid action.

    Returns
    -------
    str
        One of :data:`OPTIONS`.
    """
    return bid_name(action).replace(" ", "_")


def role_name(state: FourHandedState) -> str:
    """Return the decision role of the seat to act in a bidding state.

    Parameters
    ----------
    state : FourHandedState
        A round-1 or round-2 bidding state.

    Returns
    -------
    str
        One of :data:`ROLES`.
    """
    pos = (state.to_act - state.dealer) % 4
    rnd = 1 if state.phase == Phase.BID_R1 else 2
    if pos == 0:
        return "r1_dealer" if rnd == 1 else "r2_dealer_stuck"
    return f"r{rnd}_seat{pos}"


def _bid_suit(state: FourHandedState, seat: int) -> int:
    """Return the suit the heuristic would name: the upcard's in round 1, else the best count."""
    if state.phase == Phase.BID_R1:
        return EUCHRE_SPEC.suit(state.upcard)
    up = EUCHRE_SPEC.suit(state.upcard)
    hand = state.hands[seat]
    return max((s for s in range(4) if s != up), key=lambda s: (hand_count(hand, s), -s))


def _features(state: FourHandedState, seat: int) -> dict[str, Any]:
    hand = state.hands[seat]
    up_suit = EUCHRE_SPEC.suit(state.upcard)
    out: dict[str, Any] = {
        "hand": " ".join(EUCHRE_SPEC.name(c) for c in iter_bits(hand)),
        "upcard": EUCHRE_SPEC.name(state.upcard),
        "up_suit": SUIT_NAMES[up_suit],
    }
    for s, name in enumerate(SUIT_NAMES):
        t = trump_tables(s)
        out[f"trumps_{name}"] = (hand & t.trump_mask).bit_count()
        out[f"right_{name}"] = int(bool(hand >> t.right_bower & 1))
        out[f"left_{name}"] = int(bool(hand >> t.left_bower & 1))
        out[f"off_aces_{name}"] = sum(
            1 for c in iter_bits(hand & ~t.trump_mask) if EUCHRE_SPEC.rank(c) == _ACE
        )
        out[f"count_{name}"] = hand_count(hand, s)
    suit = _bid_suit(state, seat)
    held = hand | (1 << state.upcard if state.phase == Phase.BID_R1 and seat == state.dealer
                   else 0)  # fmt: skip
    out["bid_suit"] = SUIT_NAMES[suit]
    out["bid_count"] = bid_count(state, seat, suit)
    out["bid_right"] = int(bool(held >> trump_tables(suit).right_bower & 1))
    return out


def decision_record(
    game: FourHandedEuchre,
    state: FourHandedState,
    spec: Any,
    deal_index: int,
    seed: int,
    reached: bool,
) -> dict[str, Any]:
    """Evaluate the bid decision in ``state`` and flatten it into one record.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    state : FourHandedState
        Round-1 or round-2 bidding state.
    spec : StudySpec
        Study parameters (``n_samples``, ``pass_mode``, ``backend``).
    deal_index : int
        Index of the deal within the study.
    seed : int
        Seed of the deal (also seeds the evaluation).
    reached : bool
        Whether every earlier seat's heuristic bid was a pass.

    Returns
    -------
    dict
        One records.csv row (see ``docs/results_schema.md``).
    """
    p = state.to_act
    ev = evaluate_bid(game, state, pass_mode=spec.pass_mode, n_samples=spec.n_samples,
                      backend=spec.backend, seed=seed)  # fmt: skip
    rec: dict[str, Any] = {
        "deal_index": deal_index,
        "seed": seed,
        "decision_role": role_name(state),
        "round": 1 if state.phase == Phase.BID_R1 else 2,
        "position": (p - state.dealer) % 4 or 4,
        "dealer": state.dealer,
        "player": p,
        "reached": int(reached),
    }
    rec.update(_features(state, p))
    rec["heuristic_action"] = column_name(HeuristicAgent().bid(game, state))
    stats = {column_name(a.action): a for a in ev.result.actions}
    for name in OPTIONS:
        a = stats.get(name)
        for metric, col in _METRICS:
            m = a.metrics[metric] if a else None
            rec[f"{col}_{name}"] = m.mean if m else np.nan
            rec[f"{col}_se_{name}"] = m.std_err if m else np.nan
        rec[f"tricks_{name}"] = a.metrics["maker_tricks"].mean if a else np.nan
    best = column_name(ev.result.best("ev").action)
    calls = [n for n in stats if n != "pass"]
    best_call = max(calls, key=lambda n: (stats[n].metrics["ev"].mean, -OPTIONS.index(n)))
    rec["best_action"] = best
    rec["best_ev"] = stats[best].metrics["ev"].mean
    rec["best_call"] = best_call
    rec["best_call_ev"] = stats[best_call].metrics["ev"].mean
    rec["n_worlds"] = ev.result.n_worlds
    rec["world_mode"] = ev.result.mode
    return rec


def deal_records(args: tuple[dict[str, Any], Any, int]) -> list[dict[str, Any]]:
    """Worker: evaluate the eight bid decisions of one deal (see the module docstring).

    Parameters
    ----------
    args : tuple
        ``(config dict, StudySpec, deal index)``.

    Returns
    -------
    list of dict
        One record per role in :data:`ROLES` order (seven if the rules let the dealer
        pass in round 2: no stuck dealer then).
    """
    config, spec, i = args
    game = FourHandedEuchre(FourHandedEuchreConfig(**config))
    seed = spec.seed + i
    state = game.new_state(np.random.default_rng(seed))
    bot = HeuristicAgent()
    reached = True
    out = []
    while state.phase in (Phase.BID_R1, Phase.BID_R2):
        out.append(decision_record(game, state, spec, i, seed, reached))
        if PASS not in game.legal_actions(state):
            break
        reached = reached and bot.bid(game, state) == PASS
        state = game.apply(state, PASS)
    return out


def manifest_extras(spec: Any) -> dict[str, Any]:
    """Return the four-handed fields of a study manifest.

    Parameters
    ----------
    spec : StudySpec
        Study parameters.

    Returns
    -------
    dict
        ``heuristic_rule``, ``worlds``, ``roles`` and ``notes``.

    Raises
    ------
    ValueError
        If ``spec.pass_mode`` is not supported for four-handed euchre.
    """
    if spec.pass_mode not in PASS_MODES:
        raise ValueError(f"four-handed pass_mode must be one of {PASS_MODES}")
    h = HeuristicAgent()
    return {
        "heuristic_rule": (
            f"order up at bid_count>={h.order_threshold}, call at "
            f">={h.call_threshold}, alone at >={h.alone_threshold} "
            "with the right bower"
        ),
        "worlds": WORLDS,
        "roles": list(ROLES),
        "notes": [
            _PLAY_NOTE,
            PASS_NOTES[spec.pass_mode],
            _WORLDS_NOTE,
            "positions: every earlier seat passes, whatever it holds, so each role sees "
            "random hands; the 'reached' column marks rows a table of heuristic bots "
            "would reach",
        ],
    }
