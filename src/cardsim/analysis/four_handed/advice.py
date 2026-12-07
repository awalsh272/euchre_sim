"""One-call advice for the tracked player's current four-handed decision.

:func:`advise` looks at a
:class:`~cardsim.games.euchre.four_handed.tracker.FourHandedTracker`, decides whether
the player is bidding, discarding or playing, runs the matching analysis and returns a
JSON-serializable answer in the same shape as the two-handed
:func:`~cardsim.analysis.two_handed.advice.advise`. Worlds are drawn from
:func:`~cardsim.analysis.seeds.position_seed`, so the hint, the coach and a later look
back at the same decision give the same figures.
"""

from __future__ import annotations

from typing import Any

from cardsim.analysis.four_handed.bidding import evaluate_bid, evaluate_discard
from cardsim.analysis.four_handed.play import recommend_play
from cardsim.analysis.seeds import position_seed
from cardsim.games.euchre.four_handed.game import Phase
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker

__all__ = ["advise", "options_table"]

_METRICS = (("ev", "ev"), ("make", "p_make"), ("march", "p_march"), ("euchred", "p_euchred"))


def _compact(stats: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric, label in _METRICS:
        m = stats[metric]
        out[label] = round(m.mean, 4)
        if metric == "ev":
            out["ev_se"] = round(m.std_err, 4)
    out["maker_tricks"] = round(stats["maker_tricks"].mean, 3)
    out["p_win"] = round(stats["win"].mean, 4)
    return out


def advise(
    tracker: FourHandedTracker,
    *,
    n_samples: int = 200,
    pass_mode: str = "heuristic",
    seed: int | None = None,
    backend: str = "numba",
) -> dict[str, Any]:
    """Analyze the tracked player's current decision.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand so far, from the player's seat.
    n_samples : int, default 200
        Worlds to sample (late in the hand, card play enumerates them instead).
    pass_mode : str, default "heuristic"
        How the bidding goes on after a pass (see
        :func:`~cardsim.analysis.four_handed.bidding.evaluate_bid`).
    seed : int, optional
        Random seed; default :func:`~cardsim.analysis.seeds.position_seed`.
    backend : str, default "numba"
        Double-dummy backend.

    Returns
    -------
    dict
        ``decision`` (``"bid"``, ``"discard"`` or ``"play"``), ``best``, ``options``
        (name to ``ev``, ``ev_se``, ``p_make``, ``p_march``, ``p_euchred``,
        ``maker_tricks`` and ``p_win``, the chance your side scores the hand),
        ``ranked``, ``margin_in_se``, ``n_worlds``, ``world_mode``,
        ``worlds`` (always ``"uniform"``), ``perspective`` and ``notes``.

    Raises
    ------
    ValueError
        If it is not the tracked player's turn or the hand is over.
    """
    s = tracker.state
    if s.phase == Phase.DONE:
        raise ValueError("the hand is over")
    if s.to_act != tracker.seat:
        raise ValueError(f"it is your {tracker.rel(s.to_act)}'s turn, not yours")
    game = tracker.game
    if seed is None:
        seed = position_seed(tracker)
    side = "your side's"
    if s.phase in (Phase.BID_R1, Phase.BID_R2):
        ev = evaluate_bid(game, s, pass_mode=pass_mode, n_samples=n_samples, seed=seed,
                          backend=backend)  # fmt: skip
        items = {name: a.metrics for name, a in ev.options.items()}
        decision, result, notes = "bid", ev.result, list(ev.notes)
        perspective = (f"ev is {side} net points for the hand; p_make etc. describe whichever "
                       "side makes trump (for 'pass', the side that names it later)")  # fmt: skip
    elif s.phase == Phase.DISCARD:
        ev = evaluate_discard(game, s, n_samples=n_samples, seed=seed, backend=backend)
        items = {name: a.metrics for name, a in ev.options.items()}
        decision, result, notes = "discard", ev.result, list(ev.notes)
        perspective = f"ev is {side} net points for the hand after this discard"
    else:
        rec = recommend_play(game, s, n_samples=n_samples, seed=seed, backend=backend)
        items = {name: a.metrics for name, a in rec.cards.items()}
        decision, result, notes = "play", rec.result, list(rec.notes)
        makers = "your side" if (s.maker & 1) == (tracker.seat & 1) else "the other side"
        perspective = f"ev is {side} net points for the hand; p_make etc. describe {makers}"
    options = {name: _compact(m) for name, m in items.items()}
    ranked = sorted(options, key=lambda n: -options[n]["ev"])
    margin = None
    if len(ranked) > 1:
        gap = options[ranked[0]]["ev"] - options[ranked[1]]["ev"]
        se = options[ranked[0]]["ev_se"]
        margin = round(gap / se, 2) if se > 0 else None
    return {"decision": decision, "best": ranked[0], "ranked": ranked, "margin_in_se": margin,
            "options": options, "n_worlds": result.n_worlds, "world_mode": result.mode,
            "worlds": "uniform", "perspective": perspective, "notes": notes}  # fmt: skip


def options_table(advice: dict[str, Any]) -> str:
    """Render :func:`advise` output as a fixed-width text table.

    Parameters
    ----------
    advice : dict
        Output of :func:`advise`.

    Returns
    -------
    str
        Table of options, best first, with a footer line.
    """
    lines = [f"{'option':<16}{'EV':>8}{'±SE':>7}{'P(make)':>9}{'P(march)':>10}"
             f"{'P(euchred)':>12}{'tricks':>8}"]  # fmt: skip
    for name in advice["ranked"]:
        o = advice["options"][name]
        lines.append(
            f"{name:<16}{o['ev']:>8.3f}{o['ev_se']:>7.3f}{o['p_make']:>9.3f}"
            f"{o['p_march']:>10.3f}{o['p_euchred']:>12.3f}{o['maker_tricks']:>8.2f}"
        )
    margin = advice["margin_in_se"]
    close = " (close call)" if margin is not None and margin < 2 else ""
    lines.append(f"best: {advice['best']}{close}   ({advice['n_worlds']} worlds, "
                 f"{advice['world_mode']})")  # fmt: skip
    return "\n".join(lines)
