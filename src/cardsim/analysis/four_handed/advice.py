"""One-call advice for the tracked player's current four-handed decision.

:func:`advise` looks at a
:class:`~cardsim.games.euchre.four_handed.tracker.FourHandedTracker`, decides whether
the player is bidding, discarding or playing, runs the matching analysis and returns a
JSON-serializable answer in the same shape as the two-handed
:func:`~cardsim.analysis.two_handed.advice.advise`. Worlds are drawn from
:func:`~cardsim.analysis.seeds.position_seed`, so the hint, the coach and a later look
back at the same decision give the same figures.

Bids are recommended by the trained CFR bidder by default (``bidder="cfr"``, the policy
the four-handed bots bid by): ``best`` is its most likely bid and ``cfr`` gives its
probabilities, while ``options`` still value every bid over the sampled worlds (a pass
assuming the bots go on bidding by CFR). ``bidder="heuristic"`` is the older advice:
``best`` is the bid with the highest expected points, a pass valued with point-count
bidding after it.
"""

from __future__ import annotations

from typing import Any

from cardsim.analysis.four_handed.bidding import evaluate_bid, evaluate_discard
from cardsim.analysis.four_handed.play import recommend_play
from cardsim.analysis.seeds import position_seed
from cardsim.games.euchre.four_handed.cfr_bidding import bid_distribution
from cardsim.games.euchre.four_handed.game import Phase
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker, bid_name

__all__ = ["BIDDERS", "CFR_NOTE", "advise", "cfr_block", "options_table"]

BIDDERS = ("cfr", "heuristic")
"""tuple of str: who recommends bids: the trained CFR bidder or the expected points."""

CFR_NOTE = (
    "the recommended bid is the trained CFR bidder's most likely choice; it mixes its "
    "bids, so a bid it makes often is fine too. It calls very freely in round 2 (76-89% "
    "of the time when the bidding reaches a seat), partly because it was trained with "
    "every hand known after the bid; it still won in play against point-count bots"
)
"""str: note added to a bid recommended by the CFR bidder."""

MIXED = 0.8
"""float: below this probability for its most likely bid, the CFR bidder is mixing."""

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


def cfr_block(tracker: FourHandedTracker) -> dict[str, Any]:
    """Return the CFR bidder's view of the tracked player's current bid.

    Parameters
    ----------
    tracker : FourHandedTracker
        A hand at the player's bid.

    Returns
    -------
    dict
        ``probs`` (bid name to probability, most likely first; bids it makes under
        0.5% of the time are left out), ``pick`` (the most likely bid), ``p_pick``,
        ``call_probability`` (of not passing), ``mixed`` (``p_pick`` below
        :data:`MIXED`), ``fallback`` (this hand type was too rare in training, so the
        point count decided) and ``note``.
    """
    pairs, fallback = bid_distribution(tracker.game, tracker.state)
    pairs = sorted(pairs, key=lambda x: -x[1])
    probs = {bid_name(a): round(p, 4) for a, p in pairs if p >= 0.005}
    pick, p_pick = bid_name(pairs[0][0]), pairs[0][1]
    p_pass = sum(p for a, p in pairs if bid_name(a) == "pass")
    return {"probs": probs, "pick": pick, "p_pick": round(p_pick, 4),
            "call_probability": round(1.0 - p_pass, 4),
            "mixed": p_pick < MIXED, "fallback": fallback, "note": CFR_NOTE}  # fmt: skip


def advise(
    tracker: FourHandedTracker,
    *,
    n_samples: int = 200,
    bidder: str = "cfr",
    pass_mode: str | None = None,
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
    bidder : {"cfr", "heuristic"}, default "cfr"
        Who recommends a bid: the trained CFR bidder (``best`` is its most likely bid,
        and ``cfr`` is added) or the expected points (``best`` is the top option).
        Discards and cards are always the top option.
    pass_mode : str, optional
        How the bidding goes on after a pass (see
        :func:`~cardsim.analysis.four_handed.bidding.evaluate_bid`); default
        ``bidder``.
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
        ``ranked`` (by expected points), ``best_ev`` (``ranked[0]``), ``margin_in_se``
        (between ``ranked[0]`` and ``ranked[1]``), ``n_worlds``, ``world_mode``,
        ``worlds`` (always ``"uniform"``), ``perspective``, ``notes``, ``bidder`` and,
        for a bid with ``bidder="cfr"``, ``cfr`` (see :func:`cfr_block`).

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
    if bidder not in BIDDERS:
        raise ValueError(f"bidder must be one of {BIDDERS}")
    if seed is None:
        seed = position_seed(tracker)
    side = "your side's"
    cfr = None
    if s.phase in (Phase.BID_R1, Phase.BID_R2):
        ev = evaluate_bid(game, s, pass_mode=pass_mode or bidder, n_samples=n_samples,
                          seed=seed, backend=backend)  # fmt: skip
        items = {name: a.metrics for name, a in ev.options.items()}
        decision, result, notes = "bid", ev.result, list(ev.notes)
        perspective = (f"ev is {side} net points for the hand; p_make etc. describe whichever "
                       "side makes trump (for 'pass', the side that names it later)")  # fmt: skip
        if bidder == "cfr":
            cfr = cfr_block(tracker)
            notes.insert(0, CFR_NOTE)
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
    out = {"decision": decision, "best": ranked[0], "best_ev": ranked[0], "ranked": ranked,
           "margin_in_se": margin, "options": options, "n_worlds": result.n_worlds,
           "world_mode": result.mode, "worlds": "uniform", "perspective": perspective,
           "notes": notes, "bidder": bidder if decision == "bid" else "ev"}  # fmt: skip
    if cfr is not None:
        out["best"] = cfr["pick"]
        out["cfr"] = cfr
    return out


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
    if "cfr" in advice:
        probs = ", ".join(f"{n} {p:.0%}" for n, p in advice["cfr"]["probs"].items())
        lines.append(f"CFR bidder: {probs}")
    return "\n".join(lines)
