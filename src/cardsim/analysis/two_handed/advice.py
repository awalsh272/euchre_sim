"""One-call advice for the tracked player's current decision.

:func:`advise` looks at a :class:`~cardsim.games.euchre.two_handed.tracker.TableTracker`, decides
whether the player is bidding or playing, runs the matching analysis and returns a
JSON-serializable answer. The CLI, the assistant agent and the web game all use it.

By default the worlds are drawn from a seed derived from the position
(:func:`position_seed`), so every caller that analyzes the same decision with the same
number of worlds gets the same answer: the web game's hint, the coach and a later
look back at that decision agree.

For card play the worlds are conditioned on how the opponent bid (``worlds="bid"``,
the default): each world is weighted by
:data:`~cardsim.analysis.two_handed.play_features.TRUMP_WEIGHTS` to the power of the opponent's
trumps, so the quoted odds rest on hands that hold as many trumps as a caller (or a
passer) really does. Bids are analyzed with uniform worlds either way. See
``docs/findings/pimc_bid_worlds.md``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from cardsim.analysis.play import recommend_play
from cardsim.analysis.two_handed.bidding import evaluate_bid
from cardsim.analysis.two_handed.play_features import TRUMP_WEIGHTS, opponent_bid
from cardsim.games.euchre.two_handed.game import Phase
from cardsim.games.euchre.two_handed.tracker import TableTracker

__all__ = ["ADVICE_WORLDS", "advise", "options_table", "position_seed"]

ADVICE_WORLDS = ("bid", "uniform")
"""tuple of str: World models for :func:`advise` (``worlds``); the first is the default."""

_METRICS = (("ev", "ev"), ("make", "p_make"), ("march", "p_march"), ("euchred", "p_euchred"))


def _compact(stats: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric, label in _METRICS:
        m = stats[metric]
        out[label] = round(m.mean, 4)
        if metric == "ev":
            out["ev_se"] = round(m.std_err, 4)
    out["caller_tricks"] = round(stats["caller_tricks"].mean, 3)
    return out


def position_seed(tracker: TableTracker) -> int:
    """Return a random seed that depends only on the tracked position.

    The seed hashes the rules, the player's initial view and every event so far, so
    two trackers in the same position (for example the live hand and one replayed to
    that point) give the same seed, and any other position gives a different one.

    Parameters
    ----------
    tracker : TableTracker
        The hand so far, from the player's seat.

    Returns
    -------
    int
        A 64-bit seed for :func:`numpy.random.default_rng`.
    """
    record = json.dumps(tracker.to_dict(), sort_keys=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(record.encode()).digest()[:8], "big")


def advise(
    tracker: TableTracker,
    *,
    n_samples: int = 200,
    pass_mode: str = "heuristic",
    seed: int | None = None,
    backend: str = "numba",
    worlds: str = "bid",
) -> dict[str, Any]:
    """Analyze the tracked player's current decision.

    Parameters
    ----------
    tracker : TableTracker
        The hand so far, from the player's seat.
    n_samples : int, default 200
        Worlds to sample (late in the hand, worlds are enumerated instead).
    pass_mode : str, default "heuristic"
        Dealer model for valuing a pass (bidding only).
    seed : int, optional
        Random seed. Default: :func:`position_seed`, so the same position and number of
        worlds always give the same answer.
    backend : str, default "numba"
        Double-dummy solver backend.
    worlds : {"bid", "uniform"}, default "bid"
        Worlds for card play. ``"bid"``: each world weighted by how the opponent bid
        (``TRUMP_WEIGHTS[opponent_bid]`` to the power of their trumps). ``"uniform"``:
        every consistent world equally likely (the analysis before 0.8.0). Bids always
        use uniform worlds.

    Returns
    -------
    dict
        ``decision`` (``"bid"`` or ``"play"``), ``best``, ``options`` (option or card
        name to ``ev``, ``ev_se``, ``p_make``, ``p_march``, ``p_euchred`` and
        ``caller_tricks``), ``ranked`` (option names by EV), ``margin`` (EV gap
        between the best two options, in standard errors of the best),
        ``n_worlds``, ``world_mode``, ``worlds`` (the world model, ``"bid"`` or
        ``"uniform"``; always ``"uniform"`` for a bid), ``perspective`` and ``notes``.

    Raises
    ------
    ValueError
        If ``worlds`` is unknown, it is not the tracked player's turn, the hand is
        over, or a face-down card's identity is still pending.
    """
    if worlds not in ADVICE_WORLDS:
        raise ValueError(f"worlds must be one of {ADVICE_WORLDS}")
    s = tracker.state
    if s.phase == Phase.DONE:
        raise ValueError("the hand is over")
    if s.to_act != tracker.seat:
        raise ValueError("it is the opponent's turn")
    if tracker.pending_reveals():
        pos = ", ".join(
            f"{'your' if q == tracker.seat else "the opponent's"} stack {i}"
            for q, i in tracker.pending_reveals()
        )
        raise ValueError(
            f"a face-down card turned up ({pos}); ask the player which card it is, "
            "record it with reveal_card, then ask again"
        )
    game = tracker.game
    if seed is None:
        seed = position_seed(tracker)
    if s.phase in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
        ev = evaluate_bid(game, s, pass_mode=pass_mode, n_samples=n_samples, seed=seed,
                          backend=backend)  # fmt: skip
        items = {name: a.metrics for name, a in ev.options.items()}
        decision, result, notes = "bid", ev.result, list(ev.notes)
        world_model = "uniform"
        perspective = (
            "ev is your net points for the hand; for 'pass', p_make/p_march/p_euchred/"
            "caller_tricks describe the dealer as caller"
        )
    else:
        weight = TRUMP_WEIGHTS[opponent_bid(s, tracker.seat)] if worlds == "bid" else None
        rec = recommend_play(game, s, n_samples=n_samples, seed=seed, backend=backend,
                             trump_weight=weight)  # fmt: skip
        world_model = worlds
        items = {name: a.metrics for name, a in rec.cards.items()}
        decision, result, notes = "play", rec.result, list(rec.notes)
        role = "you" if s.caller == tracker.seat else "your opponent"
        perspective = (
            f"ev is your net points for the hand; p_make etc. describe the caller ({role})"
        )
    options = {name: _compact(m) for name, m in items.items()}
    ranked = sorted(options, key=lambda n: -options[n]["ev"])
    margin = None
    if len(ranked) > 1:
        gap = options[ranked[0]]["ev"] - options[ranked[1]]["ev"]
        se = options[ranked[0]]["ev_se"]
        margin = round(gap / se, 2) if se > 0 else None
    return {
        "decision": decision,
        "best": ranked[0],
        "ranked": ranked,
        "margin_in_se": margin,
        "options": options,
        "n_worlds": result.n_worlds,
        "world_mode": result.mode,
        "worlds": world_model,
        "perspective": perspective,
        "notes": notes,
    }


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
    lines = [
        f"{'option':<10}{'EV':>8}{'±SE':>7}{'P(make)':>9}{'P(march)':>10}"
        f"{'P(euchred)':>12}{'tricks':>8}"
    ]
    for name in advice["ranked"]:
        o = advice["options"][name]
        lines.append(
            f"{name:<10}{o['ev']:>8.3f}{o['ev_se']:>7.3f}{o['p_make']:>9.3f}"
            f"{o['p_march']:>10.3f}{o['p_euchred']:>12.3f}{o['caller_tricks']:>8.2f}"
        )
    margin = advice["margin_in_se"]
    close = " (close call)" if margin is not None and margin < 2 else ""
    lines.append(
        f"best: {advice['best']}{close}   ({advice['n_worlds']} worlds, {advice['world_mode']})"
    )
    return "\n".join(lines)
