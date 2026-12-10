"""A look back over a four-handed hand: the player's decisions and a win-chance timeline.

Like the two-handed :func:`~cardsim.analysis.two_handed.review.review_hand`: the hand is
replayed event by event, each of the player's bids, discards and cards is judged by
:func:`~cardsim.analysis.four_handed.advice.advise` on the position as it stood then,
and after every move the chance that the player's side wins the hand is estimated
(double-dummy over worlds from the player's view). "Winning the hand" means scoring
its points: making it as makers, or euchring the makers as defenders.

With ``bidder="cfr"`` (the default) a bid is judged against the trained CFR bidder: its
most likely bid is ``best``, a bid it makes at least :data:`CFR_OK` of the time is
``good`` (it mixes its bids), and the cost of any other bid is the expected points it
gave up against the CFR bid in the sampled worlds.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from cardsim.analysis.four_handed.advice import advise
from cardsim.analysis.seeds import position_seed
from cardsim.games.euchre.four_handed.dd import make_solver
from cardsim.games.euchre.four_handed.game import Phase
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker

__all__ = ["BLUNDER", "CFR_OK", "MISTAKE", "replay", "review_hand", "win_chance"]

BLUNDER = 0.5
"""float: expected points given up from which a decision counts as a blunder."""
MISTAKE = 0.15
"""float: expected points given up from which a decision counts as a mistake."""
CFR_OK = 0.2
"""float: a bid the CFR bidder makes at least this often is graded ``good``."""

WHO = {"you": "You", "partner": "Partner", "left": "Left", "right": "Right"}


def replay(tracker: FourHandedTracker) -> list[FourHandedTracker]:
    """Return the tracker after 0, 1, ..., all of its events.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand.

    Returns
    -------
    list of FourHandedTracker
        ``len(events) + 1`` new trackers; item ``k`` holds the first ``k`` events.
    """
    data = tracker.to_dict()
    events = data["events"]
    return [FourHandedTracker.from_dict({**data, "events": events[:k]})
            for k in range(len(events) + 1)]  # fmt: skip


def win_chance(
    tracker: FourHandedTracker,
    *,
    n_samples: int = 100,
    max_exhaustive: int = 500,
    seed: int | None = None,
) -> float | None:
    """Estimate the chance the player's side wins the hand from this position.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand so far, from the player's seat.
    n_samples : int, default 100
        Worlds to sample (late in the hand, worlds are enumerated instead).
    max_exhaustive : int, default 500
        Largest world count enumerated.
    seed : int, optional
        Random seed; default the position seed.

    Returns
    -------
    float or None
        The chance, 0 to 1 (exactly 0 or 1 once the hand is over); ``None`` before
        play starts.
    """
    s = tracker.state
    game, seat = tracker.game, tracker.seat
    if s.phase == Phase.DONE:
        return float(game.returns(s)[seat] > 0)
    if s.phase != Phase.PLAY:
        return None
    total = game.count_worlds(s, seat)
    if total <= max_exhaustive:
        worlds = game.enumerate_worlds(s, seat)
    else:
        rng = np.random.default_rng(position_seed(tracker) if seed is None else seed)
        worlds = (game.determinize(s, seat, rng) for _ in range(n_samples))
    need = game.config.tricks_to_make
    ours = (s.maker & 1) == (seat & 1)
    made = [make_solver(w).maker_tricks() >= need for w in worlds]
    p = float(np.mean(made))
    return p if ours else 1.0 - p


def _grade(ev_lost: float, close: bool, forced: bool, cfr: dict[str, Any] | None = None,
           move: str = "") -> str:  # fmt: skip
    if forced:
        return "forced"
    if cfr is not None:
        if move == cfr["pick"]:
            return "best"
        if cfr["probs"].get(move, 0.0) >= CFR_OK or ev_lost <= 1e-9:
            return "good"
    if ev_lost <= 1e-9:
        return "best"
    if ev_lost >= BLUNDER:
        return "blunder"
    if ev_lost >= MISTAKE:
        return "mistake"
    return "good" if close else "inaccuracy"


def _move(event: dict[str, Any]) -> str:
    if event["type"] == "bid":
        return event["bid"]
    return event.get("card") or "a card"


def _move_text(who: str, event: dict[str, Any]) -> str:
    if event["type"] == "bid":
        b = event["bid"]
        return f"{who} passed" if b == "pass" else f"{who}: {b}"
    if event["type"] == "discard":
        return f"{who} discarded {event['card']}" if event.get("card") else f"{who} discarded"
    return f"{who} played {event['card']}"


def review_hand(
    tracker: FourHandedTracker,
    *,
    n_samples: int = 200,
    win_samples: int = 100,
    bidder: str = "cfr",
    pass_mode: str | None = None,
    on_decision: Callable[[dict[str, Any], FourHandedTracker, dict[str, Any]], None] | None = None,
    timeline: bool = True,
) -> dict[str, Any]:
    """Review every decision the player made this hand, and their side's win chance.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand (finished or not), from the player's seat.
    n_samples : int, default 200
        Worlds per decision analysis (as for a hint, so the figures match).
    win_samples : int, default 100
        Worlds per win-chance estimate.
    bidder : {"cfr", "heuristic"}, default "cfr"
        Who judges bids (see :func:`~cardsim.analysis.four_handed.advice.advise` and
        the module docstring).
    pass_mode : str, optional
        How bidding goes on after a pass; default ``bidder``.
    on_decision : callable, optional
        Called as ``on_decision(decision, before, analysis)`` for each decision, with
        the tracker just before it and its :func:`advise` output (the coach adds
        reasons to the worst and best moves from these, without analyzing again).
    timeline : bool, default True
        Estimate the win chance after every move (the chart); off, ``timeline`` is
        empty and the review is much faster (batch grading).

    Returns
    -------
    dict
        The same shape as the two-handed review: ``hand_over``, ``result``,
        ``decisions`` (``kind`` is ``"bid"``, ``"discard"`` or ``"play"``),
        ``timeline`` (``who`` is ``"you"``, ``"partner"``, ``"left"``, ``"right"`` or
        ``"deal"``), ``summary`` and ``notes``.

    Raises
    ------
    ValueError
        If the player has made no decision yet.
    """
    seat = tracker.seat
    snaps = replay(tracker)
    events = tracker.to_dict()["events"]
    decisions: list[dict[str, Any]] = []
    by_event: dict[int, int] = {}
    for k, e in enumerate(events):
        before = snaps[k]
        if before.state.to_act != seat:
            continue
        a = advise(before, n_samples=n_samples, bidder=bidder, pass_mode=pass_mode)
        opts = a["options"]
        move = _move(e)
        s = before.state
        forced = len(opts) == 1
        best = opts[a["best"]]
        ev_lost = max(0.0, round(best["ev"] - opts[move]["ev"], 3))
        close = (best["ev"] - opts[move]["ev"]) < 2 * best["ev_se"]
        cfr = a.get("cfr")
        d = {
            "index": len(decisions),
            "kind": a["decision"],
            "trick": sum(s.tricks_won) + 1 if a["decision"] == "play" else None,
            "you_led": a["decision"] == "play" and not s.trick,
            "move": move,
            "best": a["best"],
            "ev_move": opts[move]["ev"],
            "ev_best": best["ev"],
            "ev_lost": ev_lost,
            "close_call": bool(close),
            "forced": forced,
            "grade": _grade(ev_lost, close, forced, cfr, move),
            "win_if_best": round(best["p_win"], 3),
            "win_after": round(opts[move]["p_win"], 3),
            "options": {n: opts[n]["ev"] for n in a["ranked"][:3]},
        }
        if cfr is not None:
            d["cfr_probs"] = cfr["probs"]
        by_event[k] = len(decisions)
        decisions.append(d)
        if on_decision is not None:
            on_decision(d, before, a)
    if not decisions:
        raise ValueError("you have not made a decision yet this hand")

    points: list[dict[str, Any]] = []
    first = by_event.get(0) if timeline else None
    if first is not None:
        points.append({"step": 0, "who": "deal", "move": "", "label": "The deal",
                         "trick": None, "win": decisions[first]["win_if_best"],
                         "decision": None})  # fmt: skip
    for k, e in enumerate(events if timeline else []):
        before = snaps[k]
        who = before.rel(before.state.to_act)
        win = win_chance(snaps[k + 1], n_samples=win_samples)
        if win is None:
            if k in by_event:
                win = decisions[by_event[k]]["win_after"]
            elif k + 1 in by_event:
                win = decisions[by_event[k + 1]]["win_if_best"]
        if win is None:
            continue
        trick = sum(before.state.tricks_won) + 1 if e["type"] == "play" else None
        points.append({"step": k + 1, "who": who, "move": _move(e),
                         "label": _move_text(WHO[who], e), "trick": trick,
                         "win": round(win, 3), "decision": by_event.get(k)})  # fmt: skip

    result = None
    s = tracker.state
    if s.phase == Phase.DONE:
        result = {"you_called": s.maker == seat, "your_side_called": (s.maker & 1) == (seat & 1),
                  "trump": tracker.summary().get("trump"), "alone": s.alone,
                  "maker_tricks": s.tricks_won[s.maker & 1] if s.maker >= 0 else None,
                  "you_won": bool(tracker.game.returns(s)[seat] > 0)}  # fmt: skip
    unforced = [d for d in decisions if not d["forced"]]
    grades = [d["grade"] for d in decisions]
    errors = ("inaccuracy", "mistake", "blunder")
    worst = sorted((d for d in unforced if d["grade"] in errors), key=lambda d: -d["ev_lost"])

    def stake(d: dict[str, Any]) -> float:
        evs = list(d["options"].values())
        return evs[0] - evs[1] if len(evs) > 1 else 0.0

    good = sorted((d for d in unforced if d["grade"] == "best"), key=lambda d: -stake(d))
    summary = {
        "decisions": len(decisions),
        "unforced": len(unforced),
        "best_or_close": sum(g in ("best", "good") for g in grades if g != "forced"),
        "ev_lost_total": round(sum(d["ev_lost"] for d in decisions), 3),
        "grades": {g: grades.count(g) for g in dict.fromkeys(grades)},
        "worst": [d["index"] for d in worst[:3]],
        "best_moves": [d["index"] for d in good[:3] if stake(d) > 0],
    }
    return {
        "hand_over": s.phase == Phase.DONE,
        "result": result,
        "decisions": decisions,
        "timeline": points,
        "summary": summary,
        "notes": [
            "each decision is judged only on what was visible when it was made",
            "ev is your side's expected net points for the hand; ev_lost is what the move "
            "gave up against the best option (0 = best)",
            *(
                [
                    "bids are judged against the trained CFR bidder (best is its most likely "
                    "bid; a bid it makes at least 20% of the time is good); it calls very "
                    "freely in round 2, partly an artifact of training with every hand known"
                ]
                if bidder == "cfr"
                else []
            ),
            "win is the chance your side scores the hand's points, with every seat playing "
            "perfectly from that point (double-dummy over worlds drawn from your view)",
        ],
    }
