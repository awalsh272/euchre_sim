"""A look back over a whole hand: every decision of the player's, and a win-chance timeline.

:func:`review_hand` replays a tracked hand event by event. At each of the player's own
decisions it runs :func:`~cardsim.analysis.two_handed.advice.advise` on the position as it stood
then (so, like the coach's ``review_bid`` and ``review_play``, it judges only on what
was visible), and after every move it estimates the player's chance of winning the
hand (:func:`win_chance`). The web game draws the timeline as a chart and the coach's
``review_hand`` tool reads the decisions.

"Winning the hand" means scoring its points: making the call as caller, or euchring
the caller as defender.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from cardsim.analysis.two_handed.advice import advise, position_seed
from cardsim.games.euchre.two_handed.dd import make_solver
from cardsim.games.euchre.two_handed.game import Phase
from cardsim.games.euchre.two_handed.tracker import TableTracker

__all__ = ["replay", "review_hand", "win_chance"]

BLUNDER = 0.5
"""float: expected points given up from which a decision counts as a blunder."""
MISTAKE = 0.15
"""float: expected points given up from which a decision counts as a mistake (below it,
an inaccuracy if any points are given up beyond the analysis's noise)."""


def replay(tracker: TableTracker) -> list[TableTracker]:
    """Return the tracker after 0, 1, ..., all of its events.

    Parameters
    ----------
    tracker : TableTracker
        The hand.

    Returns
    -------
    list of TableTracker
        ``len(events) + 1`` new trackers; item ``k`` holds the first ``k`` events.
    """
    data = tracker.to_dict()
    events = data["events"]
    return [TableTracker.from_dict({**data, "events": events[:k]}) for k in range(len(events) + 1)]


def _you_score(tracker: TableTracker, caller: int, made: float) -> float:
    return made if caller == tracker.seat else 1.0 - made


def win_chance(
    tracker: TableTracker,
    *,
    n_samples: int = 100,
    max_exhaustive: int = 500,
    seed: int | None = None,
) -> float | None:
    """Estimate the player's chance of winning the hand from this position.

    Worlds are drawn from the player's view (as for a hint) and each is solved
    double-dummy, so both sides are assumed to play perfectly from here on.

    Parameters
    ----------
    tracker : TableTracker
        The hand so far, from the player's seat.
    n_samples : int, default 100
        Worlds to sample (late in the hand, worlds are enumerated instead).
    max_exhaustive : int, default 500
        Largest world count enumerated.
    seed : int, optional
        Random seed. Default: :func:`~cardsim.analysis.two_handed.advice.position_seed`.

    Returns
    -------
    float or None
        The chance, 0 to 1 (exactly 0 or 1 once the hand is over); ``None`` during the
        bidding or while a turned-up card has not been given.
    """
    s = tracker.state
    if s.phase == Phase.DONE:
        cfg = tracker.game.config
        return _you_score(tracker, s.caller, float(s.tricks_won[s.caller] >= cfg.tricks_to_make))
    if s.phase != Phase.PLAY or tracker.pending_reveals():
        return None
    game, seat = tracker.game, tracker.seat
    need = game.config.tricks_to_make
    total = game.count_worlds(s, seat)
    if total <= max_exhaustive:
        worlds = game.enumerate_worlds(s, seat)
    else:
        rng = np.random.default_rng(position_seed(tracker) if seed is None else seed)
        worlds = (game.determinize(s, seat, rng) for _ in range(n_samples))
    made = [make_solver(w).caller_tricks() >= need for w in worlds]
    return _you_score(tracker, s.caller, float(np.mean(made)))


def _option_win(tracker: TableTracker, decision: str, option: str, o: dict[str, float]) -> float:
    """Return the player's chance of winning the hand after ``option`` (from advise)."""
    s = tracker.state
    caller = (s.to_act if option != "pass" else s.dealer) if decision == "bid" else s.caller
    return _you_score(tracker, caller, o["p_make"])


def _grade(ev_lost: float, close: bool, forced: bool) -> str:
    if forced:
        return "forced"
    if ev_lost <= 1e-9:
        return "best"
    if ev_lost >= BLUNDER:
        return "blunder"
    if ev_lost >= MISTAKE:
        return "mistake"
    return "good" if close else "inaccuracy"


def _move_text(who: str, event: dict[str, Any]) -> str:
    if event["type"] == "bid":
        return f"{who} passed" if event["bid"] == "pass" else f"{who} called {event['bid']}"
    return f"{who} played {event['card']}"


def review_hand(
    tracker: TableTracker,
    *,
    n_samples: int = 200,
    pass_mode: str = "heuristic",
    win_samples: int = 100,
    on_decision: Callable[[dict[str, Any], TableTracker, dict[str, Any]], None] | None = None,
    timeline: bool = True,
) -> dict[str, Any]:
    """Review every decision the player made this hand, and their win chance over time.

    Parameters
    ----------
    tracker : TableTracker
        The hand (finished or not), from the player's seat.
    n_samples : int, default 200
        Worlds per decision analysis (as for a hint, so the figures match).
    pass_mode : str, default "heuristic"
        Dealer model for valuing a pass.
    win_samples : int, default 100
        Worlds per win-chance estimate.
    on_decision : callable, optional
        Called as ``on_decision(decision, before, analysis)`` for each decision, with
        the tracker just before it and its full :func:`advise` result (the coach adds
        plain-words reasons from them).
    timeline : bool, default True
        Estimate the win chance after every move (the chart); off, ``timeline`` is
        empty and the review is much faster (batch grading).

    Returns
    -------
    dict
        ``hand_over``, ``result`` (once over: ``you_called``, ``trump``,
        ``caller_tricks``, ``you_won``), ``decisions`` (one per decision of the
        player's, in order: ``index``, ``kind`` (``"bid"`` or ``"play"``), ``trick``
        (plays), ``you_led``, ``move``, ``best``, ``ev_move``, ``ev_best``, ``ev_lost``,
        ``close_call``, ``forced``, ``grade``, ``win_if_best`` and ``win_after`` (from
        the analysis: the win chance after the best option and after the player's),
        ``options`` (up to 3 best options' ``ev``)), ``timeline`` (one point per move
        once a chance can be estimated: ``step``, ``who`` (``"you"``, ``"bot"`` or
        ``"deal"``), ``move``, ``label``, ``trick``, ``win`` and ``decision`` (the
        index into ``decisions`` for the player's moves)), ``summary`` (``decisions``,
        ``unforced``, ``best_or_close``, ``ev_lost_total``, grade counts, ``worst``
        (inaccuracies, mistakes and blunders, worst first) and ``best_moves`` (right
        choices where the next best option was furthest behind) as decision indices) and
        ``notes``.

    Raises
    ------
    ValueError
        If the player has made no decision yet.
    """
    seat = tracker.seat
    snaps = replay(tracker)
    events = tracker.to_dict()["events"]

    # Decisions: the player's own bids and plays, analyzed as the hand stood then.
    decisions: list[dict[str, Any]] = []
    by_event: dict[int, int] = {}
    for k, e in enumerate(events):
        before = snaps[k]
        if e["type"] == "reveal" or before.state.to_act != seat:
            continue
        a = advise(before, n_samples=n_samples, pass_mode=pass_mode)
        opts = a["options"]
        move = e["bid"] if e["type"] == "bid" else e["card"]
        s = before.state
        forced = len(opts) == 1
        ev_lost = max(0.0, round(opts[a["best"]]["ev"] - opts[move]["ev"], 3))
        close = (opts[a["best"]]["ev"] - opts[move]["ev"]) < 2 * opts[a["best"]]["ev_se"]
        d = {
            "index": len(decisions),
            "kind": a["decision"],
            "trick": sum(s.tricks_won) + 1 if a["decision"] == "play" else None,
            "you_led": a["decision"] == "play" and not s.trick,
            "move": move,
            "best": a["best"],
            "ev_move": opts[move]["ev"],
            "ev_best": opts[a["best"]]["ev"],
            "ev_lost": ev_lost,
            "close_call": bool(close),
            "forced": forced,
            "grade": _grade(ev_lost, close, forced),
            "win_if_best": round(_option_win(before, a["decision"], a["best"], opts[a["best"]]), 3),
            "win_after": round(_option_win(before, a["decision"], move, opts[move]), 3),
            "options": {n: opts[n]["ev"] for n in a["ranked"][:3]},
        }
        by_event[k] = len(decisions)
        decisions.append(d)
        if on_decision is not None:
            on_decision(d, before, a)
    if not decisions:
        raise ValueError("you have not made a decision yet this hand")

    # Timeline: the chance after each move, skipping reveal events (a play that turns up
    # a card is valued once the card is known).
    points: list[dict[str, Any]] = []

    def point(step: int, who: str, move: str, label: str, trick: int | None,
              win: float | None, decision: int | None) -> None:  # fmt: skip
        if win is not None:
            points.append({"step": step, "who": who, "move": move, "label": label,
                             "trick": trick, "win": round(win, 3),
                             "decision": decision})  # fmt: skip

    first = by_event.get(0) if timeline else None
    if first is not None:  # the player bids first: their best option is the deal's value
        point(0, "deal", "", "The deal", None, decisions[first]["win_if_best"], None)
    step = 0
    for k, e in enumerate(events if timeline else []):
        if e["type"] == "reveal":
            continue
        after = k + 1
        while after < len(events) and events[after]["type"] == "reveal":
            after += 1
        t_after = snaps[after]
        mine = k in by_event
        who = "you" if mine else "bot"
        before = snaps[k].state
        trick = sum(before.tricks_won) + 1 if e["type"] == "play" else None
        win = win_chance(t_after, n_samples=win_samples)
        if win is None and t_after.state.phase in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
            if mine:  # the player passed: the analysis valued the dealer's choice
                win = decisions[by_event[k]]["win_after"]
            elif after in by_event:  # the bot passed: the player's best option next
                win = decisions[by_event[after]]["win_if_best"]
        step += 1
        move = e["bid"] if e["type"] == "bid" else e["card"]
        point(step, who, move, _move_text("You" if mine else "Bot", e), trick, win,
              by_event.get(k))  # fmt: skip

    result = None
    s = tracker.state
    if s.phase == Phase.DONE:
        result = {
            "you_called": s.caller == seat,
            "trump": tracker.summary().get("trump"),
            "caller_tricks": s.tricks_won[s.caller],
            "you_won": bool(win_chance(tracker) == 1.0),
        }
    unforced = [d for d in decisions if not d["forced"]]
    grades = [d["grade"] for d in decisions]
    errors = ("inaccuracy", "mistake", "blunder")  # "good" is within the analysis's noise
    worst = sorted((d for d in unforced if d["grade"] in errors), key=lambda d: -d["ev_lost"])

    # Best moves: right choices that mattered most (the most given up by the next best).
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
            "ev is expected net points for the hand; ev_lost is what the move gave up "
            "against the best option (0 = best)",
            "win is the chance of scoring the hand's points, with both sides playing "
            "perfectly from that point (double-dummy over worlds drawn from your view)",
        ],
    }
