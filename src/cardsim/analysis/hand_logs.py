"""Reading the web app's hand logs back: rebuild a logged hand and grade it offline.

The web games write one JSON line per hand (:mod:`cardsim.web.hand_log`). This module
reads those files (:func:`load_hands`, keeping the last record of each hand), rebuilds a
hand (:func:`rebuild`: the human's tracker and the true game, replayed and checked
against each other) and reviews it with the variant's ``review_hand``
(:func:`review_record`, with the record's own settings, so the grades match what the
Review game button showed). :func:`lines` lists every line of play the human took,
including the ones they undid, so first choices can be graded as well as final ones.
:func:`help_events` reads the help asked for (hints, Review game clicks, typed coach
questions and the coach's review write-ups) from records of any schema.

Nothing here runs in the web app: grading takes seconds per hand.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from cardsim.variants import get_variant

__all__ = [
    "HELP_LISTS",
    "HandReplay",
    "help_events",
    "iter_records",
    "lines",
    "load_hands",
    "rebuild",
    "review_record",
]

log = logging.getLogger(__name__)

HELP_LISTS = ("hints", "reviews", "coach", "coach_reviews")
"""tuple of str: the help lists of a record, as :func:`help_events` returns them."""

WRITE_UP_WINDOW_S = 120.0
"""float: Schema 1: a coach event this soon after a review, at the same point, is its write-up."""


def _files(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, str | Path):
        paths = [paths]
    out: list[Path] = []
    for p in map(Path, paths):
        out.extend(sorted(p.rglob("*.jsonl")) if p.is_dir() else [p])
    return out


def iter_records(paths: str | Path | Iterable[str | Path]) -> Iterator[dict[str, Any]]:
    """Yield every hand record in the given files or folders (searched recursively).

    Lines that are not JSON, or not hand records, are skipped with a warning.

    Parameters
    ----------
    paths : str, Path or iterable of them
        ``.jsonl`` files or folders of them (for example a copy of ``/data/hand_logs``).

    Yields
    ------
    dict
        A record, as written.
    """
    for f in _files(paths):
        with f.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("%s:%d: not JSON, skipped", f, n)
                    continue
                if isinstance(rec, dict) and rec.get("kind") == "hand":
                    yield rec


def load_hands(
    paths: str | Path | Iterable[str | Path], *, abandoned: bool = True
) -> list[dict[str, Any]]:
    """Return the logged hands, the last record of each, oldest first.

    A hand undone after it ended and finished again is written again with a higher
    ``seq``; only the last one is kept.

    Parameters
    ----------
    paths : str, Path or iterable of them
        Files or folders (see :func:`iter_records`).
    abandoned : bool, default True
        Keep hands left unfinished (``status == "abandoned"``).

    Returns
    -------
    list of dict
        Records sorted by ``started``.
    """
    best: dict[str, dict[str, Any]] = {}
    for rec in iter_records(paths):
        key = rec.get("hand_id")
        if not key:
            continue
        old = best.get(key)
        if old is None or rec.get("seq", 0) >= old.get("seq", 0):
            best[key] = rec
    hands = [r for r in best.values() if abandoned or r.get("status") != "abandoned"]
    return sorted(hands, key=lambda r: (r.get("started", ""), r.get("hand_no", 0)))


@dataclass
class HandReplay:
    """A logged hand rebuilt.

    Attributes
    ----------
    record : dict
        The record.
    tracker : TableTracker or FourHandedTracker
        The human's view, replayed from ``record["tracker"]``.
    state : TwoHandedState or FourHandedState
        The true game state after every logged action.
    """

    record: dict[str, Any]
    tracker: Any
    state: Any

    @property
    def game(self) -> Any:
        """The rules (the tracker's game)."""
        return self.tracker.game


def _tracker(variant: str, data: dict[str, Any], events: list[dict[str, Any]] | None = None) -> Any:
    cls = get_variant(variant).load("tracker")
    return cls.from_dict(data if events is None else {**data, "events": events})


def rebuild(record: dict[str, Any]) -> HandReplay:
    """Rebuild a logged hand: the human's tracker and the true game, checked together.

    Parameters
    ----------
    record : dict
        A hand record.

    Returns
    -------
    HandReplay
        The rebuilt hand.

    Raises
    ------
    ValueError
        If the record does not replay: an illegal action, a seat out of turn, or the
        human's view not matching the true deal.
    """
    variant = record["variant"]
    tracker = _tracker(variant, record["tracker"])
    game = tracker.game
    state = get_variant(variant).load("deal_from_record")(game, record["deal"])
    seat = record["seat"]
    if tracker.state.dealer != state.dealer:
        raise ValueError("the tracker's dealer is not the deal's")
    view, deal = record["tracker"], record["deal"]
    if set(view["hand"]) != set(deal["hands"][seat]):
        raise ValueError("the human's hand in the tracker is not the deal's")
    if "up" in view and (view["up"] != deal["up"][seat] or view["opp_up"] != deal["up"][1 - seat]):
        raise ValueError("the face-up cards in the tracker are not the deal's")
    if "upcard" in view and view["upcard"] != deal["upcard"]:
        raise ValueError("the upcard in the tracker is not the deal's")
    for k, (p, a) in enumerate(record.get("actions", [])):
        if state.to_act != p:
            raise ValueError(f"action {k}: seat {p} is not to act")
        if a not in game.legal_actions(state):
            raise ValueError(f"action {k}: {a} is not legal")
        state = game.apply(state, a)
    if record.get("status") == "finished" and not game.is_terminal(state):
        raise ValueError("a finished hand whose actions do not end it")
    return HandReplay(record, tracker, state)


def review_record(
    record: dict[str, Any],
    *,
    events: list[dict[str, Any]] | None = None,
    n_samples: int | None = None,
    win_samples: int = 100,
    on_decision: Any = None,
    timeline: bool = True,
) -> dict[str, Any]:
    """Review the human's decisions in a logged hand, as the Review game button does.

    Parameters
    ----------
    record : dict
        A hand record.
    events : list of dict, optional
        Review this line of play instead of the final one (see :func:`lines`).
    n_samples : int, optional
        Worlds per decision (default: the record's ``settings.samples``, which the live
        review used, so the grades match it).
    win_samples : int, default 100
        Worlds per win-chance estimate.
    on_decision : callable, optional
        Passed to ``review_hand`` (called with each decision, the tracker before it and
        the analysis).
    timeline : bool, default True
        Also estimate the win chance after every move (off for batch grading).

    Returns
    -------
    dict
        The variant's ``review_hand`` output.

    Raises
    ------
    ValueError
        If the human made no decision in that line.
    """
    variant = record["variant"]
    tracker = _tracker(variant, record["tracker"], events)
    settings = record.get("settings", {})
    kwargs: dict[str, Any] = {
        "n_samples": int(n_samples or settings.get("samples") or 200),
        "win_samples": win_samples,
        "on_decision": on_decision,
        "timeline": timeline,
    }
    if settings.get("pass_mode"):
        kwargs["pass_mode"] = settings["pass_mode"]
    if variant == "four_handed" and settings.get("bidder"):
        kwargs["bidder"] = settings["bidder"]
    return get_variant(variant).load("review")(tracker, **kwargs)  # type: ignore[no-any-return]


def lines(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every line of play the human took in a hand, in the order played.

    Each undo discarded a line (the events up to the undo); the last line is the hand
    as it ended. A position the human reached in several lines was decided first in the
    earliest of them.

    Parameters
    ----------
    record : dict
        A hand record.

    Returns
    -------
    list of dict
        ``{"events": [...], "final": bool, "undone_at": int or None}``, where
        ``undone_at`` is the event index the undo went back to (the human's first
        choice there is ``events[undone_at]``).
    """
    out = [{"events": u["events"], "final": False, "undone_at": u["at"]}
           for u in record.get("undos", [])]  # fmt: skip
    out.append({"events": record["tracker"]["events"], "final": True, "undone_at": None})
    return out


def _seconds(t: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(t)).timestamp()
    except ValueError:
        return None


def help_events(record: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return a record's help lists, ``coach`` holding only typed questions.

    Schema 2 records keep the coach's review write-ups (asked automatically after
    Review game) in ``coach_reviews``. Schema 1 records (0.9.0) logged both in
    ``coach``; there a coach event at the same event index as a review and within
    :data:`WRITE_UP_WINDOW_S` seconds after it is taken as that review's write-up (the
    page sends it as soon as the review is drawn), and only one per review.

    Parameters
    ----------
    record : dict
        A hand record (:mod:`cardsim.web.hand_log`).

    Returns
    -------
    dict
        :data:`HELP_LISTS` to lists of ``{"at", "t"}`` events (empty when missing).
    """
    out = {k: list(record.get(k) or []) for k in HELP_LISTS}
    if int(record.get("schema", 1)) >= 2:
        return out
    pending = [(r.get("at"), _seconds(r.get("t"))) for r in out["reviews"]]
    typed, write_ups = [], []
    for ev in out["coach"]:
        t = _seconds(ev.get("t"))
        hit = next((i for i, (at, rt) in enumerate(pending)
                    if at == ev.get("at") and t is not None and rt is not None
                    and 0 <= t - rt <= WRITE_UP_WINDOW_S), None)  # fmt: skip
        if hit is None:
            typed.append(ev)
        else:
            pending.pop(hit)
            write_ups.append(ev)
    out["coach"], out["coach_reviews"] = typed, write_ups
    return out
