"""Logging the hands people play in the web app: one JSON line per hand.

The web games keep a hand only in memory, so it is gone when the session expires. With
a :class:`HandLog` (``cardsim play-web --hand-log``; on in the hosted app) each game
writes one record per match hand when it ends, and one flagged ``"abandoned"`` when a
hand is left unfinished (a new hand or match dealt over it, or the session dropped).
Practice deals from Set up a deal are not logged.

A record holds everything needed to rebuild and re-grade the hand offline (see
:mod:`cardsim.analysis.hand_logs`), and nothing is graded while people play:

* ``tracker``: the human's view (rules, their starting view, every event), the
  tracker's own :meth:`to_dict`. The review (``review_hand``) reads only this, so a
  replayed tracker gives the same grades as the live Review game button.
* ``deal`` and ``actions``: the true deal (every card, face-down ones too) and every
  action taken, to replay the full game (for luck against skill, double-dummy values).
* ``settings``: the bots, the bidder and ``pass_mode`` the review uses, the hint's world
  count.
* ``moves`` (every move the human chose, with the time, including ones later taken
  back), ``undos`` (each undo with the events it discarded), ``hints``, ``reviews``
  (Review game clicks), ``coach`` (questions the player typed) and ``coach_reviews``
  (the coach write-up the page asks for after Review game), each the event index and
  time it was asked for: first choices before an undo are where the mistakes are, and
  help asked for changes what a decision says.
* ``player`` (the invite name, or its salted hash, as for the coach traces), the match
  and hand ids, scores before and after, ``cardsim`` version and git sha, the
  ``environment`` (``production`` hosted, ``development`` locally), timestamps.

Writing must never break the game: errors are logged and the record dropped. Undoing a
finished hand and finishing it again writes the hand again with a higher ``seq``;
readers keep the last record per ``hand_id``.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cardsim
from cardsim.assistant.tracing import hash_player, langfuse_environment
from cardsim.locks import folder_lock

__all__ = ["SCHEMA", "HandLog", "HandRecorder", "git_sha"]

log = logging.getLogger(__name__)

SCHEMA = 2
"""int: Version of the record layout (bump on an incompatible change).

2 (after 0.9.0): ``coach`` holds only typed questions; review write-ups go in
``coach_reviews``. In schema 1 ``coach`` held both (see
:func:`cardsim.analysis.hand_logs.help_events`).
"""

_LISTS = ("moves", "undos", "hints", "reviews", "coach", "coach_reviews")
_HELP_KEYS = {"hint": "hints", "review": "reviews", "coach": "coach",
              "coach_review": "coach_reviews"}  # fmt: skip
_SHA: list[str | None] = []


def git_sha() -> str | None:
    """Return the code's git commit: ``$CARDSIM_GIT_SHA``, else ``git rev-parse HEAD``.

    The Docker image gets the variable from a build argument (the image has no ``.git``).

    Returns
    -------
    str or None
        The commit, or ``None`` if unknown.
    """
    if not _SHA:
        sha = os.environ.get("CARDSIM_GIT_SHA", "").strip() or None
        if sha is None:
            try:
                out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                     timeout=5, cwd=Path(__file__).parent, check=False)  # fmt: skip
                sha = out.stdout.strip() or None if out.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                sha = None
        _SHA.append(sha)
    return _SHA[0]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class HandLog:
    """Append one JSON record per hand to a daily file ``YYYY-MM-DD.jsonl`` (UTC).

    Parameters
    ----------
    folder : str or Path
        Where the files go (hosted: ``/data/hand_logs``, beside ``coach_traces``).
    salt : str, optional
        Salt for player ids (:func:`~cardsim.assistant.tracing.hash_player`); random
        per process by default.
    names : bool, default False
        Write invite names ("Dad") as player ids instead of salted hashes
        (``CARDSIM_TRACE_NAMES=1``, as for the coach traces).
    retention_days : int, optional
        Delete files older than this (checked once a day). Default: keep them all (a
        hand is a few kB, and the player stats want the whole history).
    environment : str, optional
        Written on every record: ``production`` for the hosted app, ``development``
        for local play. Default: :func:`~cardsim.assistant.tracing.langfuse_environment`
        (``$LANGFUSE_TRACING_ENVIRONMENT``, else ``development``), as for coach traces.
    on_write : callable, optional
        Called with no arguments after each record is written (the log shipper's
        :meth:`~cardsim.web.log_shipper.LogShipper.notify`); its errors are logged and
        ignored.
    lock_timeout : float, default 1.0
        Seconds to wait for the folder's ``flock`` (:func:`~cardsim.locks.folder_lock`),
        which ``cardsim data redact`` holds while it rewrites a file. Past it the record
        is written anyway and a warning logged: the game never fails for the lock.
    """

    def __init__(self, folder: str | Path, *, salt: str | None = None, names: bool = False,
                 retention_days: int | None = None, environment: str | None = None,
                 on_write: Any = None, lock_timeout: float = 1.0) -> None:  # fmt: skip
        self.folder = Path(folder)
        self.environment = environment or langfuse_environment()
        self.salt = salt or secrets.token_hex(16)
        self.names = names
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self._pruned = ""
        self.on_write = on_write
        self.lock_timeout = lock_timeout

    def player_id(self, name: str) -> str:
        """Return the id written for a player name (the name itself, or its hash)."""
        return name if self.names else hash_player(name, self.salt)

    def path_for(self, day: str) -> Path:
        """Return the file of a UTC day (``YYYY-MM-DD``)."""
        return self.folder / f"{day}.jsonl"

    def write(self, record: dict[str, Any]) -> bool:
        """Append a record to today's file; never raises.

        Parameters
        ----------
        record : dict
            JSON-serializable record.

        Returns
        -------
        bool
            Whether it was written.
        """
        try:
            line = json.dumps(record, default=str, ensure_ascii=False) + "\n"
            today = datetime.now(UTC).strftime("%Y-%m-%d")
            with self._lock:
                self.folder.mkdir(parents=True, exist_ok=True)
                with folder_lock(self.folder, self.lock_timeout) as held:
                    if not held:
                        log.warning("hand log: %s is locked (data redact running?); "
                                    "writing anyway", self.folder)  # fmt: skip
                    with self.path_for(today).open("a", encoding="utf-8") as f:
                        f.write(line)
                if self._pruned != today:
                    self._pruned = today
                    self.prune()
        except Exception as exc:  # logging must never break a game
            log.warning("hand log: cannot write a record (%s)", exc)
            return False
        if self.on_write is not None:
            try:
                self.on_write()
            except Exception as exc:
                log.warning("hand log: on_write failed (%s)", exc)
        return True

    def prune(self, now: datetime | None = None) -> list[Path]:
        """Delete files older than ``retention_days`` (none if it is unset)."""
        if self.retention_days is None:
            return []
        cutoff = ((now or datetime.now(UTC)) - timedelta(days=self.retention_days)).date()
        gone = []
        for p in self.folder.glob("*.jsonl"):
            try:
                day = datetime.strptime(p.stem, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < cutoff:
                p.unlink(missing_ok=True)
                gone.append(p)
        return gone


class HandRecorder:
    """Mixin for the web games: builds a hand's record as it is played and logs it.

    The game calls :meth:`_log_hand_start` once a match hand is dealt (before any
    move), :meth:`_log_move` for each human move, :meth:`_log_undo` before an undo,
    :meth:`_log_help` for a hint, review, coach question or review write-up and
    :meth:`_log_hand_end` when the hand is over. It provides ``_deal_record(state)``,
    ``_score_view(scores)`` and ``_log_settings()`` for its variant. Without a
    :class:`HandLog` every call is a no-op.
    """

    variant: str
    hand_log: HandLog | None = None
    player: str = "local"
    _rec: dict[str, Any] | None = None
    _match_id: str = ""

    def _init_hand_log(self, hand_log: HandLog | None, variant: str) -> None:
        self.hand_log = hand_log
        self.variant = variant
        self.player = "local"
        self._rec = None
        self._match_id = secrets.token_hex(6)

    def set_player(self, name: str) -> None:
        """Set who is playing (an invite name), for the hand records.

        Parameters
        ----------
        name : str
            The invite name (``"local"`` without invites).
        """
        self.player = name

    # Hooks the variant game provides.
    def _deal_record(self, state: Any) -> dict[str, Any]:
        raise NotImplementedError

    def _score_view(self, scores: list[float]) -> dict[str, float]:
        raise NotImplementedError

    def _log_settings(self) -> dict[str, Any]:
        raise NotImplementedError

    # Calls from the game.
    def _log_hand_start(self) -> None:
        """Start the record of the hand just dealt (``self.state`` before any move)."""
        if self.hand_log is None or self.practice:  # type: ignore[attr-defined]
            self._rec = None
            return
        if self.hand_no == 1:  # type: ignore[attr-defined]
            self._match_id = secrets.token_hex(6)
        self._rec = {
            "hand_id": secrets.token_hex(8),
            "match_id": self._match_id,
            "hand_no": self.hand_no,  # type: ignore[attr-defined]
            "started": _now(),
            "scores_before": self._score_view(list(self.scores)),  # type: ignore[attr-defined]
            "deal": self._deal_record(self.state),  # type: ignore[attr-defined]
            "moves": [],
            "undos": [],
            "hints": [],
            "reviews": [],
            "coach": [],
            "coach_reviews": [],
            "seq": 0,
            "dirty": False,
        }

    def _events(self) -> list[dict[str, Any]]:
        return self.tracker.events  # type: ignore[attr-defined,no-any-return]

    def _log_move(self, move: str) -> None:
        if self._rec is not None:
            self._rec["moves"].append({"at": len(self._events()), "move": move, "t": _now()})
            self._rec["dirty"] = True

    def _log_help(self, kind: str) -> None:
        """Note a ``"hint"``, ``"review"``, ``"coach"`` or ``"coach_review"`` here."""
        if self._rec is not None:
            key = _HELP_KEYS[kind]
            self._rec[key].append({"at": len(self._events()), "t": _now()})
            self._rec["dirty"] = True

    def _log_undo(self, to: int, snap: dict[str, Any]) -> None:
        """Note an undo back to ``snap`` (keeps the events it discards)."""
        if self._rec is not None:
            self._rec["undos"].append({"to": to, "at": len(snap["tracker"].events), "t": _now(),
                                       "events": [dict(e) for e in self._events()]})  # fmt: skip
            self._rec["dirty"] = True

    def _log_hand_end(self, status: str = "finished") -> None:
        """Write the record (``"finished"`` or ``"abandoned"``)."""
        rec = self._rec
        if rec is None or self.hand_log is None:
            return
        rec["seq"] += 1
        rec["dirty"] = False
        state = self.state  # type: ignore[attr-defined]
        record = {
            "schema": SCHEMA,
            "kind": "hand",
            "status": status,
            "variant": self.variant,
            "player": self.hand_log.player_id(self.player),
            "cardsim": cardsim.__version__,
            "git_sha": git_sha(),
            "environment": self.hand_log.environment,
            **{k: v for k, v in rec.items() if k not in _LISTS and k != "dirty"},
            "ended": _now(),
            "seat": self.human,  # type: ignore[attr-defined]
            "settings": self._log_settings(),
            "scores_after": self._score_view(list(self.scores)),  # type: ignore[attr-defined]
            "target": self.game.config.target_score,  # type: ignore[attr-defined]
            "result": self.result,  # type: ignore[attr-defined]
            "match_over": status == "finished" and self.match_over,  # type: ignore[attr-defined]
            "tracker": self.tracker.to_dict(),  # type: ignore[attr-defined]
            "actions": [[int(p), int(a)] for p, a in state.history],
            **{k: list(rec[k]) for k in _LISTS},
        }
        self.hand_log.write(record)

    def _log_leave_hand(self, was_practice: bool, paused: dict[str, Any] | None) -> None:
        """Log the match hand being left as abandoned, unless it is over (then it is logged).

        Parameters
        ----------
        was_practice : bool
            The hand on the table is a practice deal (so the match hand, if any, is the
            ``paused`` snapshot).
        paused : dict, optional
            The match hand a practice deal paused (:meth:`_snapshot` with ``hand_rec``).
        """
        if not was_practice:
            if self._rec is not None:
                self._log_left(self._rec, self._is_done(self.state))  # type: ignore[attr-defined]
            self._rec = None
            return
        rec = paused.get("hand_rec") if paused else None
        if paused is None or rec is None:
            return
        keep = (self.state, self.tracker, self.result, self._rec)  # type: ignore[attr-defined]
        self.state, self.tracker = paused["state"], paused["tracker"]
        self.result, self._rec = paused["result"], rec
        try:
            self._log_left(rec, self._is_done(paused["state"]))
        finally:
            self.state, self.tracker, self.result, self._rec = keep
            paused["hand_rec"] = None

    def _log_left(self, rec: dict[str, Any] | None, done: bool) -> None:
        """Write the record on leaving its hand, if anything is unwritten.

        An unfinished hand is written as abandoned; a finished one again if a review,
        hint or coach question came after it was written.
        """
        if rec is None:
            return
        if not done:
            self._log_hand_end("abandoned")
        elif rec.get("dirty"):
            self._log_hand_end("finished")

    def close_hand_log(self) -> None:
        """Log the hand in progress as abandoned (the session is going away)."""
        self._log_leave_hand(self.practice, getattr(self, "_paused", None))  # type: ignore[attr-defined]

    def _is_done(self, state: Any) -> bool:
        raise NotImplementedError
