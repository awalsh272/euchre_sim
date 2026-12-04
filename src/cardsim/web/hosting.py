"""What the web app needs to be shared over the internet: invites, sessions and limits.

``cardsim play-web`` on its own serves one game to whoever can reach the port, which is
right on your own machine. Hosted for friends it needs three more things, all here:

- :class:`Invites`: who may use the app. Each friend gets a link ``/join/<token>``;
  opening it sets a signed cookie, and every other page and API call then needs that
  cookie. Removing or changing a friend's token revokes their link and their cookie.
- :class:`SessionStore`: one :class:`~cardsim.web.server.WebGame` per browser, so friends
  do not share a hand, a coach conversation or a lock. Idle games expire and the number
  kept at once is capped, so memory stays bounded.
- :class:`HostConfig`: the limits a public server applies (request size, hint samples,
  concurrent analyses, error detail).
- :class:`CoachGuard`: what the coach may spend: a daily dollar budget for everyone,
  a daily and per-minute message limit per friend, a question length cap and an off
  switch. Spending and counts persist in a small JSON file, so a restart does not reset
  them. (The hard cap is the spend limit on the API key's workspace; this keeps a
  day's use well under it.)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cardsim.web.server import WebGame

__all__ = ["CoachGuard", "HostConfig", "Invites", "SessionStore", "new_token"]

log = logging.getLogger("cardsim.web")

_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


def new_token() -> str:
    """Return a fresh invite token (128 random bits, URL-safe)."""
    return secrets.token_urlsafe(16)


class Invites:
    """The friends who may use the app, each with their own secret token.

    Parameters
    ----------
    tokens : dict
        Friend name -> token. Names are 1-40 characters of ``A-Z a-z 0-9 _ . -``;
        tokens are 16-128 URL-safe characters (see :func:`new_token`).

    Raises
    ------
    ValueError
        If a name or token is malformed, or two friends share a token.
    """

    def __init__(self, tokens: dict[str, str]) -> None:
        for name, token in tokens.items():
            if not _NAME.match(name):
                raise ValueError(f"bad invite name {name!r}: use letters, digits, _ . -")
            if not _TOKEN.match(token):
                raise ValueError(f"bad token for {name!r}: run `cardsim invite NAME` for one")
        if len(set(tokens.values())) != len(tokens):
            raise ValueError("two invites share a token")
        self.tokens = dict(tokens)

    @classmethod
    def parse(cls, text: str) -> Invites:
        """Read invites from ``name=token`` entries separated by commas or new lines.

        Blank lines and lines starting with ``#`` are ignored, so the same format works
        for an environment variable and a file.

        Parameters
        ----------
        text : str
            The entries.

        Returns
        -------
        Invites
            The parsed invites.

        Raises
        ------
        ValueError
            If an entry is not ``name=token``, a name repeats, or see :class:`Invites`.
        """
        tokens: dict[str, str] = {}
        for raw in re.split(r"[,\n]", text):
            entry = raw.strip()
            if not entry or entry.startswith("#"):
                continue
            name, sep, token = entry.partition("=")
            if not sep:
                raise ValueError(f"invite entry {entry.split('=')[0]!r} is not name=token")
            name, token = name.strip(), token.strip()
            if name in tokens:
                raise ValueError(f"invite name {name!r} appears twice")
            tokens[name] = token
        return cls(tokens)

    @classmethod
    def load(cls, path: str | None = None, env: str = "CARDSIM_INVITES") -> Invites | None:
        """Read invites from a file, else from an environment variable.

        Parameters
        ----------
        path : str, optional
            File of entries (see :meth:`parse`).
        env : str, default "CARDSIM_INVITES"
            Environment variable used when ``path`` is not given.

        Returns
        -------
        Invites or None
            ``None`` when neither is set: the app runs open, for local use.

        Raises
        ------
        ValueError
            If the entries are malformed or there are none.
        """
        text = Path(path).read_text("utf-8") if path else os.environ.get(env)
        if text is None:
            return None
        invites = cls.parse(text)
        if not invites.tokens:
            raise ValueError("no invites given; add name=token entries")
        return invites

    def check_token(self, token: str) -> str | None:
        """Return the friend whose invite token this is, or ``None``."""
        found = None
        for name, real in self.tokens.items():  # compare every one, in constant time
            if hmac.compare_digest(real.encode(), token.encode()):
                found = name
        return found

    def _mac(self, name: str) -> str:
        key = self.tokens[name].encode()
        return hmac.new(key, b"cardsim-auth:" + name.encode(), hashlib.sha256).hexdigest()[:32]

    def cookie_for(self, name: str) -> str:
        """Return the auth cookie value for an invited friend."""
        return f"{name}.{self._mac(name)}"

    def check_cookie(self, value: str | None) -> str | None:
        """Return the friend an auth cookie belongs to, or ``None`` if it is not valid.

        The cookie is signed with the friend's own token, so changing or removing the
        token in the invite list invalidates it.
        """
        if not value:
            return None
        name, _, mac = value.rpartition(".")
        if name not in self.tokens:
            return None
        return name if hmac.compare_digest(mac, self._mac(name)) else None


class SessionStore:
    """One game per browser session, created on first use and dropped when idle.

    Parameters
    ----------
    factory : callable
        Builds a new :class:`~cardsim.web.server.WebGame`.
    max_sessions : int, default 50
        Most games kept at once; a new session beyond this drops the least recently
        used one.
    idle_seconds : float, default 7200
        A game unused this long is dropped.
    clock : callable, default time.monotonic
        Time source (tests replace it).
    """

    def __init__(
        self,
        factory: Callable[[], WebGame],
        *,
        max_sessions: int = 50,
        idle_seconds: float = 7200.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.factory = factory
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self.clock = clock
        self._games: OrderedDict[str, tuple[WebGame, float]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._games)

    def _expire(self, now: float) -> None:
        while self._games:
            sid, (_, used) = next(iter(self._games.items()))
            if now - used < self.idle_seconds:
                break
            del self._games[sid]

    def get(self, sid: str | None) -> tuple[str, WebGame]:
        """Return this session's game, starting a new session if it has none.

        Parameters
        ----------
        sid : str, optional
            The session id from the browser's cookie.

        Returns
        -------
        tuple of (str, WebGame)
            The session id (new if the given one was unknown or expired) and its game.
        """
        now = self.clock()
        with self._lock:
            self._expire(now)
            if sid and sid in self._games:
                game = self._games.pop(sid)[0]
                self._games[sid] = (game, now)
                return sid, game
        game = self.factory()  # outside the lock: dealing a hand runs the bot
        sid = secrets.token_urlsafe(24)
        with self._lock:
            self._games[sid] = (game, now)
            while len(self._games) > self.max_sessions:
                self._games.popitem(last=False)
        return sid, game


@dataclass
class HostConfig:
    """Limits and access control for serving the app beyond your own machine.

    Parameters
    ----------
    invites : Invites, optional
        Who may use the app. ``None`` leaves it open (local use only).
    max_body : int, default 16384
        Largest request body accepted, in bytes.
    max_hint_samples : int, default 300
        Most worlds one hint may sample.
    compute_slots : int, default 2
        Most hints and bot moves computed at once across all sessions; more wait.
    compute_wait : float, default 30
        Seconds a request waits for a slot before the server answers "busy".
    detailed_errors : bool, default False
        Send exception details to the page (otherwise they only go to the log).
    coach : CoachGuard, optional
        Limits on the coach; ``None`` leaves it unlimited (local use).
    """

    invites: Invites | None = None
    max_body: int = 16384
    max_hint_samples: int = 300
    compute_slots: int = 2
    compute_wait: float = 30.0
    detailed_errors: bool = False
    coach: CoachGuard | None = None
    slots: threading.BoundedSemaphore = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.slots = threading.BoundedSemaphore(self.compute_slots)


class CoachGuard:
    """Limits on the coach for a shared server: budget, per-friend quotas, length.

    Parameters
    ----------
    daily_budget : float, default 0.30
        US dollars the coach may spend per day (UTC) across all friends: at most about
        $9.30 a month, under a $10 monthly limit on the API key's workspace. Checked
        before each question, so the last question of a day can overshoot by one answer.
    per_friend_daily : int, default 30
        Questions each friend may ask per day.
    per_friend_per_minute : int, default 4
        Questions each friend may ask in any 60 seconds.
    max_chars : int, default 1000
        Longest question accepted.
    enabled : bool, default True
        ``False`` turns the coach off for everyone (the game keeps working).
    state_path : str, optional
        JSON file keeping today's spending and counts across restarts; ``None`` keeps
        them in memory only.
    clock : callable, default time.time
        Time source (tests replace it).
    """

    def __init__(
        self,
        *,
        daily_budget: float = 0.30,
        per_friend_daily: int = 30,
        per_friend_per_minute: int = 4,
        max_chars: int = 1000,
        enabled: bool = True,
        state_path: str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.daily_budget = daily_budget
        self.per_friend_daily = per_friend_daily
        self.per_friend_per_minute = per_friend_per_minute
        self.max_chars = max_chars
        self.enabled = enabled
        self.state_path = Path(state_path) if state_path else None
        self.clock = clock
        self._lock = threading.Lock()
        self._recent: dict[str, list[float]] = {}
        self.day, self.spent, self.asked = self._today(), 0.0, {}
        self._load()

    def _today(self) -> str:
        return dt.datetime.fromtimestamp(self.clock(), dt.UTC).date().isoformat()

    def _load(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text("utf-8"))
        except (OSError, ValueError):
            log.warning("could not read %s; starting the day's coach counts at zero",
                        self.state_path)  # fmt: skip
            return
        if data.get("day") == self.day:
            self.spent = float(data.get("spent", 0.0))
            self.asked = {str(k): int(v) for k, v in data.get("asked", {}).items()}

    def _save(self) -> None:
        if self.state_path is None:
            return
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"day": self.day, "spent": round(self.spent, 6),
                                   "asked": self.asked}), "utf-8")  # fmt: skip
        tmp.replace(self.state_path)

    def _roll(self) -> None:
        today = self._today()
        if today != self.day:
            self.day, self.spent, self.asked = today, 0.0, {}

    def admit(self, who: str, message: str) -> str | None:
        """Count a question against the limits, or say why it is refused.

        Parameters
        ----------
        who : str
            The friend asking (their invite name).
        message : str
            The question.

        Returns
        -------
        str or None
            ``None`` if the question may go to the model (it is then counted), else a
            message for the player.
        """
        if not self.enabled:
            return "The coach is switched off right now."
        if len(message) > self.max_chars:
            return f"That question is too long; keep it under {self.max_chars} characters."
        now = self.clock()
        with self._lock:
            self._roll()
            if self.spent >= self.daily_budget:
                return "The coach is resting until tomorrow (today's budget is used up)."
            if self.asked.get(who, 0) >= self.per_friend_daily:
                return f"You've asked the coach {self.per_friend_daily} questions today; " \
                       "it'll be back tomorrow."  # fmt: skip
            recent = [t for t in self._recent.get(who, []) if now - t < 60]
            if len(recent) >= self.per_friend_per_minute:
                return "Slow down a little: wait a minute before the next question."
            self._recent[who] = [*recent, now]
            self.asked[who] = self.asked.get(who, 0) + 1
            self._save()
        return None

    def charge(self, who: str, cost: float) -> None:
        """Add a question's cost (US dollars) to today's spending."""
        with self._lock:
            self._roll()
            self.spent += cost
            self._save()
            spent = self.spent
        log.info("coach: %s spent $%.5f (today $%.4f of $%.2f)", who, cost, spent,
                 self.daily_budget)  # fmt: skip

    def status(self, who: str) -> dict[str, object]:
        """Return what the page shows: whether the coach is on and questions left today."""
        with self._lock:
            self._roll()
            left = max(0, self.per_friend_daily - self.asked.get(who, 0))
            open_ = self.enabled and self.spent < self.daily_budget
        return {"enabled": open_, "left_today": left if open_ else 0}
