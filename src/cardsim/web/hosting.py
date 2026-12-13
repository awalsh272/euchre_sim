"""What the web app needs to be shared over the internet: invites, sessions and limits.

``cardsim play-web`` on its own serves one game to whoever can reach the port, which is
right on your own machine. Hosted for friends it needs three more things, all here:

- :class:`Invites`: who may use the app. Each friend gets a link ``/join/<token>``;
  opening it sets a signed cookie, and every other page and API call then needs that
  cookie. Removing or changing a friend's token revokes their link and their cookie.
  :class:`InviteFile` keeps them in a file the running server re-reads, so invites
  change without a restart.
- :class:`SessionStore`: one :class:`~cardsim.web.two_handed.WebGame` per browser, so friends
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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cardsim.web.two_handed import WebGame

__all__ = ["CoachGuard", "HostConfig", "InviteFile", "Invites", "SessionStore", "new_token"]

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


class InviteFile:
    """Invites kept in a file that the running server re-reads whenever it changes.

    The hosted app keeps its invites here (``$CARDSIM_INVITES_FILE``), so adding or
    revoking a friend takes effect at once, with no restart and no second copy of the
    list anywhere else. :meth:`add`, :meth:`revoke` and :meth:`names` are what
    ``cardsim invite`` uses to edit it; the server only reads it. A missing or empty file
    means nobody is invited yet.

    The file holds ``name=token`` lines (see :meth:`Invites.parse`). Edits replace it
    atomically under a lock, so the server never reads half a file. Run as root (as
    ``fly ssh console`` does) an edit leaves the file owned by root and readable, not
    writable, by the directory's group, which is the app's.

    Parameters
    ----------
    path : str or Path
        The invite file.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._stamp: tuple[int, int, int] | None = None
        self._invites = Invites({})
        self._lock = threading.Lock()
        self.current()

    # ----------------------------------------------------------------- reading
    def _read_stamp(self) -> tuple[int, int, int] | None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    def current(self) -> Invites:
        """Return the invites as the file now has them.

        A file that cannot be read or parsed keeps the last good list (and logs why),
        so a bad edit never locks everyone out or lets anyone in.

        Returns
        -------
        Invites
            The current invites.
        """
        stamp = self._read_stamp()
        with self._lock:
            if stamp != self._stamp:
                try:
                    text = self.path.read_text("utf-8") if stamp is not None else ""
                    self._invites = Invites.parse(text)
                    log.info("invites: %d (%s)", len(self._invites.tokens), self.path)
                except (OSError, ValueError) as exc:
                    log.error("invite file not used, keeping the last good list: %s", exc)
                self._stamp = stamp
            return self._invites

    @property
    def tokens(self) -> dict[str, str]:
        """Friend name -> token, as the file now has them."""
        return self.current().tokens

    def check_token(self, token: str) -> str | None:
        """See :meth:`Invites.check_token`."""
        return self.current().check_token(token)

    def cookie_for(self, name: str) -> str:
        """See :meth:`Invites.cookie_for`."""
        return self.current().cookie_for(name)

    def check_cookie(self, value: str | None) -> str | None:
        """See :meth:`Invites.check_cookie`."""
        return self.current().check_cookie(value)

    # ----------------------------------------------------------------- editing
    def _edit(self, change: Callable[[dict[str, str]], None]) -> dict[str, str]:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_name(self.path.name + ".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            text = self.path.read_text("utf-8") if self.path.exists() else ""
            tokens = dict(Invites.parse(text).tokens)
            change(tokens)
            Invites(tokens)  # validate before writing
            body = "# cardsim invites (name=token): edit with `cardsim invite`\n" + "".join(
                f"{n}={t}\n" for n, t in tokens.items()
            )
            tmp = self.path.with_name(self.path.name + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(body)
            if os.geteuid() == 0:  # root on the host: the app may read, not write
                os.chown(tmp, 0, self.path.parent.stat().st_gid)
                os.chmod(tmp, 0o640)
            os.replace(tmp, self.path)
        return tokens

    def add(self, name: str) -> tuple[str, bool]:
        """Invite ``name``, or return their existing token if they are invited already.

        Parameters
        ----------
        name : str
            Who the invite is for (1-40 of ``A-Z a-z 0-9 _ . -``).

        Returns
        -------
        token : str
            Their token.
        new : bool
            ``False`` if they were already invited (the token is unchanged).

        Raises
        ------
        ValueError
            If the name is malformed or the file cannot be parsed.
        """
        found: dict[str, bool] = {}

        def change(tokens: dict[str, str]) -> None:
            found["new"] = name not in tokens
            tokens.setdefault(name, new_token())

        tokens = self._edit(change)
        return tokens[name], found["new"]

    def revoke(self, name: str) -> bool:
        """Remove ``name``'s invite; their link and cookie stop working at once.

        Parameters
        ----------
        name : str
            Who to remove.

        Returns
        -------
        bool
            ``False`` if they were not invited.
        """
        found: dict[str, bool] = {}

        def change(tokens: dict[str, str]) -> None:
            found["was"] = tokens.pop(name, None) is not None

        self._edit(change)
        return found["was"]

    def names(self) -> list[str]:
        """Return who is invited, in the order they were added."""
        return list(self.current().tokens)


class SessionStore:
    """One game per browser session, created on first use and dropped when idle.

    Parameters
    ----------
    factory : callable
        Builds a new :class:`~cardsim.web.two_handed.WebGame`.
    max_sessions : int, default 50
        Most games kept at once; a new session beyond this drops the least recently
        used one.
    idle_seconds : float, default 7200
        A game unused this long is dropped.
    clock : callable, default time.monotonic
        Time source (tests replace it).
    on_drop : callable, optional
        Called with each game dropped (idle, evicted or at :meth:`close`), outside the
        store's lock; the hand log uses it to record unfinished hands. Errors are logged.
    """

    def __init__(
        self,
        factory: Callable[[], WebGame],
        *,
        max_sessions: int = 50,
        idle_seconds: float = 7200.0,
        clock: Callable[[], float] = time.monotonic,
        on_drop: Callable[[Any], None] | None = None,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.factory = factory
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self.clock = clock
        self.on_drop = on_drop
        self._games: OrderedDict[str, tuple[WebGame, float]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._games)

    def _expire(self, now: float) -> list[Any]:
        gone = []
        while self._games:
            sid, (game, used) = next(iter(self._games.items()))
            if now - used < self.idle_seconds:
                break
            del self._games[sid]
            gone.append(game)
        return gone

    def _dropped(self, games: list[Any]) -> None:
        if self.on_drop is None:
            return
        for g in games:
            try:
                with g.lock:
                    self.on_drop(g)
            except Exception as exc:  # a dropped session must not break the next one
                log.warning("session drop hook failed: %s", exc)

    def close(self) -> None:
        """Drop every session (at shutdown), calling ``on_drop`` on each game."""
        with self._lock:
            games = [g for g, _ in self._games.values()]
            self._games.clear()
        self._dropped(games)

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
            gone = self._expire(now)
            if sid and sid in self._games:
                game = self._games.pop(sid)[0]
                self._games[sid] = (game, now)
                found = True
            else:
                found = False
        self._dropped(gone)
        if found:
            return sid, game  # type: ignore[return-value]
        game = self.factory()  # outside the lock: dealing a hand runs the bot
        sid = secrets.token_urlsafe(24)
        evicted = []
        with self._lock:
            self._games[sid] = (game, now)
            while len(self._games) > self.max_sessions:
                evicted.append(self._games.popitem(last=False)[1][0])
        self._dropped(evicted)
        return sid, game


@dataclass
class HostConfig:
    """Limits and access control for serving the app beyond your own machine.

    Parameters
    ----------
    invites : Invites or InviteFile, optional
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

    invites: Invites | InviteFile | None = None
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
        Questions each friend may type per day. The coach's write-up after Review game
        (``kind="review"``) does not count against it, nor against the per-minute
        limit: the game allows one per Review game click. It still needs the coach on
        and the day's budget open, and its cost counts towards the budget.
    per_friend_per_minute : int, default 4
        Questions each friend may type in any 60 seconds.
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

    def admit(self, who: str, message: str, kind: str = "question") -> str | None:
        """Count a question against the limits, or say why it is refused.

        Parameters
        ----------
        who : str
            The friend asking (their invite name).
        message : str
            The question.
        kind : {"question", "review"}, default "question"
            A review write-up is checked against the switch and the budget only, and
            not counted against the friend's questions.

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
            if kind == "review":
                return None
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
