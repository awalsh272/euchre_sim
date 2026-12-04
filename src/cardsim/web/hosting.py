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
"""

from __future__ import annotations

import hashlib
import hmac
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

__all__ = ["HostConfig", "Invites", "SessionStore", "new_token"]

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
    """

    invites: Invites | None = None
    max_body: int = 16384
    max_hint_samples: int = 300
    compute_slots: int = 2
    compute_wait: float = 30.0
    detailed_errors: bool = False
    slots: threading.BoundedSemaphore = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.slots = threading.BoundedSemaphore(self.compute_slots)
