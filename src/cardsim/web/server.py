"""Local web game: play euchre against bots, with hints, reviews and the coach.

:class:`~cardsim.web.two_handed.WebGame` (two-handed) or
:class:`~cardsim.web.four_handed.FourHandedWebGame` holds a match, and
:class:`~cardsim.web.variants.VariantGames` holds one of each, switched from the page's
variant menu. :func:`serve` exposes them over a small JSON API and serves the
single-page UI:

====================  ======  ==============================================
path                  method  body / result
====================  ======  ==============================================
``/``, ``/setup``     GET     the game page (play, or set up a practice deal)
``/dashboard``        GET     the study dashboard, built from ``results_dir``; ``?variant=``
                              picks the variant (default: the session's current one)
``/faq``              GET     questions and answers: rules, the app, terms, method;
                              ``?variant=`` (else the session's current variant) picks
                              the game whose answers show first
``/api/state``        GET     :meth:`WebGame.view` (with ``variant`` and ``variants``
                              when the game is a :class:`VariantGames`)
``/api/new``          POST    start the next hand (``{"reset": true}``: new match;
                              ``{"setup": {...}}``: a practice deal, see
                              :meth:`WebGame.new_hand`)
``/api/act``          POST    ``{"move": "pass" | "hearts" | "JH" ...}``
``/api/undo``         POST    ``{"to": i}`` (optional): take back your moves in
                              this hand, see :meth:`WebGame.undo`
``/api/bot``          POST    ``{"bot": "pimc" | "rules" | "heuristic"}``: change the
                              opponent (four-handed: the three bots)
``/api/variant``      POST    ``{"variant": "two_handed" | "four_handed"}``: switch to
                              that variant's match (each keeps its own hand and
                              score) -> ``{"state"}``
``/api/hint``         POST    ``{"samples": n}`` -> ``advise`` (the hand's analysis)
``/api/chat``         POST    ``{"message": text, "kind": "question", "effort": "low",
                              "samples": n}`` (all but message optional; ``kind``
                              ``"review"`` is the write-up after Review game, logged
                              and traced apart from typed questions and not counted
                              against a friend's questions) -> ``{"reply", "tools"}``
``/api/chat/clear``   POST    forget the coach conversation (the hand is kept)
                              -> ``{"state"}``
``/api/review``       POST    ``{"samples": n}`` -> ``{"review"}``: every decision of
                              yours this hand graded, and your chance of winning
                              the hand after each move (see :meth:`WebGame.review`)
``/join/<token>``     GET     open an invite link: sets the sign-in cookie
``/healthz``          GET     ``ok`` (for a host's health check; never gated)
``/healthz?deep=1``   GET     ``{"status", "version", "shipper"}``: the hand-log
                              shipper's state (no error messages or names); 503
                              when it is in error or disabled; never gated
====================  ======  ==============================================

The model key, if any, stays in the server process; the page never sees it.

Served on your own machine the app is open and every visitor shares one game. To share
it, pass a :class:`~cardsim.web.hosting.SessionStore` (one game per browser) and a
:class:`~cardsim.web.hosting.HostConfig` with :class:`~cardsim.web.hosting.Invites`:
then only invited friends get in, and request size, hint samples and concurrent
analyses are capped.
"""

from __future__ import annotations

import html
import json
import logging
import re
import secrets
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from cardsim import __version__
from cardsim.analysis.dashboard import dashboard_data, render_html
from cardsim.variants import DEFAULT_VARIANT, VARIANTS
from cardsim.web.coach import CHAT_KINDS
from cardsim.web.hosting import HostConfig, SessionStore
from cardsim.web.two_handed import WebGame, warm_up
from cardsim.web.variants import VariantGames

__all__ = ["VariantGames", "WebGame", "make_server", "serve", "warm_up"]


# --------------------------------------------------------------------- HTTP
NAV = """<nav class="appnav">
<style>
.appnav { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; padding: 6px 20px;
  background: #1d232a;
  font: 14px system-ui, -apple-system, "Segoe UI", sans-serif; }
.appnav b { color: #fff; margin-right: 14px; font-weight: 650; }
.appnav a { color: #cbd5e0; text-decoration: none; padding: 5px 11px; border-radius: 7px;
  white-space: nowrap; }
.appnav a:hover { color: #fff; background: rgba(255,255,255,.08); }
.appnav a.active { color: #fff; background: rgba(255,255,255,.16); }
</style>
<b>cardsim</b>
<a href="/" data-spa>Play</a>
<a href="/setup" data-spa>Set up a deal</a>
<a href="/dashboard">Dashboard</a>
<a href="/faq">FAQ</a>
</nav>"""


def nav_with_players(nav: str = NAV) -> str:
    """Return the nav bar with a Players link (before FAQ), for servers that show it."""
    return nav.replace('<a href="/faq">', '<a href="/players">Players</a>\n<a href="/faq">')


def _page(nav: str = NAV) -> bytes:
    page = resources.files("cardsim.web").joinpath("static/index.html").read_text("utf-8")
    return page.replace("<!--NAV-->", nav).encode()


def _plain_nav(active: str, nav: str = NAV) -> str:
    """Return the nav bar for a page outside the game's router, with ``active`` marked."""
    nav = nav.replace(f'href="{active}"', f'href="{active}" class="active"')
    return nav.replace(" data-spa", "")  # plain links: this page has no router


def _faq_page(nav: str = NAV, variant: str = DEFAULT_VARIANT) -> bytes:
    """Return the FAQ page, opening on ``variant``'s answers unless the URL asks otherwise.

    The page's script picks the game to show from ``?variant=``, then the game of the
    question a ``#anchor`` points at, then ``data-variant`` on ``<body>`` (set here).
    """
    page = resources.files("cardsim.web").joinpath("static/faq.html").read_text("utf-8")
    page = page.replace("<body ", f'<body data-variant="{html.escape(variant)}" ', 1)
    return page.replace("<!--NAV-->", _plain_nav("/faq", nav)).encode()


class _Players:
    """The Player stats page from ``players.json`` (``cardsim players``), re-read on change."""

    def __init__(self, folder: str, nav: str) -> None:
        self.path = Path(folder) / "players.json"
        self.nav = _plain_nav("/players", nav)
        self.key: tuple[int, int] | None = None
        self.html = b""
        self.lock = threading.Lock()

    def page(self) -> bytes:
        from cardsim.analysis.players_page import render_players_html

        with self.lock:
            try:
                st = self.path.stat()
            except OSError:
                msg = ("<main style='padding:16px;font-family:system-ui'><h1>Player stats</h1>"
                       f"<p>No player stats yet. Build them from hand logs with "
                       f"<code>cardsim players LOGS --out {html.escape(str(self.path.parent))}"
                       "</code>.</p></main>")  # fmt: skip
                return (self.nav + msg).encode()
            key = (st.st_mtime_ns, st.st_size)
            if key != self.key:
                data = json.loads(self.path.read_text())
                self.html, self.key = render_players_html(data, nav=self.nav).encode(), key
            return self.html


def dashboard_variants() -> list[str]:
    """Return the variants that have a dashboard page, in menu order.

    Returns
    -------
    list of str
        Two-handed euchre (the shared page's own data) and every variant with a
        ``dashboard_data`` part.
    """
    return [n for n, v in VARIANTS.items() if n == DEFAULT_VARIANT or "dashboard_data" in v.parts]


def _dashboard_nav(variant: str, nav: str = NAV) -> str:
    """Return the nav bar for a dashboard page, with links to each variant's page."""
    links = "".join(
        f'<a href="/dashboard?variant={n}"{' class="active"' if n == variant else ""}>'
        f"{html.escape(VARIANTS[n].label)}</a>"
        for n in dashboard_variants()
    )
    return (
        _plain_nav("/dashboard", nav)
        .replace('href="/faq"', f'href="/faq?variant={variant}"')
        .replace("</nav>", f'<span style="color:#718096;margin:0 4px">|</span>{links}</nav>')
    )


class _Dashboard:
    """One variant's dashboard page, rebuilt only when the set of finished runs changes.

    The page is also saved in ``results_dir/.dashboard-cache/`` (two-handed) or
    ``.dashboard-cache-<variant>/`` with the key it was built for, so a restarted server
    (a hosted machine that stopped when idle) serves it at once instead of fitting the
    player guides again. A folder that cannot be written just means no cache.
    """

    CACHE = ".dashboard-cache"

    def __init__(self, results_dir: str, variant: str = DEFAULT_VARIANT, nav: str = NAV) -> None:
        self.results_dir = Path(results_dir)
        self.variant = variant
        self.nav = nav
        if variant != DEFAULT_VARIANT:
            self.CACHE = f"{_Dashboard.CACHE}-{variant}"
        self.key: list | None = None
        self.html = b""
        self.lock = threading.Lock()

    def _key(self) -> list:
        files = sorted(self.results_dir.glob("*/manifest.json"))
        runs = [[str(f.relative_to(self.results_dir)), f.stat().st_mtime_ns] for f in files]
        return [__version__, runs]

    def _load_cache(self, key: list) -> bytes | None:
        d = self.results_dir / self.CACHE
        try:
            if json.loads((d / "key.json").read_text()) == key:
                return (d / "page.html").read_bytes()
        except (OSError, ValueError):
            pass
        return None

    def _save_cache(self, key: list, html: bytes) -> None:
        d = self.results_dir / self.CACHE
        try:
            d.mkdir(exist_ok=True)
            tmp = d / "page.html.tmp"
            tmp.write_bytes(html)
            tmp.replace(d / "page.html")
            (d / "key.json").write_text(json.dumps(key))
        except OSError as exc:
            log.warning("dashboard cache not saved: %s", exc)

    def page(self) -> bytes:
        with self.lock:
            key = self._key()
            if key != self.key:
                html = self._load_cache(key)
                if html is None:
                    nav = _dashboard_nav(self.variant, self.nav)
                    data = dashboard_data(self.results_dir, variant=self.variant)
                    html = render_html(data, nav=nav).encode()
                    if key[1]:  # no runs: nothing worth saving (the folder may not exist)
                        self._save_cache(key, html)
                self.html, self.key = html, key
            return self.html


GATE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Euchre</title>
<style>body { font: 17px system-ui, -apple-system, "Segoe UI", sans-serif; background: #1d232a;
color: #e2e8f0; display: grid; place-items: center; min-height: 90vh; margin: 0; }
main { max-width: 26em; padding: 24px; text-align: center; } h1 { font-weight: 650; }</style>
</head><body><main><h1>Euchre</h1>
<p>__MSG__</p></main></body></html>"""

GATE_NO_COOKIE = ("This game is invite-only. Open the invite link you were sent; "
                  "if it stopped working, ask for a new one.")  # fmt: skip
GATE_BAD_LINK = "That invite link is not valid any more. Ask whoever sent it for a new one."

AUTH_COOKIE = "cardsim_auth"
SESSION_COOKIE = "cardsim_sid"
AUTH_DAYS = 90
HTML_PATHS = ("/", "/index.html", "/setup", "/dashboard", "/faq", "/players")
COMPUTE_PATHS = ("/api/new", "/api/act", "/api/undo", "/api/bot", "/api/variant", "/api/hint",
                 "/api/review")  # fmt: skip
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "::1")

log = logging.getLogger("cardsim.web")


def _csp(nonce: str) -> str:
    return (f"default-src 'self'; script-src 'nonce-{nonce}'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'")  # fmt: skip


def _with_nonce(page: bytes, nonce: str) -> bytes:
    return re.sub(rb"<script(?=[\s>])", b'<script nonce="' + nonce.encode() + b'"', page)


def make_server(
    game: WebGame | VariantGames | SessionStore,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    hosting: HostConfig | None = None,
    results_dir: str | None = None,
    players_dir: str | None = None,
    health: Callable[[], dict[str, Any]] | None = None,
) -> ThreadingHTTPServer:
    """Build (but do not start) the HTTP server.

    Parameters
    ----------
    game : WebGame, VariantGames or SessionStore
        One game (or one game per variant) shared by every visitor (local use), or a
        :class:`~cardsim.web.hosting.SessionStore` giving each browser its own.
    host : str, default "127.0.0.1"
        Interface (local only by default).
    port : int, default 8765
        Port (0 picks a free one).
    hosting : HostConfig, optional
        Access control and limits (see :class:`~cardsim.web.hosting.HostConfig`).
        Default: open, with the generous limits of local use.
    results_dir : str, optional
        Study results for the dashboard (default: the game's, or ``"results"``).
    players_dir : str, optional
        Serve the Player stats page (``/players``, linked in the nav) from
        ``players.json`` in this folder (``cardsim players --out``). Default: no page.
    health : callable, optional
        Returns the hand-log shipper's public state for ``/healthz?deep=1`` (see
        :meth:`~cardsim.web.log_shipper.LogShipper.status`). Default: ``{"state": "off"}``.

    Returns
    -------
    http.server.ThreadingHTTPServer
        Server; call ``serve_forever()``.
    """
    if hosting is None:
        hosting = HostConfig(max_hint_samples=2000, compute_slots=64, detailed_errors=True)
    if isinstance(game, SessionStore):
        get_game = game.get
        results_dir = results_dir or "results"
    else:
        single = game

        def get_game(sid: str | None) -> tuple[str | None, Any]:
            return sid, single

        results_dir = results_dir or game.results_dir
    nav = NAV if players_dir is None else nav_with_players()
    dashboards = {n: _Dashboard(results_dir, n, nav) for n in dashboard_variants()}
    players = _Players(players_dir, nav) if players_dir is not None else None
    invites = hosting.invites
    guard = hosting.coach

    class Handler(BaseHTTPRequestHandler):
        timeout = 60  # seconds a client may stall mid-request

        def log_message(self, *args: Any) -> None:  # keep the console quiet
            pass

        # -------------------------------------------------------- responses
        def _local(self) -> bool:
            m = re.match(r"^(\[[^\]]*\]|[^:]*)", self.headers.get("Host", ""))
            return (m.group(1) if m else "") in LOCAL_HOSTS

        def _cookie_header(self, name: str, value: str, max_age: int) -> str:
            secure = "" if self._local() else "; Secure"
            return f"{name}={value}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax{secure}"

        def _send(self, status: int, body: bytes, ctype: str,
                  headers: tuple[tuple[str, str], ...] = ()) -> None:  # fmt: skip
            nonce = secrets.token_urlsafe(16)
            if ctype.startswith("text/html"):
                body = _with_nonce(body, nonce)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", _csp(nonce))
            for k, v in (*headers, *self._extra):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, status: int = 200) -> None:
            self._send(status, json.dumps(data, default=str).encode(), "application/json")

        def _gate(self, msg: str, status: int = HTTPStatus.FORBIDDEN) -> None:
            page = GATE_PAGE.replace("__MSG__", html.escape(msg)).encode()
            self._send(status, page, "text/html; charset=utf-8")

        # ---------------------------------------------------------- access
        def _cookies(self) -> dict[str, str]:
            jar = SimpleCookie()
            try:
                jar.load(self.headers.get("Cookie", ""))
            except CookieError:
                return {}
            return {k: m.value for k, m in jar.items()}

        def _allowed(self) -> bool:
            return invites is None or invites.check_cookie(
                self._cookies().get(AUTH_COOKIE)) is not None  # fmt: skip

        def _dashboard_variant(self) -> str:
            """Return the ``?variant=`` asked for, else the session's current variant."""
            query = parse_qs(urlsplit(self.path).query)
            name = (query.get("variant") or [""])[0]
            if name not in dashboards:
                name = getattr(self._game(), "variant", DEFAULT_VARIANT)
            return name if name in dashboards else DEFAULT_VARIANT

        def _game(self) -> WebGame:
            old = self._cookies().get(SESSION_COOKIE)
            sid, g = get_game(old)
            if sid is not None and sid != old:
                self._extra.append(
                    ("Set-Cookie", self._cookie_header(SESSION_COOKIE, sid, 30 * 86400))
                )
            return g

        def _join(self, token: str) -> None:
            if invites is None:
                self._send(HTTPStatus.SEE_OTHER, b"", "text/plain", (("Location", "/"),))
                return
            name = invites.check_token(token)
            if name is None:
                log.warning("bad invite link used")
                self._gate(GATE_BAD_LINK)
                return
            log.info("invite opened: %s", name)
            cookie = self._cookie_header(AUTH_COOKIE, invites.cookie_for(name), AUTH_DAYS * 86400)
            self._send(HTTPStatus.SEE_OTHER, b"", "text/plain",
                       (("Location", "/"), ("Set-Cookie", cookie)))  # fmt: skip

        def _deep_health(self) -> None:
            try:
                shipper = health() if health is not None else {"state": "off"}
            except Exception as exc:  # a broken reporter must not look healthy
                log.exception("deep health check failed")
                shipper = {"state": "unknown", "reason": type(exc).__name__}
            bad = shipper.get("state") in ("error", "disabled", "unknown")
            body = {"status": "degraded" if bad else "ok", "version": __version__,
                    "shipper": shipper}  # fmt: skip
            self._json(body, HTTPStatus.SERVICE_UNAVAILABLE if bad else HTTPStatus.OK)

        def _fail(self, exc: Exception, what: str) -> None:
            log.exception("%s failed", what)
            detail = f"{type(exc).__name__}: {exc}" if hosting.detailed_errors else (
                "something went wrong; try again")  # fmt: skip
            self._json({"error": detail}, HTTPStatus.INTERNAL_SERVER_ERROR)

        # --------------------------------------------------------- methods
        def do_GET(self) -> None:
            self._extra: list[tuple[str, str]] = []
            path = self.path.split("?")[0]
            if path == "/healthz":
                if parse_qs(urlsplit(self.path).query).get("deep") == ["1"]:
                    self._deep_health()
                else:
                    self._send(200, b"ok", "text/plain")
                return
            if path.startswith("/join/"):
                self._join(path[len("/join/") :])
                return
            if not self._allowed():
                if path in HTML_PATHS:
                    self._gate(GATE_NO_COOKIE)
                else:
                    self._json({"error": "not signed in"}, HTTPStatus.UNAUTHORIZED)
                return
            if path in ("/", "/index.html", "/setup"):
                self._send(200, _page(nav), "text/html; charset=utf-8")
            elif path == "/faq":
                variant = getattr(self._game(), "variant", DEFAULT_VARIANT)
                self._send(200, _faq_page(nav, variant), "text/html; charset=utf-8")
            elif path == "/players" and players is not None:
                try:
                    self._send(200, players.page(), "text/html; charset=utf-8")
                except Exception as exc:  # a bad stats file must not take the game down
                    log.exception("player stats page failed")
                    why = html.escape(str(exc)) if hosting.detailed_errors else "see the log"
                    self._send(500, (_plain_nav("/players", nav)
                                     + f"<p>Could not show player stats: {why}</p>").encode(),
                               "text/html; charset=utf-8")  # fmt: skip
            elif path == "/dashboard":
                try:
                    self._send(200, dashboards[self._dashboard_variant()].page(),
                               "text/html; charset=utf-8")  # fmt: skip
                except Exception as exc:  # a bad run must not take the game down
                    log.exception("dashboard failed")
                    why = html.escape(str(exc)) if hosting.detailed_errors else "see the log"
                    msg = f"<p>Could not build the dashboard: {why}</p>"
                    self._send(500, (nav.replace(" data-spa", "") + msg).encode(),
                               "text/html; charset=utf-8")  # fmt: skip
            elif path == "/api/state":
                g = self._game()
                with g.lock:
                    self._json(self._view(g))
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            self._extra = []
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n < 0:
                    raise ValueError
            except ValueError:
                self.close_connection = True
                self._json({"error": "bad Content-Length"}, HTTPStatus.BAD_REQUEST)
                return
            if n > hosting.max_body:
                self.close_connection = True  # do not read the body
                self._json({"error": "request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            body_bytes = self.rfile.read(n)
            if not self._allowed():
                self._json({"error": "not signed in"}, HTTPStatus.UNAUTHORIZED)
                return
            ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if invites is not None and ctype != "application/json":  # blocks cross-site forms
                self._json({"error": "expected application/json"},
                           HTTPStatus.UNSUPPORTED_MEDIA_TYPE)  # fmt: skip
                return
            try:
                body = json.loads(body_bytes or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                self._json({"error": f"bad request: {exc}"}, HTTPStatus.BAD_REQUEST)
                return
            path = self.path.split("?")[0]
            if path not in (*COMPUTE_PATHS, "/api/chat", "/api/chat/clear"):
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                g = self._game()
                with g.lock:
                    set_player = getattr(g, "set_player", None)
                    if set_player is not None:  # the hand log names who played
                        set_player(self._who())
                    if path == "/api/chat":
                        # The coach analyzes with the hint's world count and cap, so the
                        # two give the same figures for the same decision.
                        g.session.max_samples = hosting.max_hint_samples
                        samples = body.get("samples")
                        out = self._chat(g, str(body.get("message", "")), body.get("effort"),
                                         int(samples) if samples else None,
                                         str(body.get("kind") or "question"))  # fmt: skip
                        if out is None:
                            return
                    elif path == "/api/chat/clear":  # no model call: no quota or compute slot
                        g.clear_chat()
                        out = {"state": self._view(g)}
                    else:
                        if not hosting.slots.acquire(timeout=hosting.compute_wait):
                            self._json({"error": "the server is busy; try again in a moment"},
                                       HTTPStatus.SERVICE_UNAVAILABLE)  # fmt: skip
                            return
                        try:
                            out = self._compute(g, path, body)
                        finally:
                            hosting.slots.release()
            except (ValueError, TypeError, RuntimeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:  # model/network failures: report, keep serving
                self._fail(exc, path)
                return
            self._json(out)

        def _who(self) -> str:
            name = invites.check_cookie(self._cookies().get(AUTH_COOKIE)) if invites else None
            return name or "local"

        def _view(self, g: WebGame) -> dict[str, Any]:
            v = g.view()
            if guard is not None and v["coach"]:
                quota = guard.status(self._who())
                v["coach_quota"] = quota
                v["coach"] = quota["enabled"]
            return v

        def _chat(
            self, g: WebGame, message: str, effort: Any, samples: int | None, kind: str
        ) -> dict[str, Any] | None:
            if guard is None:
                return g.chat(message, effort, self._who(), samples, kind)
            who = self._who()
            if kind not in CHAT_KINDS:  # before the guard counts it
                raise ValueError(f"unknown chat kind {kind!r}; choose from {CHAT_KINDS}")
            refused = guard.admit(who, message, kind=kind)
            if refused is not None:
                self._json({"error": refused, "coach_quota": guard.status(who)},
                           HTTPStatus.TOO_MANY_REQUESTS)  # fmt: skip
                return None
            try:
                out = g.chat(message, effort, who, samples, kind)
            finally:
                guard.charge(who, g.last_chat_cost)
            out["coach_quota"] = guard.status(who)
            return out

        def _compute(self, g: WebGame, path: str, body: dict[str, Any]) -> dict[str, Any]:
            if path == "/api/new":
                setup = body.get("setup")
                if setup is not None and not isinstance(setup, dict):
                    raise ValueError("setup must be an object")
                g.new_hand(reset=bool(body.get("reset")), setup=setup)
            elif path == "/api/act":
                g.act(str(body.get("move", "")))
            elif path == "/api/undo":
                to = body.get("to")
                g.undo(None if to is None else int(to))
            elif path == "/api/bot":
                g.set_bot(str(body.get("bot", "")))
            elif path == "/api/variant":
                if not isinstance(g, VariantGames):
                    raise ValueError("this server plays one variant only")
                g.set_variant(str(body.get("variant", "")))
            elif path == "/api/review":
                g.session.max_samples = hosting.max_hint_samples  # as for the coach: same worlds
                samples = body.get("samples")
                return {"review": g.review(int(samples) if samples else None)}
            else:  # /api/hint
                samples = min(int(body.get("samples") or g.samples), hosting.max_hint_samples)
                return {"advice": g.hint(samples)}
            return {"state": self._view(g)}

    return ThreadingHTTPServer((host, port), Handler)


def serve(
    game: WebGame | VariantGames | SessionStore,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    *,
    hosting: HostConfig | None = None,
    results_dir: str | None = None,
    players_dir: str | None = None,
    health: Callable[[], dict[str, Any]] | None = None,
) -> None:
    """Serve the app until interrupted.

    Parameters
    ----------
    game : WebGame, VariantGames or SessionStore
        See :func:`make_server`.
    host : str, default "127.0.0.1"
        Interface.
    port : int, default 8765
        Port.
    open_browser : bool, default True
        Open the page in the default browser.
    hosting : HostConfig, optional
        See :func:`make_server`.
    results_dir : str, optional
        See :func:`make_server`.
    players_dir : str, optional
        See :func:`make_server`.
    health : callable, optional
        See :func:`make_server`.
    """
    server = make_server(game, host, port, hosting=hosting, results_dir=results_dir,
                         players_dir=players_dir, health=health)  # fmt: skip
    url = f"http://{host}:{server.server_address[1]}/"
    gated = hosting is not None and hosting.invites is not None
    print(
        f"euchre at {url}{'  (invite links only)' if gated else ''}  (Ctrl-C to stop)", flush=True
    )
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
