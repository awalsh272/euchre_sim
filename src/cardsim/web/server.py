"""Local web game: play two-handed euchre against the heuristic bot, with hints and the coach.

:class:`WebGame` holds the true deal, a :class:`~cardsim.games.euchre.tracker.TableTracker`
of the human's view (all the hint and the coach ever see), the match score and a
log. :func:`serve` exposes it over a small JSON API and serves the single-page UI:

====================  ======  ==============================================
path                  method  body / result
====================  ======  ==============================================
``/``, ``/setup``     GET     the game page (play, or set up a practice deal)
``/dashboard``        GET     the study dashboard, built from ``results_dir``
``/api/state``        GET     :meth:`WebGame.view`
``/api/new``          POST    start the next hand (``{"reset": true}``: new match;
                              ``{"setup": {...}}``: a practice deal, see
                              :meth:`WebGame.new_hand`)
``/api/act``          POST    ``{"move": "pass" | "hearts" | "JH" ...}``
``/api/undo``         POST    ``{"to": i}`` (optional): take back your moves in
                              this hand, see :meth:`WebGame.undo`
``/api/bot``          POST    ``{"bot": "pimc" | "heuristic"}``: change the opponent
``/api/hint``         POST    ``{"samples": n}`` -> :func:`~cardsim.analysis.advice.advise`
``/api/chat``         POST    ``{"message": text, "effort": "low"}`` (effort optional)
                              -> ``{"reply", "tools"}``
====================  ======  ==============================================

The model key, if any, stays in the server process; the page never sees it.
"""

from __future__ import annotations

import copy
import html
import json
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from cardsim.analysis.advice import advise
from cardsim.analysis.dashboard import dashboard_data, render_html
from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import EFFORTS, Backend
from cardsim.assistant.tools import TableSession
from cardsim.games.euchre.agents import HeuristicAgent, PIMCAgent
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.tracker import TableTracker, parse_bid, parse_card
from cardsim.games.euchre.two_handed import (
    CALL_BASE,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedState,
)

__all__ = ["WebGame", "make_server", "serve"]


def _name(action: int) -> str:
    if action == PASS:
        return "pass"
    if action >= CALL_BASE:
        return SUIT_NAMES[action - CALL_BASE]
    return EUCHRE_SPEC.name(action)


BOTS: dict[str, Callable[[], Any]] = {
    "pimc": lambda: PIMCAgent(n_worlds=50),
    "heuristic": HeuristicAgent,
}
"""dict: opponent name -> factory. ``pimc`` picks each card by sampling the cards it
cannot see (:class:`PIMCAgent`, no peeking); ``heuristic`` is the fast rule-based
:class:`HeuristicAgent`. Both bid with the heuristic."""

BOT_LABELS = {"pimc": "PIMC bot", "heuristic": "Heuristic bot"}


class WebGame:
    """One human against a bot (see :data:`BOTS`), hand after hand, to the target score.

    Parameters
    ----------
    game : TwoHandedEuchre, optional
        Rules (default: house rules).
    human : int, default 0
        The human's seat.
    seed : int, optional
        Random seed for deals and the bot.
    samples : int, default 200
        Worlds per hint.
    backend_factory : callable, optional
        Returns a chat :class:`~cardsim.assistant.backends.Backend` for the coach;
        called on the first chat message. ``None`` disables the coach.
    results_dir : str, default "results"
        Study results the coach may quote.
    coach_effort : str, default "low"
        Reasoning effort for the coach's model (Anthropic backends only); the page can
        change it per message.
    bot : str, default "heuristic"
        Opponent, a key of :data:`BOTS` (``cardsim play-web`` defaults to ``"pimc"``).
    """

    def __init__(
        self,
        game: TwoHandedEuchre | None = None,
        *,
        human: int = 0,
        seed: int | None = None,
        samples: int = 200,
        backend_factory: Callable[[], Backend] | None = None,
        results_dir: str = "results",
        coach_effort: str = "low",
        bot: str = "heuristic",
    ) -> None:
        self.game = game or TwoHandedEuchre()
        self.human = human
        self.bot_seat = 1 - human
        self.rng = np.random.default_rng(seed)
        self.set_bot(bot)
        self.samples = samples
        self.lock = threading.Lock()
        self.backend_factory = backend_factory
        self.results_dir = results_dir
        if coach_effort not in EFFORTS:
            raise ValueError(f"unknown effort {coach_effort!r}; choose from {EFFORTS}")
        self.coach_effort = coach_effort
        self.session = TableSession(game=self.game, samples=samples, read_only=True,
                                    results_dir=results_dir)  # fmt: skip
        self.assistant: Assistant | None = None
        self.assistant_error: str | None = None
        self.scores = [0.0, 0.0]
        self.hand_no = 0
        self.dealer = int(self.rng.integers(2))
        self.practice = False
        self.setup: dict[str, Any] | None = None
        self._paused: dict[str, Any] | None = None
        self.new_hand()

    # ------------------------------------------------------------------ hands
    @property
    def match_over(self) -> bool:
        """bool: Whether a seat has reached the target score."""
        return max(self.scores) >= self.game.config.target_score

    def new_hand(self, reset: bool = False, setup: dict[str, Any] | None = None) -> None:
        """Deal the next hand (the deal alternates); ``reset`` starts a new match.

        Parameters
        ----------
        reset : bool, default False
            Zero the scores first.
        setup : dict, optional
            A practice deal instead of the next match hand. Keys, all optional:
            ``hand`` (your hand), ``up`` (your face-up cards, stack order), ``opp_up``
            (the bot's face-up cards), ``opp_hand`` (the bot's hand), each a list of up to
            4 card names or a space-separated string; ``dealer`` is ``"you"`` or
            ``"bot"`` (default: the current dealer). Cards not given, and every
            face-down card, are dealt at random. A practice hand does not change the
            match score or the dealer rotation. Starting one in the middle of a match
            hand pauses that hand; the next call without ``setup`` resumes it.

        Raises
        ------
        ValueError
            If the setup names an unknown or repeated card, or more than 4 in a group.
        """
        if setup is not None:
            state = self._deal_setup(setup)  # validate before touching the match
            if not self.practice:
                self._paused = self._snapshot()
            self.state, self.setup, self.practice = state, setup, True
        else:
            paused, self._paused = self._paused, None
            was_practice, self.practice = self.practice, False
            if was_practice and paused and not reset and paused["state"].phase != Phase.DONE:
                self._restore(paused)
                return
            if reset or self.match_over:
                self.scores = [0.0, 0.0]
                self.hand_no = 0
            if self.hand_no > 0:
                self.dealer = 1 - self.dealer
            self.hand_no += 1
            self.state = self.game.new_state(self.rng, dealer=self.dealer)
        s, h, o = self.state, self.human, self.bot_seat
        hand = [EUCHRE_SPEC.name(c) for c in range(24) if s.hands[h] >> c & 1]
        self.tracker = TableTracker.new(
            h, s.dealer, hand,
            [EUCHRE_SPEC.name(c) for c in s.up[h]],
            [EUCHRE_SPEC.name(c) for c in s.up[o]],
            game=self.game,
        )  # fmt: skip
        self.session.tracker = self.tracker
        if self.assistant is not None:
            self.assistant.reset()
        dealer = "you" if s.dealer == h else "the bot"
        what = "Practice deal (not scored)" if self.practice else f"Hand {self.hand_no}"
        self.log: list[str] = [f"{what}: {dealer} dealt."]
        self.last_trick: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self._advance()

    def set_bot(self, name: str) -> None:
        """Change the opponent from its next move on.

        Parameters
        ----------
        name : str
            A key of :data:`BOTS`.

        Raises
        ------
        ValueError
            If the name is unknown.
        """
        if name not in BOTS:
            raise ValueError(f"unknown bot {name!r}; choose from {', '.join(BOTS)}")
        self.bot_name, self.bot = name, BOTS[name]()

    def _snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "tracker": self.tracker, "log": self.log,
                "last_trick": self.last_trick, "result": self.result,
                "history": self.history}  # fmt: skip

    def _restore(self, snap: dict[str, Any]) -> None:
        self.state, self.tracker = snap["state"], snap["tracker"]
        self.log = [*snap["log"], "Back to the match."]
        self.last_trick, self.result = snap["last_trick"], snap["result"]
        self.history = snap["history"]
        self.session.tracker = self.tracker
        if self.assistant is not None:
            self.assistant.reset()

    def _undo_point(self) -> dict[str, Any]:
        """Everything a human move (and the bot's replies) can change, copied."""
        tracker = copy.deepcopy(self.tracker, {id(self.game): self.game})  # share the rules
        return {"state": self.state, "tracker": tracker, "log": list(self.log),
                "last_trick": self.last_trick, "result": self.result,
                "scores": list(self.scores)}  # fmt: skip

    def undo(self, to: int | None = None) -> None:
        """Take back the human's moves in this hand, and the bot's replies to them.

        Parameters
        ----------
        to : int, optional
            Go back to just before the human's move number ``to`` (0 is their first
            decision this hand; see ``undo_points`` in :meth:`view`). Default: the last
            move. Works after the hand ends too (its points come off the score), but
            not once the next hand is dealt.

        Raises
        ------
        ValueError
            If there is nothing to undo or ``to`` is out of range.
        """
        if not self.history:
            raise ValueError("nothing to undo in this hand")
        i = len(self.history) - 1 if to is None else int(to)
        if not 0 <= i < len(self.history):
            raise ValueError(f"undo point {i} out of range 0..{len(self.history) - 1}")
        snap = self.history[i]
        del self.history[i:]
        self.state, self.tracker = snap["state"], snap["tracker"]
        self.log, self.last_trick = snap["log"], snap["last_trick"]
        self.result, self.scores = snap["result"], snap["scores"]
        self.session.tracker = self.tracker
        if self.assistant is not None:
            self.assistant.reset()

    def _deal_setup(self, setup: dict[str, Any]) -> TwoHandedState:
        """Build a bidding state from a practice setup, dealing the rest at random."""
        h, o = self.human, self.bot_seat
        groups: dict[str, list[int]] = {}
        for key in ("hand", "up", "opp_up", "opp_hand"):
            raw = setup.get(key) or []
            names = raw.split() if isinstance(raw, str) else list(raw)
            if len(names) > 4:
                raise ValueError(f"{key}: at most 4 cards")
            groups[key] = [parse_card(str(c)) for c in names]
        given = [c for g in groups.values() for c in g]
        if len(set(given)) != len(given):
            dup = sorted({EUCHRE_SPEC.name(c) for c in given if given.count(c) > 1})
            raise ValueError(f"card used twice: {' '.join(dup)}")
        rest = [c for c in range(EUCHRE_SPEC.size) if c not in given]
        rest = [int(c) for c in self.rng.permutation(rest)]

        def fill(cards: list[int]) -> list[int]:
            out = list(cards)
            while len(out) < 4:
                out.append(rest.pop())
            return out

        hands, ups = [[], []], [[], []]
        hands[h], ups[h] = fill(groups["hand"]), fill(groups["up"])
        ups[o], hands[o] = fill(groups["opp_up"]), fill(groups["opp_hand"])
        downs = [[], []]
        downs[h], downs[o] = fill([]), fill([])
        who = setup.get("dealer")
        if who not in (None, "", "you", "bot"):
            raise ValueError("dealer must be 'you' or 'bot'")
        dealer = self.dealer if not who else (h if who == "you" else o)
        return self.game.state_from_cards(dealer, tuple(hands), tuple(ups), tuple(downs))

    def _who(self, seat: int) -> str:
        return "You" if seat == self.human else "Bot"

    def _apply(self, action: int) -> None:
        before = self.state
        seat = before.to_act
        self.state = self.game.apply(before, action)
        name = _name(action)
        if action >= CALL_BASE:
            self.tracker.bid(name)
            verb = "passed" if action == PASS else f"called {name}"
            self.log.append(f"{self._who(seat)} {verb}.")
        else:
            self.tracker.play(name)
            self.log.append(f"{self._who(seat)} played {name}.")
            if len(before.trick) == 1:  # this card completed the trick
                won = [a - b for a, b in zip(self.state.tricks_won, before.tricks_won, strict=True)]
                winner = won.index(1)
                lead_seat = 1 - seat
                self.last_trick = {
                    "cards": [
                        {"who": self._who(lead_seat).lower(), "card": _name(before.trick[0])},
                        {"who": self._who(seat).lower(), "card": name},
                    ],
                    "winner": self._who(winner).lower(),
                }
                self.log.append(f"{self._who(winner)} won the trick.")
        for q, i in self.tracker.pending_reveals():
            self.tracker.reveal(q, i, EUCHRE_SPEC.name(self.state.up[q][i]))
        if self.state.phase == Phase.DONE:
            pts = self.game.returns(self.state)
            if not self.practice:
                for p in (0, 1):
                    self.scores[p] += pts[p]
            caller = self.state.caller
            tricks = self.state.tricks_won[caller]
            outcome = "made it" if pts[caller] > 0 else "were euchred"
            who = "You" if caller == self.human else "The bot"
            self.log.append(
                f"{who} called {SUIT_NAMES[self.state.trump]}, took {tricks} tricks and "
                f"{outcome}: you +{pts[self.human]:g}, bot +{pts[self.bot_seat]:g}."
            )
            self.result = {"points": {"you": pts[self.human], "bot": pts[self.bot_seat]},
                           "caller": "you" if caller == self.human else "bot",
                           "caller_tricks": tricks}  # fmt: skip
            if self.match_over and not self.practice:
                winner = "You win" if self.scores[self.human] > self.scores[self.bot_seat] else (
                    "The bot wins")  # fmt: skip
                self.log.append(f"{winner} the match.")

    def _advance(self) -> None:
        while self.state.phase != Phase.DONE and self.state.to_act == self.bot_seat:
            self._apply(self.bot.act(self.game, self.state, self.rng))

    def act(self, move: str) -> None:
        """Make the human's move and let the bot reply.

        Parameters
        ----------
        move : str
            ``"pass"``, a suit name or a card name, as in :meth:`view`'s ``legal_moves``.

        Raises
        ------
        ValueError
            If it is not the human's turn or the move is illegal.
        """
        legal = self.tracker.legal_moves()
        if not legal:
            raise ValueError("it is not your turn")
        if move not in legal:
            raise ValueError(f"{move!r} is not legal now; legal: {' '.join(legal)}")
        action = parse_bid(move) if self.state.phase != Phase.PLAY else parse_card(move)
        self.history.append(self._undo_point())
        self._apply(action)
        self._advance()

    # ------------------------------------------------------------------ views
    def view(self) -> dict[str, Any]:
        """Return everything the page shows (the human's view only).

        Returns
        -------
        dict
            :meth:`TableTracker.summary` fields plus ``scores``, ``target``,
            ``hand_no``, ``log``, ``last_trick``, ``result``, ``match_over``,
            ``coach`` (whether a chat backend is configured), ``practice`` (this hand
            is a practice deal), ``setup`` (the last practice setup, or ``None``) and
            ``undo_points``: one ``{"to", "log_index"}`` per human move this hand, where
            ``log[log_index]`` is that move and ``to`` is what :meth:`undo` takes to go
            back to just before it.
        """
        v = self.tracker.summary()
        v.update(
            scores={"you": self.scores[self.human], "bot": self.scores[self.bot_seat]},
            target=self.game.config.target_score,
            hand_no=self.hand_no,
            log=list(self.log),
            last_trick=self.last_trick,
            result=self.result,
            match_over=self.match_over,
            coach=self.backend_factory is not None,
            coach_error=self.assistant_error,
            coach_effort=self.coach_effort,
            bot=self.bot_name,
            bots=BOT_LABELS,
            practice=self.practice,
            setup=self.setup,
            undo_points=[{"to": i, "log_index": len(p["log"])} for i, p in enumerate(self.history)],
        )
        return v

    def hint(self, samples: int | None = None) -> dict[str, Any]:
        """Analyze the human's current decision (see :func:`advise`)."""
        n = max(10, min(int(samples or self.samples), 2000))
        return advise(self.tracker, n_samples=n, seed=self.hand_no)

    def chat(self, message: str, effort: str | None = None) -> dict[str, Any]:
        """Ask the coach; returns ``reply`` and the ``tools`` it called.

        Parameters
        ----------
        message : str
            The player's question.
        effort : str, optional
            New reasoning effort for this and later messages (one of
            :data:`~cardsim.assistant.backends.EFFORTS`; Anthropic backends only).

        Raises
        ------
        ValueError
            If ``effort`` is unknown.
        RuntimeError
            If no coach is configured or its backend cannot be built.
        """
        if effort:
            if effort not in EFFORTS:
                raise ValueError(f"unknown effort {effort!r}; choose from {EFFORTS}")
            self.coach_effort = effort
        if self.backend_factory is None:
            raise RuntimeError("the coach is off; start the server with a --backend")
        if self.assistant is None:
            try:
                backend = self.backend_factory()
            except Exception as exc:
                self.assistant_error = str(exc)
                raise RuntimeError(f"cannot start the coach: {exc}") from exc
            self.assistant = Assistant(self.session, backend)
        if hasattr(self.assistant.backend, "effort"):
            self.assistant.backend.effort = self.coach_effort
        calls: list[dict[str, Any]] = []
        self.assistant.on_tool = lambda n, a, r: calls.append(
            {"name": n, "args": a, "ok": "error" not in r}
        )
        reply = self.assistant.ask(message)
        return {"reply": reply, "tools": calls}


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
</nav>"""


def _page() -> bytes:
    page = resources.files("cardsim.web").joinpath("static/index.html").read_text("utf-8")
    return page.replace("<!--NAV-->", NAV).encode()


class _Dashboard:
    """The dashboard page, rebuilt only when the set of finished runs changes."""

    def __init__(self, results_dir: str) -> None:
        self.results_dir = Path(results_dir)
        self.key: tuple | None = None
        self.html = b""
        self.lock = threading.Lock()

    def _key(self) -> tuple:
        files = sorted(self.results_dir.glob("*/manifest.json"))
        return tuple((str(f), f.stat().st_mtime_ns) for f in files)

    def page(self) -> bytes:
        with self.lock:
            key = self._key()
            if key != self.key:
                nav = NAV.replace('href="/dashboard"', 'href="/dashboard" class="active"')
                nav = nav.replace(" data-spa", "")  # plain links: this page has no router
                data = dashboard_data(self.results_dir)
                self.html, self.key = render_html(data, nav=nav).encode(), key
            return self.html


def make_server(game: WebGame, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Build (but do not start) the HTTP server for ``game``.

    Parameters
    ----------
    game : WebGame
        The game to serve.
    host : str, default "127.0.0.1"
        Interface (local only by default).
    port : int, default 8765
        Port (0 picks a free one).

    Returns
    -------
    http.server.ThreadingHTTPServer
        Server; call ``serve_forever()``.
    """
    dashboard = _Dashboard(game.results_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep the console quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, status: int = 200) -> None:
            self._send(status, json.dumps(data, default=str).encode(), "application/json")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html", "/setup"):
                self._send(200, _page(), "text/html; charset=utf-8")
            elif path == "/dashboard":
                try:
                    self._send(200, dashboard.page(), "text/html; charset=utf-8")
                except Exception as exc:  # a bad run must not take the game down
                    msg = f"<p>Could not build the dashboard: {html.escape(str(exc))}</p>"
                    self._send(500, (NAV.replace(" data-spa", "") + msg).encode(),
                               "text/html; charset=utf-8")  # fmt: skip
            elif self.path == "/api/state":
                with game.lock:
                    self._json(game.view())
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                self._json({"error": f"bad request: {exc}"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                with game.lock:
                    if self.path == "/api/new":
                        setup = body.get("setup")
                        if setup is not None and not isinstance(setup, dict):
                            raise ValueError("setup must be an object")
                        game.new_hand(reset=bool(body.get("reset")), setup=setup)
                        out: dict[str, Any] = {"state": game.view()}
                    elif self.path == "/api/act":
                        game.act(str(body.get("move", "")))
                        out = {"state": game.view()}
                    elif self.path == "/api/undo":
                        to = body.get("to")
                        game.undo(None if to is None else int(to))
                        out = {"state": game.view()}
                    elif self.path == "/api/bot":
                        game.set_bot(str(body.get("bot", "")))
                        out = {"state": game.view()}
                    elif self.path == "/api/hint":
                        out = {"advice": game.hint(body.get("samples"))}
                    elif self.path == "/api/chat":
                        out = game.chat(str(body.get("message", "")), body.get("effort"))
                    else:
                        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                        return
            except (ValueError, RuntimeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:  # model/network failures: report, keep serving
                self._json({"error": f"{type(exc).__name__}: {exc}"},
                           HTTPStatus.INTERNAL_SERVER_ERROR)  # fmt: skip
                return
            self._json(out)

    return ThreadingHTTPServer((host, port), Handler)


def serve(
    game: WebGame, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True
) -> None:
    """Serve ``game`` until interrupted.

    Parameters
    ----------
    game : WebGame
        The game to serve.
    host : str, default "127.0.0.1"
        Interface.
    port : int, default 8765
        Port.
    open_browser : bool, default True
        Open the page in the default browser.
    """
    server = make_server(game, host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"euchre at {url}  (Ctrl-C to stop)")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
