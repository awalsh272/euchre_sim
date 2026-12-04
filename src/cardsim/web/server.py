"""Local web game: play two-handed euchre against the heuristic bot, with hints and the coach.

:class:`WebGame` holds the true deal, a :class:`~cardsim.games.euchre.tracker.TableTracker`
of the human's view (all the hint and the coach ever see), the match score and a
log. :func:`serve` exposes it over a small JSON API and serves the single-page UI:

====================  ======  ==============================================
path                  method  body / result
====================  ======  ==============================================
``/``                 GET     the page
``/api/state``        GET     :meth:`WebGame.view`
``/api/new``          POST    start the next hand (``{"reset": true}``: new match)
``/api/act``          POST    ``{"move": "pass" | "hearts" | "JH" ...}``
``/api/hint``         POST    ``{"samples": n}`` -> :func:`~cardsim.analysis.advice.advise`
``/api/chat``         POST    ``{"message": text}`` -> ``{"reply", "tools"}``
====================  ======  ==============================================

The model key, if any, stays in the server process; the page never sees it.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

import numpy as np

from cardsim.analysis.advice import advise
from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import Backend
from cardsim.assistant.tools import TableSession
from cardsim.games.euchre.agents import HeuristicAgent
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.tracker import TableTracker, parse_bid, parse_card
from cardsim.games.euchre.two_handed import CALL_BASE, PASS, Phase, TwoHandedEuchre

__all__ = ["WebGame", "make_server", "serve"]


def _name(action: int) -> str:
    if action == PASS:
        return "pass"
    if action >= CALL_BASE:
        return SUIT_NAMES[action - CALL_BASE]
    return EUCHRE_SPEC.name(action)


class WebGame:
    """One human against :class:`HeuristicAgent`, hand after hand, to the target score.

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
    ) -> None:
        self.game = game or TwoHandedEuchre()
        self.human = human
        self.bot_seat = 1 - human
        self.rng = np.random.default_rng(seed)
        self.bot = HeuristicAgent()
        self.samples = samples
        self.lock = threading.Lock()
        self.backend_factory = backend_factory
        self.session = TableSession(game=self.game, samples=samples, read_only=True,
                                    results_dir=results_dir)  # fmt: skip
        self.assistant: Assistant | None = None
        self.assistant_error: str | None = None
        self.scores = [0.0, 0.0]
        self.hand_no = 0
        self.dealer = int(self.rng.integers(2))
        self.new_hand()

    # ------------------------------------------------------------------ hands
    @property
    def match_over(self) -> bool:
        """bool: Whether a seat has reached the target score."""
        return max(self.scores) >= self.game.config.target_score

    def new_hand(self, reset: bool = False) -> None:
        """Deal the next hand (the deal alternates); ``reset`` starts a new match.

        Parameters
        ----------
        reset : bool, default False
            Zero the scores first.
        """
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
        self.log: list[str] = [f"Hand {self.hand_no}: {dealer} dealt."]
        self.last_trick: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self._advance()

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
            if self.match_over:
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
        self._apply(action)
        self._advance()

    # ------------------------------------------------------------------ views
    def view(self) -> dict[str, Any]:
        """Return everything the page shows (the human's view only).

        Returns
        -------
        dict
            :meth:`TableTracker.summary` fields plus ``scores``, ``target``,
            ``hand_no``, ``log``, ``last_trick``, ``result``, ``match_over`` and
            ``coach`` (whether a chat backend is configured).
        """
        v = self.tracker.summary()
        v.update(
            scores={"you": self.scores[self.human], "bot": self.scores[self.bot_seat]},
            target=self.game.config.target_score,
            hand_no=self.hand_no,
            log=self.log[-40:],
            last_trick=self.last_trick,
            result=self.result,
            match_over=self.match_over,
            coach=self.backend_factory is not None,
            coach_error=self.assistant_error,
        )
        return v

    def hint(self, samples: int | None = None) -> dict[str, Any]:
        """Analyze the human's current decision (see :func:`advise`)."""
        n = max(10, min(int(samples or self.samples), 2000))
        return advise(self.tracker, n_samples=n, seed=self.hand_no)

    def chat(self, message: str) -> dict[str, Any]:
        """Ask the coach; returns ``reply`` and the ``tools`` it called.

        Raises
        ------
        RuntimeError
            If no coach is configured or its backend cannot be built.
        """
        if self.backend_factory is None:
            raise RuntimeError("the coach is off; start the server with a --backend")
        if self.assistant is None:
            try:
                backend = self.backend_factory()
            except Exception as exc:
                self.assistant_error = str(exc)
                raise RuntimeError(f"cannot start the coach: {exc}") from exc
            self.assistant = Assistant(self.session, backend)
        calls: list[dict[str, Any]] = []
        self.assistant.on_tool = lambda n, a, r: calls.append(
            {"name": n, "args": a, "ok": "error" not in r}
        )
        reply = self.assistant.ask(message)
        return {"reply": reply, "tools": calls}


# --------------------------------------------------------------------- HTTP
def _page() -> bytes:
    return resources.files("cardsim.web").joinpath("static/index.html").read_bytes()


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
            if self.path in ("/", "/index.html"):
                self._send(200, _page(), "text/html; charset=utf-8")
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
                        game.new_hand(reset=bool(body.get("reset")))
                        out: dict[str, Any] = {"state": game.view()}
                    elif self.path == "/api/act":
                        game.act(str(body.get("move", "")))
                        out = {"state": game.view()}
                    elif self.path == "/api/hint":
                        out = {"advice": game.hint(body.get("samples"))}
                    elif self.path == "/api/chat":
                        out = game.chat(str(body.get("message", "")))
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
