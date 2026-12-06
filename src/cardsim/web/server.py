"""Local web game: play two-handed euchre against the heuristic bot, with hints and the coach.

:class:`WebGame` holds the true deal, a :class:`~cardsim.games.euchre.tracker.TableTracker`
of the human's view (all the hint and the coach ever see), the match score and a
log. :func:`serve` exposes it over a small JSON API and serves the single-page UI:

====================  ======  ==============================================
path                  method  body / result
====================  ======  ==============================================
``/``, ``/setup``     GET     the game page (play, or set up a practice deal)
``/dashboard``        GET     the study dashboard, built from ``results_dir``
``/faq``              GET     questions and answers: rules, the app, terms, method
``/api/state``        GET     :meth:`WebGame.view`
``/api/new``          POST    start the next hand (``{"reset": true}``: new match;
                              ``{"setup": {...}}``: a practice deal, see
                              :meth:`WebGame.new_hand`)
``/api/act``          POST    ``{"move": "pass" | "hearts" | "JH" ...}``
``/api/undo``         POST    ``{"to": i}`` (optional): take back your moves in
                              this hand, see :meth:`WebGame.undo`
``/api/bot``          POST    ``{"bot": "pimc" | "rules" | "heuristic"}``: change the opponent
``/api/hint``         POST    ``{"samples": n}`` -> :func:`~cardsim.analysis.advice.advise`
``/api/chat``         POST    ``{"message": text, "effort": "low", "samples": n}``
                              (effort and samples optional)
                              -> ``{"reply", "tools"}``
``/api/chat/clear``   POST    forget the coach conversation (the hand is kept)
                              -> ``{"state"}``
``/api/review``       POST    ``{"samples": n}`` -> ``{"review"}``: every decision of
                              yours this hand graded, and your chance of winning
                              the hand after each move (see :meth:`WebGame.review`)
``/join/<token>``     GET     open an invite link: sets the sign-in cookie
``/healthz``          GET     ``ok`` (for a host's health check; never gated)
====================  ======  ==============================================

The model key, if any, stays in the server process; the page never sees it.

Served on your own machine the app is open and every visitor shares one game. To share
it, pass a :class:`~cardsim.web.hosting.SessionStore` (one game per browser) and a
:class:`~cardsim.web.hosting.HostConfig` with :class:`~cardsim.web.hosting.Invites`:
then only invited friends get in, and request size, hint samples and concurrent
analyses are capped.
"""

from __future__ import annotations

import copy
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

import numpy as np

from cardsim import __version__
from cardsim.analysis.advice import advise
from cardsim.analysis.dashboard import dashboard_data, render_html
from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import EFFORTS, Backend
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.tools import TableSession, hand_review
from cardsim.games.euchre.agents import HeuristicAgent, PIMCAgent, RulePlayAgent
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.tracker import TableTracker, parse_bid, parse_card
from cardsim.games.euchre.two_handed import (
    CALL_BASE,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedState,
)
from cardsim.web.hosting import HostConfig, SessionStore

__all__ = ["WebGame", "make_server", "serve", "warm_up"]


def _name(action: int) -> str:
    if action == PASS:
        return "pass"
    if action >= CALL_BASE:
        return SUIT_NAMES[action - CALL_BASE]
    return EUCHRE_SPEC.name(action)


BOTS: dict[str, Callable[[], Any]] = {
    "pimc": lambda: PIMCAgent(n_worlds=50),
    "rules": RulePlayAgent,
    "heuristic": HeuristicAgent,
}
"""dict: opponent name -> factory. ``pimc`` picks each card by sampling the cards it
cannot see (:class:`PIMCAgent`, no peeking); ``rules`` plays by the player guide's
rules (:class:`RulePlayAgent`, instant); ``heuristic`` is the simple rule-based
:class:`HeuristicAgent`. All bid with it: call the linear suit rule's suit
(:func:`~cardsim.games.euchre.agents.pick_suit`) at a point count (:func:`call_count`) of
11 or more; the stuck dealer calls its pick."""

BOT_LABELS = {"pimc": "PIMC bot", "rules": "Guide-rules bot", "heuristic": "Heuristic bot"}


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
        Worlds per hint, and per coach analysis until the page sends its setting.
    backend_factory : callable, optional
        Returns a chat :class:`~cardsim.assistant.backends.Backend` for the coach;
        called on the first chat message (with the chosen
        :class:`~cardsim.assistant.coaches.CoachConfig` when ``coach_source`` is set).
        ``None`` disables the coach.
    results_dir : str, default "results"
        Study results the coach may quote.
    coach_effort : str, optional
        Reasoning effort for the coach's model (Anthropic backends only); the page can
        change it per message. Default: the coach version's own effort.
    bot : str, default "heuristic"
        Opponent, a key of :data:`BOTS` (``cardsim play-web`` defaults to ``"pimc"``).
    coach_max_steps : int, default 8
        Model calls the coach may make per question.
    lock_effort : bool, default False
        Ignore effort changes from the page (a shared server fixes it).
    coach_source : CoachSource, optional
        Picks the coach version when the conversation starts (a fixed version or the
        Langfuse ``production`` label, see :mod:`cardsim.assistant.registry`); the
        conversation keeps it. Default: the bundled default version.
    tracer : Tracer, optional
        Traces every coach question (see :mod:`cardsim.assistant.tracing`).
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
        coach_effort: str | None = None,
        bot: str = "heuristic",
        coach_max_steps: int = 8,
        lock_effort: bool = False,
        coach_source: Any = None,
        tracer: Any = None,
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
        self._effort_from_coach = coach_effort is None
        coach_effort = coach_effort or CoachConfig.load().effort
        if coach_effort not in EFFORTS:
            raise ValueError(f"unknown effort {coach_effort!r}; choose from {EFFORTS}")
        self.coach_effort = coach_effort
        self.coach_source = coach_source
        self.tracer = tracer
        self.game_id = secrets.token_hex(6)
        self.coach_max_steps = coach_max_steps
        self.lock_effort = lock_effort
        self.last_chat_cost = 0.0
        self.session = TableSession(game=self.game, samples=samples, fixed_samples=True,
                                    read_only=True, results_dir=results_dir)  # fmt: skip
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
            coach_effort_locked=self.lock_effort,
            bot=self.bot_name,
            bots=BOT_LABELS,
            practice=self.practice,
            setup=self.setup,
            undo_points=[{"to": i, "log_index": len(p["log"])} for i, p in enumerate(self.history)],
        )
        return v

    def hint(self, samples: int | None = None) -> dict[str, Any]:
        """Analyze the human's current decision (see :func:`advise`)."""
        return advise(self.tracker, n_samples=self._clamp_samples(samples))

    def _clamp_samples(self, samples: int | None) -> int:
        return max(10, min(int(samples or self.samples), self.session.max_samples))

    def chat(
        self,
        message: str,
        effort: str | None = None,
        player: str | None = None,
        samples: int | None = None,
    ) -> dict[str, Any]:
        """Ask the coach; returns ``reply`` and the ``tools`` it called.

        Parameters
        ----------
        message : str
            The player's question.
        effort : str, optional
            New reasoning effort for this and later messages (one of
            :data:`~cardsim.assistant.backends.EFFORTS`; Anthropic backends only).
            Ignored when ``lock_effort`` is set.
        player : str, optional
            Who asked (an invite name; traces keep only a salted hash of it).
        samples : int, optional
            Worlds per analysis for this and later messages: the page sends the Hint
            panel's setting, so the coach's figures match the hint's (both draw their
            worlds from the position, see :func:`~cardsim.analysis.advice.advise`).

        Afterwards :attr:`last_chat_cost` holds what the question cost in US dollars
        (from the backend's token counts; 0 if it reports none), even if it failed.

        Raises
        ------
        ValueError
            If ``effort`` is unknown.
        RuntimeError
            If no coach is configured or its backend cannot be built.
        """
        self.last_chat_cost = 0.0
        if samples:
            self.session.samples = self._clamp_samples(samples)
        if effort and not self.lock_effort:
            if effort not in EFFORTS:
                raise ValueError(f"unknown effort {effort!r}; choose from {EFFORTS}")
            self.coach_effort = effort
            self._effort_from_coach = False
        if self.backend_factory is None:
            raise RuntimeError("the coach is off; start the server with a --backend")
        if self.assistant is None:
            choice = self.coach_source.current() if self.coach_source is not None else None
            try:
                backend = self.backend_factory(choice.coach) if choice else self.backend_factory()
            except Exception as exc:
                self.assistant_error = str(exc)
                raise RuntimeError(f"cannot start the coach: {exc}") from exc
            self.assistant = Assistant(self.session, backend, max_steps=self.coach_max_steps,
                                       coach=choice.coach if choice else None,
                                       tracer=self.tracer)  # fmt: skip
            self.assistant.trace_context.update(
                conversation=self.game_id, prompt=choice.prompt if choice else None
            )
            if self._effort_from_coach:
                self.coach_effort = self.assistant.coach.effort
        self.assistant.trace_context.update(player=player or "local", hand=self.hand_no)
        if hasattr(self.assistant.backend, "effort"):
            self.assistant.backend.effort = self.coach_effort
        calls: list[dict[str, Any]] = []
        self.assistant.on_tool = lambda n, a, r: calls.append(
            {"name": n, "args": a, "ok": "error" not in r}
        )
        backend = self.assistant.backend
        usage = getattr(backend, "usage", None)
        before = usage.copy() if usage is not None else None
        try:
            reply = self.assistant.ask(message)
        finally:
            if usage is not None:
                self.last_chat_cost = usage.minus(before).cost(getattr(backend, "model", ""))
        return {"reply": reply, "tools": calls}

    def review(self, samples: int | None = None) -> dict[str, Any]:
        """Review the human's decisions this hand, with a win-chance timeline.

        Runs :func:`~cardsim.assistant.tools.hand_review`: the same worlds and cache as
        the coach's ``review_hand`` tool, so the page's chart and the coach's review give
        the same figures (the page sends the Hint panel's world count to both).

        Parameters
        ----------
        samples : int, optional
            Worlds per decision analysis; also becomes the coach's setting.

        Returns
        -------
        dict
            :func:`~cardsim.analysis.review.review_hand` output.

        Raises
        ------
        ValueError
            If the human has made no decision yet this hand.
        """
        if samples:
            self.session.samples = self._clamp_samples(samples)
        return hand_review(self.session)

    def clear_chat(self) -> None:
        """Forget the coach conversation; the hand and the coach's view of it are kept."""
        if self.assistant is not None:
            self.assistant.reset()


def warm_up(game: WebGame) -> None:
    """Play one throwaway hand with a hint, so numba compiles before the first visitor.

    Parameters
    ----------
    game : WebGame
        A game to use up (it is left finished).
    """
    hinted = False
    while game.state.phase != Phase.DONE:
        moves = game.tracker.legal_moves()
        if not hinted:
            game.hint(10)
            hinted = True
        game.act(moves[0])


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


def _page() -> bytes:
    page = resources.files("cardsim.web").joinpath("static/index.html").read_text("utf-8")
    return page.replace("<!--NAV-->", NAV).encode()


def _plain_nav(active: str) -> str:
    """Return the nav bar for a page outside the game's router, with ``active`` marked."""
    nav = NAV.replace(f'href="{active}"', f'href="{active}" class="active"')
    return nav.replace(" data-spa", "")  # plain links: this page has no router


def _faq_page() -> bytes:
    page = resources.files("cardsim.web").joinpath("static/faq.html").read_text("utf-8")
    return page.replace("<!--NAV-->", _plain_nav("/faq")).encode()


class _Dashboard:
    """The dashboard page, rebuilt only when the set of finished runs changes.

    The page is also saved in ``results_dir/.dashboard-cache/`` with the key it was
    built for, so a restarted server (a hosted machine that stopped when idle) serves it
    at once instead of fitting the player guides again. A folder that cannot be written
    just means no cache.
    """

    CACHE = ".dashboard-cache"

    def __init__(self, results_dir: str) -> None:
        self.results_dir = Path(results_dir)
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
                    nav = _plain_nav("/dashboard")
                    html = render_html(dashboard_data(self.results_dir), nav=nav).encode()
                    if key[1]:  # no runs: nothing worth saving (the folder may not exist)
                        self._save_cache(key, html)
                self.html, self.key = html, key
            return self.html


GATE_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Euchre</title>
<style>body { font: 17px system-ui, -apple-system, "Segoe UI", sans-serif; background: #1d232a;
color: #e2e8f0; display: grid; place-items: center; min-height: 90vh; margin: 0; }
main { max-width: 26em; padding: 24px; text-align: center; } h1 { font-weight: 650; }</style>
</head><body><main><h1>Two-handed euchre</h1>
<p>__MSG__</p></main></body></html>"""

GATE_NO_COOKIE = ("This game is invite-only. Open the invite link you were sent; "
                  "if it stopped working, ask for a new one.")  # fmt: skip
GATE_BAD_LINK = "That invite link is not valid any more. Ask whoever sent it for a new one."

AUTH_COOKIE = "cardsim_auth"
SESSION_COOKIE = "cardsim_sid"
AUTH_DAYS = 90
HTML_PATHS = ("/", "/index.html", "/setup", "/dashboard", "/faq")
COMPUTE_PATHS = ("/api/new", "/api/act", "/api/undo", "/api/bot", "/api/hint", "/api/review")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "::1")

log = logging.getLogger("cardsim.web")


def _csp(nonce: str) -> str:
    return (f"default-src 'self'; script-src 'nonce-{nonce}'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'")  # fmt: skip


def _with_nonce(page: bytes, nonce: str) -> bytes:
    return re.sub(rb"<script(?=[\s>])", b'<script nonce="' + nonce.encode() + b'"', page)


def make_server(
    game: WebGame | SessionStore,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    hosting: HostConfig | None = None,
    results_dir: str | None = None,
) -> ThreadingHTTPServer:
    """Build (but do not start) the HTTP server.

    Parameters
    ----------
    game : WebGame or SessionStore
        One game shared by every visitor (local use), or a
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

    Returns
    -------
    http.server.ThreadingHTTPServer
        Server; call ``serve_forever()``.
    """
    if hosting is None:
        hosting = HostConfig(max_hint_samples=2000, compute_slots=64, detailed_errors=True)
    if isinstance(game, WebGame):
        single = game

        def get_game(sid: str | None) -> tuple[str | None, WebGame]:
            return sid, single

        results_dir = results_dir or game.results_dir
    else:
        get_game = game.get
        results_dir = results_dir or "results"
    dashboard = _Dashboard(results_dir)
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
                self._send(200, _page(), "text/html; charset=utf-8")
            elif path == "/faq":
                self._send(200, _faq_page(), "text/html; charset=utf-8")
            elif path == "/dashboard":
                try:
                    self._send(200, dashboard.page(), "text/html; charset=utf-8")
                except Exception as exc:  # a bad run must not take the game down
                    log.exception("dashboard failed")
                    why = html.escape(str(exc)) if hosting.detailed_errors else "see the log"
                    msg = f"<p>Could not build the dashboard: {why}</p>"
                    self._send(500, (NAV.replace(" data-spa", "") + msg).encode(),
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
                    if path == "/api/chat":
                        # The coach analyzes with the hint's world count and cap, so the
                        # two give the same figures for the same decision.
                        g.session.max_samples = hosting.max_hint_samples
                        samples = body.get("samples")
                        out = self._chat(g, str(body.get("message", "")), body.get("effort"),
                                         int(samples) if samples else None)  # fmt: skip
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
            self, g: WebGame, message: str, effort: Any, samples: int | None
        ) -> dict[str, Any] | None:
            if guard is None:
                return g.chat(message, effort, self._who(), samples)
            who = self._who()
            refused = guard.admit(who, message)
            if refused is not None:
                self._json({"error": refused, "coach_quota": guard.status(who)},
                           HTTPStatus.TOO_MANY_REQUESTS)  # fmt: skip
                return None
            try:
                out = g.chat(message, effort, who, samples)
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
    game: WebGame | SessionStore,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    *,
    hosting: HostConfig | None = None,
    results_dir: str | None = None,
) -> None:
    """Serve the app until interrupted.

    Parameters
    ----------
    game : WebGame or SessionStore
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
    """
    server = make_server(game, host, port, hosting=hosting, results_dir=results_dir)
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
