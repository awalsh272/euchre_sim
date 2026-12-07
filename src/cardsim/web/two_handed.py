"""The two-handed web game: one human against a bot, with hints, the coach and reviews.

:class:`WebGame` holds the true deal, a
:class:`~cardsim.games.euchre.two_handed.tracker.TableTracker` of the human's view (all
the hint and the coach ever see), the match score and a log. :mod:`cardsim.web.server`
serves it over HTTP.
"""

from __future__ import annotations

import copy
import secrets
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from cardsim.analysis.two_handed.advice import advise
from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import EFFORTS, Backend
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.two_handed.tools import TableSession, hand_review
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, PIMCAgent, RulePlayAgent
from cardsim.games.euchre.two_handed.game import (
    CALL_BASE,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedState,
)
from cardsim.games.euchre.two_handed.tracker import TableTracker, parse_bid, parse_card

__all__ = ["BOTS", "BOT_LABELS", "WebGame", "warm_up"]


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
(:func:`~cardsim.games.euchre.two_handed.agents.pick_suit`) at a point count (:func:`call_count`) of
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
            worlds from the position, see :func:`~cardsim.analysis.two_handed.advice.advise`).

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

        Runs :func:`~cardsim.assistant.two_handed.tools.hand_review`: the same worlds and cache as
        the coach's ``review_hand`` tool, so the page's chart and the coach's review give
        the same figures (the page sends the Hint panel's world count to both).

        Parameters
        ----------
        samples : int, optional
            Worlds per decision analysis; also becomes the coach's setting.

        Returns
        -------
        dict
            :func:`~cardsim.analysis.two_handed.review.review_hand` output.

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
