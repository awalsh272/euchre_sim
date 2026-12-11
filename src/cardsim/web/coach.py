"""The coach chat shared by every variant's web game.

:class:`CoachChat` holds the coach conversation of one web game: the backend factory,
the version chosen when the conversation starts (a
:class:`~cardsim.assistant.registry.CoachSource` for the variant's coach line), the
tracer, the reasoning effort, and the :class:`~cardsim.assistant.agent.Assistant` built
on the first message. The two-handed :class:`~cardsim.web.two_handed.WebGame` and the
four-handed :class:`~cardsim.web.four_handed.FourHandedWebGame` both mix it in; each
sets ``session`` (its coach session, which follows the game's tracker) and
``hand_no``.

A chat message is one of :data:`CHAT_KINDS`: a ``"question"`` the player typed, or the
``"review"`` write-up the page asks for after Review game. The page says which (the
``kind`` field of ``/api/chat``); the server never guesses from the text. A write-up is
asked with the server's own :data:`REVIEW_PROMPT`, once per Review game click, and is
logged and traced as its own kind.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from typing import Any

from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import EFFORTS, Backend
from cardsim.assistant.coaches import CoachConfig

__all__ = ["CHAT_KINDS", "REVIEW_PROMPT", "CoachChat"]

CHAT_KINDS = ("question", "review")
"""tuple of str: kinds of coach message: typed by the player, or the review write-up."""

REVIEW_PROMPT = (
    "Review the hand I just played: my best and worst moves, an overall assessment and advice."
)
"""str: The message of a review write-up (the page shows the same text)."""


class CoachChat:
    """The coach conversation of a web game (a mixin).

    Attributes
    ----------
    session : TableSession or FourHandedSession
        Set by the game: the coach's read-only view of the hand.
    assistant : Assistant or None
        The conversation, built on the first message.
    assistant_error : str or None
        Why the coach could not start, if it could not.
    last_chat_cost : float
        What the last question cost in US dollars.
    """

    session: Any
    hand_no: int

    def _init_coach(
        self,
        *,
        line: str,
        backend_factory: Callable[..., Backend] | None,
        coach_effort: str | None,
        coach_max_steps: int,
        lock_effort: bool,
        coach_source: Any,
        tracer: Any,
    ) -> None:
        """Set up the coach (no model call until the first message).

        Parameters
        ----------
        line : str
            The coach line (its default version gives the default effort).
        backend_factory : callable or None
            Returns a chat backend (called with the chosen
            :class:`~cardsim.assistant.coaches.CoachConfig` when ``coach_source`` is
            set); ``None`` turns the coach off.
        coach_effort : str or None
            Reasoning effort; default the coach version's own.
        coach_max_steps : int
            Model calls per question.
        lock_effort : bool
            Ignore effort changes from the page.
        coach_source : CoachSource or None
            Picks the version when the conversation starts.
        tracer : Tracer or None
            Traces every question.

        Raises
        ------
        ValueError
            If the effort is unknown.
        """
        self.backend_factory = backend_factory
        self._effort_from_coach = coach_effort is None
        coach_effort = coach_effort or CoachConfig.load(line=line).effort
        if coach_effort not in EFFORTS:
            raise ValueError(f"unknown effort {coach_effort!r}; choose from {EFFORTS}")
        self.coach_effort = coach_effort
        self.coach_source = coach_source
        self.tracer = tracer
        self.game_id = secrets.token_hex(6)
        self.coach_max_steps = coach_max_steps
        self.lock_effort = lock_effort
        self.last_chat_cost = 0.0
        self.assistant: Assistant | None = None
        self.assistant_error: str | None = None
        self._review_pending = False

    def _coach_view(self) -> dict[str, Any]:
        """Return the view fields about the coach."""
        return {"coach": self.backend_factory is not None, "coach_error": self.assistant_error,
                "coach_effort": self.coach_effort,
                "coach_effort_locked": self.lock_effort}  # fmt: skip

    def _reset_coach(self) -> None:
        """Restart the conversation (after a new hand, an undo or a resumed hand)."""
        self._review_pending = False
        if self.assistant is not None:
            self.assistant.reset()

    def _review_done(self) -> None:
        """Note a Review game click: it allows one review write-up (``kind="review"``)."""
        self._review_pending = True

    def _clamp_samples(self, samples: int | None) -> int:
        raise NotImplementedError

    def chat(
        self,
        message: str,
        effort: str | None = None,
        player: str | None = None,
        samples: int | None = None,
        kind: str = "question",
    ) -> dict[str, Any]:
        """Ask the coach; returns ``reply`` and the ``tools`` it called.

        Parameters
        ----------
        message : str
            The player's question (ignored for a review write-up, which asks
            :data:`REVIEW_PROMPT`).
        effort : str, optional
            New reasoning effort for this and later messages (one of
            :data:`~cardsim.assistant.backends.EFFORTS`; Anthropic backends only).
            Ignored when ``lock_effort`` is set.
        player : str, optional
            Who asked (an invite name; traces keep only a salted hash of it).
        samples : int, optional
            Worlds per analysis for this and later messages: the page sends the Hint
            panel's setting, so the coach's figures match the hint's (both draw their
            worlds from the position).
        kind : {"question", "review"}, default "question"
            A typed question, or the write-up the page asks for after Review game. A
            write-up is logged in the hand record's ``coach_reviews`` (questions in
            ``coach``) and traced with ``kind: "review"``; it needs a Review game
            click since the last write-up (one write-up per click).

        Afterwards :attr:`last_chat_cost` holds what the question cost in US dollars
        (from the backend's token counts; 0 if it reports none), even if it failed.

        Raises
        ------
        ValueError
            If ``effort`` or ``kind`` is unknown, or a write-up is asked without a
            Review game click before it.
        RuntimeError
            If no coach is configured or its backend cannot be built.
        """
        self.last_chat_cost = 0.0
        if kind not in CHAT_KINDS:
            raise ValueError(f"unknown chat kind {kind!r}; choose from {CHAT_KINDS}")
        if kind == "review":
            if not self._review_pending:
                raise ValueError("a review write-up needs Review game first")
            self._review_pending = False
            message = REVIEW_PROMPT
        note = getattr(self, "_log_help", None)
        if note is not None:  # the hand log notes when the coach was asked
            note("coach_review" if kind == "review" else "coach")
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
        self.assistant.trace_context.update(player=player or "local", hand=self.hand_no,
                                            kind=kind)  # fmt: skip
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

    def clear_chat(self) -> None:
        """Forget the coach conversation; the hand and the coach's view of it are kept."""
        self._reset_coach()
