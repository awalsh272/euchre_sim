"""The player-assistant agent: a chat model with the euchre analysis tools.

:class:`Assistant` runs the tool-use loop. The user asks in plain language; the model
records events, calls the analysis, and explains the answer. Numbers always come from
the tools, never from the model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from cardsim.assistant.backends import Backend
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.tracing import NullTracer, QuestionTrace, Tracer
from cardsim.assistant.two_handed.tools import TableSession, run_tool, tool_specs

__all__ = ["SYSTEM_PROMPT", "Assistant"]

SYSTEM_PROMPT = CoachConfig.load().system
"""str: the default coach version's system prompt, with an ``{extra}`` slot (kept for
callers that format it themselves; prompts live in versioned coach configs, see
:mod:`cardsim.assistant.coaches`)."""

STEP_LIMIT_REPLY = "(stopped: too many tool calls for one message; try asking more specifically)"


class Assistant:
    """Chat assistant over a :class:`TableSession`.

    Parameters
    ----------
    session : TableSession
        Tracked hand and analysis settings.
    backend : Backend
        Chat model.
    coach : CoachConfig, optional
        Coach version: its system prompt and step limit (default: the default
        version). Its model and effort are not applied here: the backend already has
        them (see :func:`cardsim.assistant.evals.backend_for`).
    max_steps : int, optional
        Model calls allowed per user message (guards against loops); default the
        coach's ``max_steps``.
    on_tool : callable, optional
        Called as ``on_tool(name, args, result)`` after every tool call (for progress
        display or logging).
    tracer : Tracer, optional
        Traces every question (default :class:`~cardsim.assistant.tracing.NullTracer`).

    Attributes
    ----------
    last_stop : str
        How the last :meth:`ask` ended: ``"end"`` (answered), ``"refusal"`` or
        ``"step_limit"``.
    last_model_calls : int
        Model calls the last :meth:`ask` made.
    last_trace_id : str
        Id of the last question's trace (empty when not traced).
    trace_context : dict
        What the tracer cannot know: ``player`` (a name, hashed by the tracer),
        ``conversation``, ``hand`` and ``prompt`` (Langfuse prompt name and version).
    """

    def __init__(
        self,
        session: TableSession,
        backend: Backend,
        *,
        coach: CoachConfig | None = None,
        max_steps: int | None = None,
        on_tool: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.session = session
        self.backend = backend
        self.coach = coach or CoachConfig.load()
        self.max_steps = max_steps or self.coach.max_steps
        self.on_tool = on_tool
        self.tracer = tracer or NullTracer()
        self.trace_context: dict[str, Any] = {}
        self.last_trace_id = ""
        self.last_stop = ""
        self.last_model_calls = 0
        self.reset()

    def reset(self) -> None:
        """Forget the conversation (the tracked hand is kept)."""
        read_only = self.session.read_only
        self.session.explain = self.coach.explain
        self.session.explain_play = self.coach.explain_play
        self.backend.reset(self.coach.system_prompt(read_only), tool_specs(read_only))

    def fingerprint(self) -> str:
        """Return the coach fingerprint as run.

        The version's config with the backend's model and effort and this step limit
        (see :meth:`CoachConfig.fingerprint`).
        """
        return self.coach.fingerprint(
            model=getattr(self.backend, "model", None),
            effort=getattr(self.backend, "effort", None),
            max_steps=self.max_steps,
        )

    def ask(self, text: str) -> str:
        """Send one user message and run tools until the model answers.

        Parameters
        ----------
        text : str
            The player's message.

        Returns
        -------
        str
            The model's answer.
        """
        trace = self.tracer.start(self, text)
        self.last_trace_id = trace.id
        try:
            answer = self._ask(text, trace)
        except BaseException as exc:
            trace.end("", "error", f"{type(exc).__name__}: {exc}")
            raise
        trace.end(answer, self.last_stop)
        return answer

    def _ask(self, text: str, trace: QuestionTrace) -> str:
        if self.coach.bid_guard:
            self.session.player_message = text
        self.backend.add_user(text)
        self.last_model_calls = 0
        for _ in range(self.max_steps):
            trace.model_start()
            reply = self.backend.complete()
            trace.model_end(reply)
            self.last_model_calls += 1
            if not reply.calls:
                self.last_stop = "refusal" if reply.stop == "refusal" else "end"
                return reply.text.strip()
            results = []
            for call in reply.calls:
                trace.tool_start(call.name, call.args)
                if call.bad_args is not None:
                    result: dict[str, Any] = {
                        "error": f"arguments were not a JSON object: {call.bad_args[:200]}"
                    }
                else:
                    result = run_tool(self.session, call.name, call.args)
                trace.tool_end(result)
                if self.on_tool:
                    self.on_tool(call.name, call.args, result)
                results.append((call, json.dumps(result, default=str), "error" in result))
            self.backend.add_tool_results(results)
        self.last_stop = "step_limit"
        return STEP_LIMIT_REPLY
