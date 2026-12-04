"""Chat-model backends for the assistant.

A backend keeps the conversation in its provider's own message format and exposes
four steps: :meth:`~Backend.reset`, :meth:`~Backend.add_user`,
:meth:`~Backend.complete` (one model call; the reply is appended to the history) and
:meth:`~Backend.add_tool_results`. The agent loop in :mod:`cardsim.assistant.agent`
drives them, so every backend gets the same tools and the same loop.

* :class:`AnthropicBackend`: Claude through the official ``anthropic`` SDK.
  Default model ``claude-haiku-5-5`` (the cheapest current Claude model) at low effort.
* :class:`OpenAICompatBackend`: any OpenAI-compatible chat endpoint through the
  ``openai`` SDK: a local Ollama server (free), OpenRouter, vLLM, LM Studio, ...
* :class:`ScriptedBackend`: replays a fixed script; for tests and demos, no network.

The SDKs are optional (``uv sync --extra agent``) and imported only when a backend
is built.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "BACKENDS",
    "DEFAULT_ANTHROPIC_MODEL",
    "EFFORTS",
    "PRICES",
    "AnthropicBackend",
    "Backend",
    "OpenAICompatBackend",
    "Reply",
    "ScriptedBackend",
    "ToolCall",
    "Usage",
    "make_backend",
    "trim_history",
]

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_OPENAI_BASE_URL = "http://localhost:11434/v1"  # Ollama
DEFAULT_OPENAI_MODEL = "llama3.1"

PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-fable-5-2": (8.00, 40.00),
}
"""dict: Claude model -> (input, output) US dollars per million tokens, first-party API
rates as of 2026-11. Cache reads cost 0.1x the input rate and cache writes 1.25x.
Haiku 5.5 charges more for prompts over 100K tokens; the coach's prompts are far below
that. A model not listed is priced at :data:`UNKNOWN_PRICE`, so a budget errs on the
safe side."""

UNKNOWN_PRICE = (10.00, 50.00)


@dataclass
class Usage:
    """Tokens used by a backend so far (summed over calls)."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    calls: int = 0

    def add(self, other: Usage) -> None:
        """Add another count to this one."""
        self.input += other.input
        self.output += other.output
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write
        self.calls += other.calls

    def minus(self, earlier: Usage) -> Usage:
        """Return the tokens used since ``earlier`` (a copy taken before)."""
        return Usage(self.input - earlier.input, self.output - earlier.output,
                     self.cache_read - earlier.cache_read,
                     self.cache_write - earlier.cache_write,
                     self.calls - earlier.calls)  # fmt: skip

    def copy(self) -> Usage:
        """Return a copy."""
        return Usage(self.input, self.output, self.cache_read, self.cache_write, self.calls)

    def cost(self, model: str) -> float:
        """Return the cost in US dollars at ``model``'s rates (see :data:`PRICES`)."""
        pin, pout = PRICES.get(model, UNKNOWN_PRICE)
        return (pin * (self.input + 0.1 * self.cache_read + 1.25 * self.cache_write)
                + pout * self.output) / 1e6  # fmt: skip


def trim_history(messages: list[dict[str, Any]], turns: int | None, start: int = 0) -> None:
    """Drop the oldest questions so at most ``turns`` remain, before a new one is added.

    A question is a user message whose content is plain text (tool results are lists
    or have another role), so a cut never splits a tool call from its result.

    Parameters
    ----------
    messages : list of dict
        Conversation, changed in place.
    turns : int or None
        Questions to keep (counting the one about to be added); ``None`` keeps all.
    start : int, default 0
        Messages before this index (a system message) are always kept.
    """
    if turns is None:
        return
    asks = [
        i
        for i in range(start, len(messages))
        if messages[i].get("role") == "user" and isinstance(messages[i].get("content"), str)
    ]
    excess = len(asks) - (turns - 1)
    if excess > 0:
        cut = asks[excess] if excess < len(asks) else len(messages)
        del messages[start:cut]


@dataclass
class ToolCall:
    """One tool call requested by the model."""

    id: str
    name: str
    args: dict[str, Any]
    bad_args: str | None = None  # set when the arguments were not valid JSON


@dataclass
class Reply:
    """One model response: its text and any tool calls."""

    text: str
    calls: list[ToolCall] = field(default_factory=list)
    stop: str = "end"


class Backend(Protocol):
    """Interface the agent loop uses."""

    name: str

    def reset(self, system: str, tools: list[dict[str, Any]]) -> None:
        """Start a new conversation with this system prompt and tools."""
        ...

    def add_user(self, text: str) -> None:
        """Append a user message."""
        ...

    def complete(self) -> Reply:
        """Call the model once; append and return its reply."""
        ...

    def add_tool_results(self, results: Sequence[tuple[ToolCall, str, bool]]) -> None:
        """Append results ``(call, content, is_error)`` for the last reply's calls."""
        ...


def _missing(pkg: str) -> RuntimeError:
    return RuntimeError(
        f"the {pkg!r} package is needed for this backend; install it with `uv sync --extra agent`"
    )


class AnthropicBackend:
    """Claude via the Anthropic Messages API, with a manual tool-use loop.

    Parameters
    ----------
    model : str, default "claude-haiku-5-5"
        Claude model id.
    effort : str, default "low"
        ``output_config.effort``; low keeps thinking (and cost) small.
    max_tokens : int, default 8000
        Output cap per call (thinking included).
    max_history_turns : int, optional
        Keep only this many of the latest questions (and their answers) in the
        conversation; ``None`` keeps everything. Each call resends the history, so this
        bounds the cost of a long chat.
    client : anthropic.Anthropic, optional
        Client to use; by default one is built from the environment
        (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).
    """

    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        *,
        effort: str = "low",
        max_tokens: int = 8000,
        max_history_turns: int | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise _missing("anthropic") from exc
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_history_turns = max_history_turns
        self.usage = Usage()
        self.system = ""
        self.tools: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []

    def reset(self, system: str, tools: list[dict[str, Any]]) -> None:  # noqa: D102
        self.system = system
        self.tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]
        self.messages = []

    def add_user(self, text: str) -> None:  # noqa: D102
        trim_history(self.messages, self.max_history_turns)
        self.messages.append({"role": "user", "content": text})

    def complete(self) -> Reply:  # noqa: D102
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        u = getattr(resp, "usage", None)
        self.usage.add(Usage(getattr(u, "input_tokens", 0) or 0,
                             getattr(u, "output_tokens", 0) or 0,
                             getattr(u, "cache_read_input_tokens", 0) or 0,
                             getattr(u, "cache_creation_input_tokens", 0) or 0, 1))  # fmt: skip
        # Keep every block (thinking included) unchanged for the next request.
        self.messages.append({"role": "assistant", "content": resp.content})
        text = "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason == "refusal":
            return Reply(text or "(the model declined to answer)", stop="refusal")
        if resp.stop_reason == "max_tokens":
            return Reply(text or "(the reply was cut off; try a shorter question)",
                         stop="max_tokens")  # fmt: skip
        calls = [
            ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"
        ]
        return Reply(text, calls, "tool_use" if calls else "end")

    def add_tool_results(self, results: Sequence[tuple[ToolCall, str, bool]]) -> None:  # noqa: D102
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": c.id,
                        "content": content,
                        "is_error": err,
                    }
                    for c, content, err in results
                ],
            }
        )


class OpenAICompatBackend:
    """Any OpenAI-compatible chat-completions endpoint with function calling.

    Parameters
    ----------
    model : str, optional
        Model name on the endpoint (default ``$OPENAI_MODEL`` or ``llama3.1``).
    base_url : str, optional
        Endpoint (default ``$OPENAI_BASE_URL`` or a local Ollama server,
        ``http://localhost:11434/v1``). OpenRouter: ``https://openrouter.ai/api/v1``.
    api_key : str, optional
        Key (default ``$OPENAI_API_KEY``; local servers accept any value).
    max_history_turns : int, optional
        As for :class:`AnthropicBackend`.
    client : openai.OpenAI, optional
        Client to use instead of building one.
    """

    name = "openai"

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        max_history_turns: int | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            try:
                import openai
            except ImportError as exc:
                raise _missing("openai") from exc
            client = openai.OpenAI(
                base_url=base_url or os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
                api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-needed"),
            )
        self.client = client
        self.model = model or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.max_history_turns = max_history_turns
        self.usage = Usage()
        self.tools: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []

    def reset(self, system: str, tools: list[dict[str, Any]]) -> None:  # noqa: D102
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]
        self.messages = [{"role": "system", "content": system}]

    def add_user(self, text: str) -> None:  # noqa: D102
        trim_history(self.messages, self.max_history_turns, start=1)
        self.messages.append({"role": "user", "content": text})

    def complete(self) -> Reply:  # noqa: D102
        resp = self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=self.tools
        )
        u = getattr(resp, "usage", None)
        self.usage.add(Usage(getattr(u, "prompt_tokens", 0) or 0,
                             getattr(u, "completion_tokens", 0) or 0, calls=1))  # fmt: skip
        msg = resp.choices[0].message
        calls: list[ToolCall] = []
        raw_calls = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            try:
                args = json.loads(raw)
                bad = None if isinstance(args, dict) else raw
            except json.JSONDecodeError:
                args, bad = {}, raw
            calls.append(ToolCall(tc.id, tc.function.name, args if not bad else {}, bad))
            fn = {"name": tc.function.name, "arguments": raw}
            raw_calls.append({"id": tc.id, "type": "function", "function": fn})
        entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if raw_calls:
            entry["tool_calls"] = raw_calls
        self.messages.append(entry)
        return Reply(msg.content or "", calls, "tool_use" if calls else "end")

    def add_tool_results(self, results: Sequence[tuple[ToolCall, str, bool]]) -> None:  # noqa: D102
        for c, content, _err in results:
            self.messages.append({"role": "tool", "tool_call_id": c.id, "content": content})


class ScriptedBackend:
    """Replay a fixed script instead of calling a model (tests and offline demos).

    Parameters
    ----------
    script : sequence
        One entry per model call: a string is a final text reply; a list of
        ``(tool_name, args)`` pairs is a reply that calls those tools.
    usage_per_call : Usage, optional
        Tokens to count for every call (tests of spending limits); default none.
    model : str, default "scripted"
        Model name used to price :attr:`usage` (see :data:`PRICES`).
    """

    name = "scripted"

    def __init__(
        self,
        script: Sequence[str | list[tuple[str, dict[str, Any]]]],
        *,
        usage_per_call: Usage | None = None,
        model: str = "scripted",
    ) -> None:
        self.script = list(script)
        self.usage = Usage()
        self.usage_per_call = usage_per_call
        self.model = model
        self.system = ""
        self.tools: list[dict[str, Any]] = []
        self.transcript: list[tuple[str, Any]] = []
        self._n = 0

    def reset(self, system: str, tools: list[dict[str, Any]]) -> None:  # noqa: D102
        self.system, self.tools, self.transcript = system, tools, []

    def add_user(self, text: str) -> None:  # noqa: D102
        self.transcript.append(("user", text))

    def complete(self) -> Reply:  # noqa: D102
        self.usage.add(self.usage_per_call or Usage(calls=1))
        if not self.script:
            return Reply("(script finished)")
        step = self.script.pop(0)
        if isinstance(step, str):
            self.transcript.append(("assistant", step))
            return Reply(step)
        calls = []
        for name, args in step:
            self._n += 1
            calls.append(ToolCall(f"call_{self._n}", name, dict(args)))
        self.transcript.append(("calls", [(c.name, c.args) for c in calls]))
        return Reply("", calls, "tool_use")

    def add_tool_results(self, results: Sequence[tuple[ToolCall, str, bool]]) -> None:  # noqa: D102
        for c, content, err in results:
            self.transcript.append(("result", (c.name, json.loads(content), err)))


BACKENDS = ("anthropic", "openai")
EFFORTS = ("low", "medium", "high", "max")
"""tuple of str: reasoning effort levels for the Anthropic backend (more = slower, dearer)."""


def make_backend(
    kind: str = "anthropic",
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    effort: str | None = None,
    max_tokens: int | None = None,
    max_history_turns: int | None = None,
) -> Backend:
    """Build a backend by name.

    Parameters
    ----------
    kind : {"anthropic", "openai"}
        Provider.
    model : str, optional
        Model id (default per backend).
    base_url : str, optional
        Endpoint for ``openai``.
    api_key : str, optional
        Key for ``openai`` (Anthropic reads its credentials from the environment).
    effort : str, optional
        Reasoning effort for ``anthropic``, one of :data:`EFFORTS` (default
        ``"low"``). Ignored by ``openai``.
    max_tokens : int, optional
        Output cap per call for ``anthropic`` (default 8000).
    max_history_turns : int, optional
        Questions kept in the conversation (default: all).

    Returns
    -------
    Backend
        Ready-to-use backend.
    """
    if effort is not None and effort not in EFFORTS:
        raise ValueError(f"unknown effort {effort!r}; choose from {EFFORTS}")
    if kind == "anthropic":
        return AnthropicBackend(model or DEFAULT_ANTHROPIC_MODEL, effort=effort or "low",
                                max_tokens=max_tokens or 8000,
                                max_history_turns=max_history_turns)  # fmt: skip
    if kind == "openai":
        return OpenAICompatBackend(model, base_url=base_url, api_key=api_key,
                                   max_history_turns=max_history_turns)  # fmt: skip
    raise ValueError(f"unknown backend {kind!r}; choose from {BACKENDS}")
