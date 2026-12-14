"""Tracing the coach: one trace per question, for monitoring and replay.

:class:`~cardsim.assistant.agent.Assistant` calls a :class:`Tracer` once per question
(:meth:`Tracer.start`) and reports each model call and tool call to the
:class:`QuestionTrace` it gets back. The trace builds one record per question (the coach
version and fingerprint, model, effort, a hashed player id, the tracked table as the
coach saw it, the message, every model call with its tokens, cost and latency, every
tool call with its arguments and result, and the reply) and hands it to the tracer's
sinks:

* :class:`NullTracer`: records nothing; the default, used by tests and CI.
* :class:`JsonlTracer`: appends each record to a daily file ``YYYY-MM-DD.jsonl``
  (UTC) and deletes files older than ``retention_days``. The source of truth: a record
  holds enough to replay the question exactly.
* :class:`LangfuseTracer`: the same through the Langfuse SDK (built on OpenTelemetry):
  a trace per question, a generation per model call, a tool span per tool call, tagged
  with the coach version, fingerprint, model, effort, read-only flag and kind (the
  trace is named ``coach question`` for a typed question, ``coach review`` for the web
  app's write-up after Review game, tagged ``kind:question`` / ``kind:review``); the session id
  groups a conversation, and generations link to the Langfuse prompt version when the
  coach came from the registry (see :mod:`cardsim.assistant.registry`).
* :class:`CombinedTracer`: several at once (``--trace both``).

Tracing must never break or slow the coach: every sink call is guarded, an error is
logged once and that sink is dropped for the rest of the question. By default player
names never reach a sink: :meth:`Tracer.start` replaces them with a salted hash
(:func:`hash_player`). With ``names=True`` (``CARDSIM_TRACE_NAMES=1`` on the command
line) the invite name itself is the player id, so the Langfuse Users page shows who asked.

Langfuse traces carry an environment (:func:`langfuse_environment`): ``production`` on
the hosted app, ``development`` by default, and the SDK's own ``sdk-experiment`` for eval
uploads, so live play, local testing and evals can be filtered apart.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cardsim.locks import folder_lock

if TYPE_CHECKING:
    from cardsim.assistant.agent import Assistant
    from cardsim.assistant.backends import Reply

__all__ = [
    "TRACE_KINDS",
    "CombinedTracer",
    "JsonlTracer",
    "LangfuseTracer",
    "NullTracer",
    "QuestionTrace",
    "Tracer",
    "hash_player",
    "langfuse_configured",
    "langfuse_environment",
    "load_salt",
    "make_tracer",
]

log = logging.getLogger(__name__)

TRACE_KINDS = ("off", "jsonl", "langfuse", "both")
"""tuple of str: the choices of ``--trace``."""


def hash_player(name: str, salt: str) -> str:
    """Return a salted hash of a player name (16 hex digits).

    Parameters
    ----------
    name : str
        The invite name (or ``"local"``).
    salt : str
        A secret kept with the server's state, so the hash cannot be reversed by
        trying names.

    Returns
    -------
    str
        The player id written to traces.
    """
    import hashlib

    return hashlib.sha256(f"{salt}:{name}".encode()).hexdigest()[:16]


def load_salt(state_dir: str | Path | None = None) -> str:
    """Return the salt for player ids: ``$CARDSIM_TRACE_SALT``, else a file in the state dir.

    The file (``trace_salt``) is created with a random value on first use, so ids stay
    stable across restarts. Without a state dir the salt is random per process.

    Parameters
    ----------
    state_dir : str or Path, optional
        Where the server keeps its state.

    Returns
    -------
    str
        The salt.
    """
    env = os.environ.get("CARDSIM_TRACE_SALT")
    if env:
        return env
    if state_dir is None:
        return secrets.token_hex(16)
    path = Path(state_dir) / "trace_salt"
    try:
        if path.exists():
            return path.read_text().strip()
        path.parent.mkdir(parents=True, exist_ok=True)
        salt = secrets.token_hex(16)
        path.write_text(salt + "\n")
        path.chmod(0o600)
        return salt
    except OSError as exc:
        log.warning("trace salt: cannot use %s (%s); using a per-process salt", path, exc)
        return secrets.token_hex(16)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class _Sink:
    """One tracer's view of one question; every method may raise (the trace guards it)."""

    def model_start(self, index: int) -> None:
        """Note that a model call is about to be made."""

    def model_end(self, call: dict[str, Any]) -> None:
        """Record a finished model call (``call`` as in the record's ``model_calls``)."""

    def tool_start(self, name: str, args: dict[str, Any]) -> None:
        """Note that a tool is about to run."""

    def tool_end(self, call: dict[str, Any]) -> None:
        """Record a finished tool call (``call`` as in the record's ``tool_calls``)."""

    def end(self, record: dict[str, Any]) -> None:
        """Finish the question; ``record`` is complete."""

    def abort(self) -> None:
        """Release what the sink holds after one of its calls failed."""


class QuestionTrace:
    """The trace of one question: builds its record and forwards events to the sinks.

    Never raises: a failing sink is logged and dropped.

    Parameters
    ----------
    info : dict
        The record's opening fields (see :meth:`Tracer.start`).
    sinks : sequence of _Sink
        Where events go.
    usage : Usage, optional
        The backend's running token count, read before and after each model call.
    model : str
        Model id, for pricing.

    Attributes
    ----------
    id : str
        32 hex digits; also the Langfuse trace id, so a JSONL record and its Langfuse
        trace share it.
    record : dict
        The record so far.
    """

    def __init__(
        self,
        info: dict[str, Any],
        sinks: Sequence[_Sink] = (),
        usage: Any = None,
        model: str = "",
    ) -> None:
        self.id = info["id"]
        self.record = {**info, "model_calls": [], "tool_calls": []}
        self.sinks = list(sinks)
        self._usage = usage
        self._model = model
        self._t0 = time.perf_counter()
        self._call_t0 = 0.0
        self._before = None
        self._tool: tuple[str, dict[str, Any], float] | None = None
        self._ended = False

    def _send(self, method: str, *args: Any) -> None:
        for sink in list(self.sinks):
            try:
                getattr(sink, method)(*args)
            except Exception as exc:
                log.warning(
                    "coach tracing: %s.%s failed (%s: %s); dropping it for this question",
                    type(sink).__name__,
                    method,
                    type(exc).__name__,
                    exc,
                )
                self.sinks.remove(sink)
                try:
                    sink.abort()
                except Exception:
                    log.debug("coach tracing: abort failed", exc_info=True)

    def _guard(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            log.warning("coach tracing failed (%s: %s)", type(exc).__name__, exc)

    def model_start(self) -> None:
        """Call before each model call."""

        def go() -> None:
            self._before = self._usage.copy() if self._usage is not None else None
            self._call_t0 = time.perf_counter()
            self._send("model_start", len(self.record["model_calls"]))

        self._guard(go)

    def model_end(self, reply: Reply) -> None:
        """Call after each model call with its reply."""

        def go() -> None:
            call: dict[str, Any] = {
                "index": len(self.record["model_calls"]),
                "latency_s": round(time.perf_counter() - self._call_t0, 3),
                "stop": reply.stop,
                "text": reply.text,
                "tool_calls": [{"name": c.name, "args": c.args} for c in reply.calls],
            }
            if self._usage is not None and self._before is not None:
                used = self._usage.minus(self._before)
                call["usage"] = {"input": used.input, "output": used.output,
                                 "cache_read": used.cache_read,
                                 "cache_write": used.cache_write}  # fmt: skip
                call["cost_usd"] = round(used.cost(self._model), 7)
            self.record["model_calls"].append(call)
            self._send("model_end", call)

        self._guard(go)

    def tool_start(self, name: str, args: dict[str, Any]) -> None:
        """Call before each tool call."""

        def go() -> None:
            self._tool = (name, dict(args), time.perf_counter())
            self._send("tool_start", name, args)

        self._guard(go)

    def tool_end(self, result: dict[str, Any]) -> None:
        """Call after each tool call with its result."""

        def go() -> None:
            name, args, t0 = self._tool or ("?", {}, time.perf_counter())
            call = {"name": name, "args": args, "result": result,
                    "error": result.get("error") if isinstance(result, dict) else None,
                    "latency_s": round(time.perf_counter() - t0, 3)}  # fmt: skip
            self.record["tool_calls"].append(call)
            self._tool = None
            self._send("tool_end", call)

        self._guard(go)

    def end(self, reply: str, stop: str, error: str | None = None) -> None:
        """Call once when the question ends (also when it raised)."""
        if self._ended:
            return
        self._ended = True

        def go() -> None:
            calls = self.record["model_calls"]
            self.record.update(
                reply=reply,
                stop=stop,
                error=error,
                latency_s=round(time.perf_counter() - self._t0, 3),
                cost_usd=round(sum(c.get("cost_usd", 0.0) for c in calls), 7),
                ended=_now(),
            )
            self._send("end", self.record)

        self._guard(go)


class Tracer:
    """Base tracer: builds the question record; subclasses add sinks.

    Parameters
    ----------
    salt : str, optional
        Salt for player ids (:func:`hash_player`); random per process by default.
    names : bool, default False
        Use the invite name itself as the player id instead of its salted hash.
    """

    enabled = True

    def __init__(self, salt: str | None = None, names: bool = False) -> None:
        self.salt = salt or secrets.token_hex(16)
        self.names = names

    def player_id(self, name: str) -> str:
        """Return the id written to traces for a player name (the name, or its hash).

        Parameters
        ----------
        name : str
            The invite name (or ``"local"``).

        Returns
        -------
        str
            The name when :attr:`names` is set, else :func:`hash_player` of it.
        """
        return name if self.names else hash_player(name, self.salt)

    def start(self, assistant: Assistant, message: str) -> QuestionTrace:
        """Open the trace of one question.

        The record starts with ``id``, ``time``, ``coach_version``, ``fingerprint``,
        ``model``, ``effort``, ``read_only``, ``player`` (:meth:`player_id`), ``session``
        (player id plus conversation), ``hand``, ``prompt`` (the Langfuse prompt name and
        version, if any), ``table_before`` (the tracked hand as the coach saw it) and
        ``message``, all read from ``assistant`` and its ``trace_context``.

        Parameters
        ----------
        assistant : Assistant
            The coach being asked.
        message : str
            The player's message.

        Returns
        -------
        QuestionTrace
            Never raises; on an error the trace records nothing.
        """
        try:
            info = self._info(assistant, message)
            sinks = []
            for opener in self._openers():
                try:
                    sink = opener(info)
                except Exception as exc:
                    log.warning("coach tracing: cannot open a trace (%s: %s)",
                                type(exc).__name__, exc)  # fmt: skip
                    continue
                if sink is not None:
                    sinks.append(sink)
            backend = assistant.backend
            return QuestionTrace(info, sinks, getattr(backend, "usage", None),
                                 getattr(backend, "model", "") or "")  # fmt: skip
        except Exception as exc:
            log.warning("coach tracing: cannot start (%s: %s)", type(exc).__name__, exc)
            return QuestionTrace({"id": secrets.token_hex(16)})

    def _info(self, assistant: Assistant, message: str) -> dict[str, Any]:
        ctx = assistant.trace_context
        backend = assistant.backend
        player = self.player_id(str(ctx.get("player", "local")))
        tracker = assistant.session.tracker
        return {
            "id": secrets.token_hex(16),
            "time": _now(),
            "coach_version": assistant.coach.version,
            "fingerprint": assistant.fingerprint(),
            "model": getattr(backend, "model", None),
            "effort": getattr(backend, "effort", None),
            "backend": getattr(backend, "name", None),
            "read_only": assistant.session.read_only,
            "player": player,
            "session": f"{player}-{ctx['conversation']}" if ctx.get("conversation") else None,
            "hand": ctx.get("hand"),
            "prompt": ctx.get("prompt"),
            "kind": str(ctx.get("kind") or "question"),
            "table_before": tracker.to_dict() if tracker is not None else None,
            "message": message,
        }

    def _openers(self) -> list[Callable[[dict[str, Any]], _Sink | None]]:
        return [self._open]

    def _open(self, info: dict[str, Any]) -> _Sink | None:
        return None

    def close(self) -> None:
        """Send anything buffered (call at shutdown)."""


class NullTracer(Tracer):
    """Records nothing (the default)."""

    enabled = False

    def start(self, assistant: Assistant, message: str) -> QuestionTrace:
        """Return a trace that records nothing."""
        return QuestionTrace({"id": ""})


class _JsonlSink(_Sink):
    def __init__(self, tracer: JsonlTracer) -> None:
        self.tracer = tracer

    def end(self, record: dict[str, Any]) -> None:
        self.tracer.write(record)


class JsonlTracer(Tracer):
    """Append one JSON record per question to a daily file.

    Parameters
    ----------
    folder : str or Path
        Where the files go (hosted: ``/data/coach_traces``).
    retention_days : int, default 90
        Files older than this are deleted (checked once a day).
    salt : str, optional
        Salt for player ids.
    names : bool, default False
        Write invite names instead of hashed ids.
    lock_timeout : float, default 1.0
        Seconds to wait for the folder's ``flock`` (held by ``cardsim data redact``);
        past it the record is written anyway and a warning logged.
    """

    def __init__(self, folder: str | Path, retention_days: int = 90, salt: str | None = None,
                 names: bool = False, lock_timeout: float = 1.0) -> None:  # fmt: skip
        super().__init__(salt, names)
        self.folder = Path(folder)
        self.retention_days = retention_days
        self.lock_timeout = lock_timeout
        self._lock = threading.Lock()
        self._pruned = ""

    def _open(self, info: dict[str, Any]) -> _Sink:
        return _JsonlSink(self)

    def path_for(self, day: str) -> Path:
        """Return the file of a UTC day (``YYYY-MM-DD``)."""
        return self.folder / f"{day}.jsonl"

    def write(self, record: dict[str, Any]) -> None:
        """Append a record to today's file (and prune old files once a day)."""
        line = json.dumps(record, default=str, ensure_ascii=False) + "\n"
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            with folder_lock(self.folder, self.lock_timeout) as held:
                if not held:
                    log.warning("coach tracing: %s is locked (data redact running?); "
                                "writing anyway", self.folder)  # fmt: skip
                with self.path_for(today).open("a", encoding="utf-8") as f:
                    f.write(line)
            if self._pruned != today:
                self._pruned = today
                self.prune()

    def prune(self, now: datetime | None = None) -> list[Path]:
        """Delete files older than ``retention_days``; return what was deleted."""
        cutoff = ((now or datetime.now(UTC)) - timedelta(days=self.retention_days)).date()
        gone = []
        for p in self.folder.glob("*.jsonl"):
            try:
                day = datetime.strptime(p.stem, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < cutoff:
                p.unlink(missing_ok=True)
                gone.append(p)
        return gone


def langfuse_configured() -> bool:
    """Whether the Langfuse keys are in the environment."""
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def langfuse_environment() -> str:
    """Return the Langfuse environment: ``$LANGFUSE_TRACING_ENVIRONMENT``, else ``development``.

    The hosted app sets ``production`` (``fly.toml``), so local runs never mix with
    friends' play. Eval uploads go through the SDK's experiment runner, which tags its
    traces ``sdk-experiment`` whatever this says.

    Returns
    -------
    str
        The environment name.
    """
    return os.environ.get("LANGFUSE_TRACING_ENVIRONMENT") or "development"


def langfuse_client(**kwargs: Any) -> Any:
    """Build a Langfuse client from the ``LANGFUSE_*`` environment variables.

    The keys are ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``; the server is
    ``LANGFUSE_BASE_URL`` (the SDK also reads the older ``LANGFUSE_HOST``, and defaults
    to the EU cloud when neither is set).

    Parameters
    ----------
    **kwargs
        Passed to ``langfuse.Langfuse`` (default request timeout 5 s, environment
        :func:`langfuse_environment`).

    Returns
    -------
    langfuse.Langfuse
        The client.

    Raises
    ------
    RuntimeError
        If the package is missing (``uv sync --extra trace``) or the keys are not set.
    """
    try:
        from langfuse import Langfuse
    except ImportError as exc:
        raise RuntimeError("the 'langfuse' package is needed; install it with "
                           "`uv sync --extra trace`") from exc  # fmt: skip
    if not langfuse_configured():
        raise RuntimeError("set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL "
                           "(or LANGFUSE_HOST) to use Langfuse")  # fmt: skip
    from langfuse import is_langfuse_span

    kwargs.setdefault("timeout", 5)
    kwargs.setdefault("environment", langfuse_environment())
    # Only our own spans: the Anthropic SDK emits its own GenAI spans, which would
    # count every model call (and its cost) twice next to our generations.
    kwargs.setdefault("should_export_span", is_langfuse_span)
    return Langfuse(**kwargs)


def _short(value: Any, n: int = 200) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    return s[:n]


class _LangfuseSink(_Sink):
    def __init__(self, tracer: LangfuseTracer, info: dict[str, Any]) -> None:
        from contextlib import ExitStack

        self.info = info
        self.stack = ExitStack()
        try:
            self._open(tracer)
        except BaseException:
            self.stack.close()
            raise
        self.gen: Any = None
        self.tool: Any = None

    def _open(self, tracer: LangfuseTracer) -> None:
        info = self.info
        client = tracer.client
        kind = info.get("kind", "question")
        name = "coach review" if kind == "review" else "coach question"
        self.root = self.stack.enter_context(
            client.start_as_current_observation(
                trace_context={"trace_id": info["id"]},
                name=name,
                as_type="agent",
                input={"message": info["message"]},
                metadata={"table_before": info["table_before"], "hand": info["hand"], "kind": kind},
                version=info["coach_version"],
            )
        )
        attrs: dict[str, Any] = {
            "user_id": info["player"],
            "tags": [
                f"coach_version:{info['coach_version']}",
                f"fingerprint:{info['fingerprint']}",
                f"model:{info['model']}",
                f"effort:{info['effort']}",
                "read_only" if info["read_only"] else "recording",
                f"kind:{kind}",
            ],
            "metadata": {
                k: _short(info.get(k, kind))
                for k in ("coach_version", "fingerprint", "model", "effort", "read_only", "kind")
            },
            "version": info["coach_version"],
            "trace_name": name,
        }
        if info.get("session"):
            attrs["session_id"] = info["session"]
        if info.get("prompt"):
            attrs["prompt"] = info["prompt"]
        self.stack.enter_context(tracer.propagate(**attrs))

    def model_start(self, index: int) -> None:
        self.gen = self.root.start_observation(
            name=f"model call {index + 1}",
            as_type="generation",
            model=self.info["model"],
            model_parameters={"effort": self.info["effort"]} if self.info["effort"] else None,
        )

    def model_end(self, call: dict[str, Any]) -> None:
        if self.gen is None:
            return
        u = call.get("usage")
        self.gen.update(
            output={"text": call["text"], "tool_calls": call["tool_calls"]},
            usage_details={"input": u["input"], "output": u["output"],
                           "cache_read_input_tokens": u["cache_read"],
                           "cache_creation_input_tokens": u["cache_write"]} if u else None,
            cost_details={"total": call["cost_usd"]} if "cost_usd" in call else None,
            metadata={"stop": call["stop"], "latency_s": call["latency_s"]},
        )  # fmt: skip
        self.gen.end()
        self.gen = None

    def tool_start(self, name: str, args: dict[str, Any]) -> None:
        self.tool = self.root.start_observation(name=name, as_type="tool", input=args)

    def tool_end(self, call: dict[str, Any]) -> None:
        if self.tool is None:
            return
        err = call["error"]
        self.tool.update(output=call["result"], level="ERROR" if err else None,
                         status_message=str(err) if err else None)  # fmt: skip
        self.tool.end()
        self.tool = None

    def end(self, record: dict[str, Any]) -> None:
        try:
            for open_obs in (self.gen, self.tool):
                if open_obs is not None:
                    open_obs.end()
            self.root.update(
                output={"reply": record["reply"]},
                metadata={"stop": record["stop"], "error": record["error"],
                          "cost_usd": record["cost_usd"], "latency_s": record["latency_s"]},
                level="ERROR" if record["error"] else None,
                status_message=record["error"],
            )  # fmt: skip
        finally:
            self.stack.close()

    def abort(self) -> None:
        try:
            for open_obs in (self.gen, self.tool):
                if open_obs is not None:
                    open_obs.end()
        finally:
            self.stack.close()


class LangfuseTracer(Tracer):
    """Send each question to Langfuse as a trace (built on OpenTelemetry).

    The SDK batches and sends in a background thread, so a question does not wait for
    the network.

    Parameters
    ----------
    client : langfuse.Langfuse, optional
        Client to use (default: :func:`langfuse_client`, from the environment).
    salt : str, optional
        Salt for player ids.
    propagate : callable, optional
        ``langfuse.propagate_attributes`` or a stand-in (tests).
    names : bool, default False
        Send invite names as the Langfuse user id instead of hashed ids.
    """

    def __init__(self, client: Any = None, salt: str | None = None,
                 propagate: Callable[..., Any] | None = None,
                 names: bool = False) -> None:  # fmt: skip
        super().__init__(salt, names)
        self.client = client if client is not None else langfuse_client()
        if propagate is None:
            from langfuse import propagate_attributes as propagate
        self.propagate = propagate

    def _open(self, info: dict[str, Any]) -> _Sink:
        return _LangfuseSink(self, info)

    def close(self) -> None:
        """Flush buffered spans."""
        try:
            self.client.flush()
        except Exception as exc:
            log.warning("coach tracing: Langfuse flush failed (%s)", exc)


class CombinedTracer(Tracer):
    """Several tracers at once, sharing one record and one salt.

    Parameters
    ----------
    tracers : sequence of Tracer
        The tracers.
    salt : str, optional
        Salt for player ids (overrides theirs).
    names : bool, default False
        Invite names instead of hashed ids (overrides theirs).
    """

    def __init__(self, tracers: Sequence[Tracer], salt: str | None = None,
                 names: bool = False) -> None:  # fmt: skip
        super().__init__(salt, names)
        self.tracers = list(tracers)

    def _openers(self) -> list[Callable[[dict[str, Any]], _Sink | None]]:
        return [o for t in self.tracers for o in t._openers()]

    def close(self) -> None:
        """Close every tracer."""
        for t in self.tracers:
            t.close()


def make_tracer(
    kind: str = "off",
    *,
    folder: str | Path | None = None,
    salt: str | None = None,
    names: bool = False,
) -> Tracer:
    """Build the tracer for ``--trace``.

    Parameters
    ----------
    kind : {"off", "jsonl", "langfuse", "both"}
        Which sinks.
    folder : str or Path, optional
        Folder of the JSONL files (needed for ``jsonl`` and ``both``).
    salt : str, optional
        Salt for player ids.
    names : bool, default False
        Player ids are the invite names, not salted hashes.

    Returns
    -------
    Tracer
        The tracer.

    Raises
    ------
    ValueError
        On an unknown kind or a missing folder.
    RuntimeError
        If ``kind="langfuse"`` but Langfuse is not installed or not configured. With
        ``"both"`` that only logs a warning and returns the JSONL tracer.
    """
    if kind not in TRACE_KINDS:
        raise ValueError(f"unknown trace kind {kind!r}; choose from {TRACE_KINDS}")
    if kind == "off":
        return NullTracer()
    tracers: list[Tracer] = []
    if kind in ("jsonl", "both"):
        if folder is None:
            raise ValueError("JSONL tracing needs a folder")
        tracers.append(JsonlTracer(folder, salt=salt, names=names))
    if kind == "langfuse":
        tracers.append(LangfuseTracer(salt=salt, names=names))
    elif kind == "both":
        try:
            tracers.append(LangfuseTracer(salt=salt, names=names))
        except RuntimeError as exc:
            # The JSONL log is the source of truth: keep it and start without Langfuse.
            log.warning("coach tracing: JSONL only, Langfuse is unavailable (%s)", exc)
    return tracers[0] if len(tracers) == 1 else CombinedTracer(tracers, salt=salt, names=names)
