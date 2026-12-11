"""Langfuse prompt management as the coach registry, and the hosted app's coach choice.

Coach configs live in git (:mod:`cardsim.assistant.coaches`); each is pushed to
Langfuse as a version of the text prompt ``coach``: the system prompt as the prompt
text, the rest of the config (model, effort, ``max_steps``, ``tools_fingerprint``,
the coach version, any later fields) plus the git commit as its JSON config. Labels
decide what is live:

* ``production``: what the hosted app serves. :func:`promote` moves it only when a
  saved eval comparison shows no regression; :func:`rollback` moves it back.
* ``previous``: the version ``production`` was moved from (what ``rollback`` restores).
* ``candidate``: the version being evaluated (set by hand or with ``push --candidate``).

At run time :class:`CoachSource` reads the ``production`` label (the SDK caches it and
refreshes in the background), so moving the label changes the coach without a
redeploy. The app always runs the *bundled* config of the labelled version, never the
fetched text, and falls back to :data:`~cardsim.assistant.coaches.DEFAULT_COACH_VERSION`
(logging why) when Langfuse is unreachable, the version has no bundled config, or its
tools fingerprint does not match the deployed tools. ``scripts/coach_registry.py`` is
the command line.

Each coach line has its own prompt (:func:`prompt_name`: ``coach`` for two-handed,
``coach-4h`` for four-handed) with its own labels; the functions here take a ``line``
(``promote`` finds it from the version) and default to the two-handed line.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cardsim.assistant.coaches import (
    DEFAULT_COACH_VERSION,
    DEFAULT_LINE,
    LATER_FIELDS,
    CoachConfig,
    config_dir,
    default_version,
    line_of,
    list_versions,
    tools_fingerprint,
)
from cardsim.assistant.evals import compare

__all__ = [
    "CANDIDATE",
    "PREVIOUS",
    "PRODUCTION",
    "PROMPT_NAME",
    "CoachChoice",
    "CoachSource",
    "RegistryError",
    "find_comparison",
    "promote",
    "prompt_name",
    "prompt_payload",
    "push",
    "remote_versions",
    "rollback",
]

log = logging.getLogger(__name__)

PROMPT_NAME = "coach"
"""str: the Langfuse prompt that holds the two-handed coach versions (each line has its
own prompt, see :func:`prompt_name`)."""
PRODUCTION = "production"
"""str: label of the version the hosted app serves."""
PREVIOUS = "previous"
"""str: label of the version ``production`` last moved away from."""
CANDIDATE = "candidate"
"""str: label of the version under evaluation."""


def prompt_name(line: str = DEFAULT_LINE) -> str:
    """Return the Langfuse prompt of a coach line.

    Parameters
    ----------
    line : str, default "two_handed"
        The coach line.

    Returns
    -------
    str
        :data:`PROMPT_NAME` for the two-handed line, else the variant's ``coach_prompt``
        (``coach-4h`` for four-handed).
    """
    if line == DEFAULT_LINE:
        return PROMPT_NAME
    from cardsim.variants import VARIANTS

    for v in VARIANTS.values():
        if v.coach_line == line and v.coach_prompt:
            return v.coach_prompt
    raise ValueError(f"no Langfuse prompt for coach line {line!r}")


def _default(line: str) -> str:
    return DEFAULT_COACH_VERSION if line == DEFAULT_LINE else default_version(line)


class RegistryError(RuntimeError):
    """A registry command that cannot go ahead (the message says why)."""


def git_commit(path: str | Path) -> str | None:
    """Return the last commit that changed ``path`` (``None`` outside a git checkout)."""
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(path)],
                             capture_output=True, text=True, timeout=10, check=True)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def prompt_payload(coach: CoachConfig, commit: str | None = None) -> tuple[str, dict[str, Any]]:
    """Return a config's prompt text and JSON config as pushed to Langfuse.

    Parameters
    ----------
    coach : CoachConfig
        The version.
    commit : str, optional
        The git commit the config file was last changed in.

    Returns
    -------
    (str, dict)
        The system prompt (with its ``{extra}`` slot) and every other field of the
        config, plus ``commit``.
    """
    config = asdict(coach)
    text = config.pop("system")
    config["commit"] = commit
    return text, config


def _comparable(config: dict[str, Any]) -> dict[str, Any]:
    """Return a pushed config without its commit and without later fields at their default.

    A field added after a version was pushed (see
    :data:`~cardsim.assistant.coaches.LATER_FIELDS`) is absent from that version's
    Langfuse config and present at its default in the bundled one; both mean the same.
    """
    return {k: v for k, v in config.items()
            if k != "commit" and not (k in LATER_FIELDS and v == LATER_FIELDS[k])}  # fmt: skip


@dataclass
class RemoteVersion:
    """A coach version as stored in Langfuse."""

    coach_version: str
    prompt_version: int
    labels: list[str]
    config: dict[str, Any]
    text: str


def remote_versions(client: Any, line: str = DEFAULT_LINE) -> dict[str, RemoteVersion]:
    """Return a line's coach versions in Langfuse, by coach version.

    Parameters
    ----------
    client : langfuse.Langfuse
        The client.
    line : str, default "two_handed"
        The coach line (its prompt, :func:`prompt_name`).

    Returns
    -------
    dict
        ``{coach_version: RemoteVersion}``; empty when the prompt does not exist yet.
        If two prompt versions name the same coach version, the newer wins.
    """
    name = prompt_name(line)
    metas = client.api.prompts.list(name=name, limit=100).data
    numbers = sorted({v for m in metas if m.name == name for v in m.versions})
    out: dict[str, RemoteVersion] = {}
    for n in numbers:
        p = client.api.prompts.get(name, version=n)
        config = dict(p.config or {})
        v = config.get("version")
        if v:
            out[v] = RemoteVersion(v, n, list(p.labels or []), config, p.prompt)
    return out


def _labelled(remote: dict[str, RemoteVersion], label: str) -> RemoteVersion | None:
    return next((r for r in remote.values() if label in r.labels), None)


def _set_label(client: Any, remote: dict[str, RemoteVersion], rv: RemoteVersion,
               label: str, line: str = DEFAULT_LINE) -> None:  # fmt: skip
    """Give ``rv`` the label (labels are unique: it leaves any other version)."""
    for other in remote.values():
        if other is not rv and label in other.labels:
            other.labels.remove(label)
    rv.labels = sorted({*rv.labels, label})
    client.update_prompt(name=prompt_name(line), version=rv.prompt_version,
                         new_labels=[x for x in rv.labels if x != "latest"])  # fmt: skip


def push(client: Any, versions: list[str] | None = None, candidate: str | None = None,
         line: str = DEFAULT_LINE) -> list[str]:  # fmt: skip
    """Create a Langfuse prompt version for every coach config not there yet.

    The first push also labels the bundled default version ``production``, so the
    hosted app's choice starts as what is deployed.

    Parameters
    ----------
    client : langfuse.Langfuse
        The client.
    versions : list of str, optional
        Configs to push (default all, oldest first).
    candidate : str, optional
        Label this version ``candidate`` (pushing it first if needed).
    line : str, default "two_handed"
        The coach line: its configs go to its own prompt (:func:`prompt_name`).

    Returns
    -------
    list of str
        One line per change made.
    """
    remote = remote_versions(client, line)
    done = []
    for v in versions or list_versions(line):
        coach = CoachConfig.load(v)
        if v in remote:
            text, config = prompt_payload(coach, remote[v].config.get("commit"))
            if remote[v].text != text or _comparable(remote[v].config) != _comparable(config):
                log.warning("coach %s in Langfuse differs from the bundled config; the "
                            "bundled one is what runs", v)  # fmt: skip
            continue
        text, config = prompt_payload(coach, git_commit(config_dir(line) / f"{v}.toml"))
        labels = [PRODUCTION] if v == _default(line) and not _labelled(
            remote, PRODUCTION) else []  # fmt: skip
        p = client.create_prompt(name=prompt_name(line), prompt=text, type="text", config=config,
                                 labels=labels,
                                 commit_message=f"coach {v}: {coach.changelog}"[:500])  # fmt: skip
        remote[v] = RemoteVersion(v, p.version, list(labels), config, text)
        done.append(f"pushed coach {v} as prompt version {p.version}"
                    + (f" ({', '.join(labels)})" if labels else ""))  # fmt: skip
    if candidate:
        if candidate not in remote:
            raise RegistryError(f"coach {candidate} is not in Langfuse; push it first")
        _set_label(client, remote, remote[candidate], CANDIDATE, line)
        done.append(f"labelled coach {candidate} {CANDIDATE}")
    return done


def _load_summary(folder: Path) -> dict[str, Any] | None:
    for name in ("summary.rescored.json", "summary.json"):
        f = folder / name
        if f.exists():
            return json.loads(f.read_text())
    return None


def _own_entry(summary: dict[str, Any], version: str) -> dict[str, Any] | None:
    """Return the summary entry of ``version`` run at its own model and effort, if any."""
    coach = CoachConfig.load(version)
    for label, s in summary.get("coaches", {}).items():
        if (label == version and s.get("model") == coach.model
                and s.get("effort") == coach.effort):  # fmt: skip
            return s
    return None


def find_comparison(
    base: str, candidate: str, runs: list[str | Path] | None = None,
    runs_dir: str | Path = "results/coach_evals",
) -> tuple[list[Path], dict[str, Any], dict[str, Any]]:  # fmt: skip
    """Find saved eval results of two versions, each at its own model and effort.

    Parameters
    ----------
    base, candidate : str
        Coach versions.
    runs : list, optional
        One run folder holding both versions, or two folders (base first). By default
        the newest run under ``runs_dir`` that holds both is used.
    runs_dir : str or Path
        Where :func:`~cardsim.assistant.evals.run_suite` writes runs.

    Returns
    -------
    (list of Path, dict, dict)
        The folders used and the two summary entries.

    Raises
    ------
    RegistryError
        If no such results exist.
    """
    if runs:
        folders = [Path(r) for r in runs]
        sums = [_load_summary(f) for f in folders]
        if any(s is None for s in sums):
            raise RegistryError(f"no summary.json in {runs}")
        if len(sums) == 1:
            a, b = _own_entry(sums[0], base), _own_entry(sums[0], candidate)
        elif len(sums) == 2:
            a, b = _own_entry(sums[0], base), _own_entry(sums[1], candidate)
        else:
            raise RegistryError("give one run folder or two")
        if a is None or b is None:
            raise RegistryError(f"{runs} do not hold coach {base} and coach {candidate} at "
                                "their own model and effort")  # fmt: skip
        return folders, a, b
    for folder in sorted(Path(runs_dir).glob("*"), reverse=True):
        s = _load_summary(folder) if folder.is_dir() else None
        if s is None:
            continue
        a, b = _own_entry(s, base), _own_entry(s, candidate)
        if a is not None and b is not None:
            return [folder], a, b
    raise RegistryError(
        f"no saved eval run compares coach {base} with coach {candidate}; run "
        f"`scripts/coach_eval.py --coach {base} --coach {candidate} --repeats 5` first"
    )


def promote(
    client: Any, version: str, runs: list[str | Path] | None = None,
    runs_dir: str | Path = "results/coach_evals",
) -> list[str]:  # fmt: skip
    """Move ``production`` to ``version`` if the eval comparison shows no regression.

    The version must be in Langfuse, have a bundled config and match the code's tools.
    When nothing is in production yet, no comparison is needed.

    Parameters
    ----------
    client : langfuse.Langfuse
        The client.
    version : str
        Coach version to promote (its line's prompt is used).
    runs : list, optional
        Eval run folders to compare (see :func:`find_comparison`).
    runs_dir : str or Path
        Where eval runs are found by default.

    Returns
    -------
    list of str
        What was checked and done.

    Raises
    ------
    RegistryError
        If the version cannot be promoted (the message says why).
    """
    coach = CoachConfig.load(version)
    if not coach.tools_match():
        raise RegistryError(f"coach {version} does not match the code's tools")
    line = coach.line
    remote = remote_versions(client, line)
    if version not in remote:
        raise RegistryError(f"coach {version} is not in Langfuse; run `push` first")
    current = _labelled(remote, PRODUCTION)
    if current is not None and current.coach_version == version:
        return [f"coach {version} is already in production"]
    lines = []
    if current is not None:
        folders, a, b = find_comparison(current.coach_version, version, runs, runs_dir)
        res = compare(a, b)
        lines.append(f"compared coach {current.coach_version} -> {version} in "
                     f"{', '.join(str(f) for f in folders)}: cases passed "
                     f"{a['case_runs']['passed']}/{a['case_runs']['n']} -> "
                     f"{b['case_runs']['passed']}/{b['case_runs']['n']}")  # fmt: skip
        if res["regressions"]:
            raise RegistryError(f"not promoted: coach {version} is worse on "
                                f"{', '.join(res['regressions'])}")  # fmt: skip
        lines.append("no regressions")
    _set_label(client, remote, remote[version], PRODUCTION, line)
    if current is not None:
        _set_label(client, remote, current, PREVIOUS, line)
        lines.append(f"coach {current.coach_version} is now labelled {PREVIOUS}")
    lines.append(f"coach {version} is now in production (prompt version "
                 f"{remote[version].prompt_version})")  # fmt: skip
    return lines


def rollback(client: Any, to: str | None = None, line: str | None = None) -> list[str]:
    """Move ``production`` back to the ``previous`` version (or to ``to``).

    No comparison is needed: a rollback goes to a version that was served before.

    Parameters
    ----------
    client : langfuse.Langfuse
        The client.
    to : str, optional
        Coach version to roll back to (default: the one labelled ``previous``).
    line : str, optional
        The coach line (default: ``to``'s line, else the two-handed line).

    Returns
    -------
    list of str
        What was done.

    Raises
    ------
    RegistryError
        If there is nothing to roll back to, or it cannot run with the code's tools.
    """
    if line is None:
        try:
            line = line_of(to) if to else DEFAULT_LINE
        except ValueError:
            line = DEFAULT_LINE
    remote = remote_versions(client, line)
    target = remote.get(to) if to else _labelled(remote, PREVIOUS)
    if target is None:
        raise RegistryError(f"coach {to} is not in Langfuse" if to else
                            f"no version is labelled {PREVIOUS!r}; give --to VERSION")  # fmt: skip
    v = target.coach_version
    if v not in list_versions(line) or not CoachConfig.load(v).tools_match():
        raise RegistryError(f"coach {v} has no bundled config matching the code's tools; "
                            "the app would fall back to the default anyway")  # fmt: skip
    current = _labelled(remote, PRODUCTION)
    if current is not None and current.coach_version == v:
        return [f"coach {v} is already in production"]
    _set_label(client, remote, target, PRODUCTION, line)
    lines = [f"coach {v} is now in production (prompt version {target.prompt_version})"]
    if current is not None:
        _set_label(client, remote, current, PREVIOUS, line)
        lines.append(f"coach {current.coach_version} is now labelled {PREVIOUS}")
    return lines


@dataclass(frozen=True)
class CoachChoice:
    """The coach a new conversation gets.

    Parameters
    ----------
    coach : CoachConfig
        The bundled config to run.
    prompt : dict or None
        ``{"name", "version"}`` of the Langfuse prompt version it came from (links
        traces to it); ``None`` for a fallback or a fixed version.
    reason : str or None
        Why the default was used instead of the label, if it was.
    """

    coach: CoachConfig
    prompt: dict[str, Any] | None = None
    reason: str | None = None


class CoachSource:
    """Pick the coach for each new conversation: a fixed version, or a Langfuse label.

    Parameters
    ----------
    client : langfuse.Langfuse, optional
        ``None`` (no Langfuse) always gives the fixed or default version.
    label : str, default "production"
        Label to follow.
    version : str, optional
        A fixed version instead of following the label.
    cache_seconds : int, default 300
        How long a fetched label is used before the SDK refreshes it (in the
        background, serving the cached one meanwhile).
    retry_seconds : int, default 300
        After a failed fetch with nothing cached, how long to serve the default before
        trying again (so an outage does not slow every new conversation).
    line : str, default "two_handed"
        The coach line: its prompt (:func:`prompt_name`), versions and default.
    """

    def __init__(self, client: Any = None, *, label: str = PRODUCTION,
                 version: str | None = None, cache_seconds: int = 300,
                 retry_seconds: int = 300, line: str = DEFAULT_LINE) -> None:  # fmt: skip
        self.client = client
        self.line = line
        self.label = label
        self.version = version
        self.cache_seconds = cache_seconds
        self.retry_seconds = retry_seconds
        self._failed_at = -1e18
        self._last_reason: str | None = "unset"
        self._lock = threading.Lock()

    def _fallback(self, reason: str | None) -> CoachChoice:
        if reason != self._last_reason:
            self._last_reason = reason
            if reason:
                log.warning("coach: using the bundled %s (%s)", _default(self.line), reason)
        return CoachChoice(CoachConfig.load(_default(self.line)), None, reason)

    def current(self) -> CoachChoice:
        """Return the coach for a new conversation (never raises)."""
        if self.version is not None:
            return CoachChoice(CoachConfig.load(self.version))
        if self.client is None:
            return self._fallback(None)
        with self._lock:
            if time.monotonic() - self._failed_at < self.retry_seconds:
                return self._fallback(self._last_reason)
            try:
                p = self.client.get_prompt(prompt_name(self.line), label=self.label,
                                           cache_ttl_seconds=self.cache_seconds,
                                           max_retries=1, fetch_timeout_seconds=3)  # fmt: skip
            except Exception as exc:
                self._failed_at = time.monotonic()
                return self._fallback(f"cannot fetch the {self.label!r} label from Langfuse: "
                                      f"{type(exc).__name__}: {exc}")  # fmt: skip
            return self._choose(p)

    def _choose(self, p: Any) -> CoachChoice:
        config = dict(getattr(p, "config", None) or {})
        v = config.get("version")
        name = prompt_name(self.line)
        where = f"prompt {name!r} version {getattr(p, 'version', '?')} ({self.label})"
        if not v:
            return self._fallback(f"{where} names no coach version")
        if v not in list_versions(self.line):
            return self._fallback(f"{where} is coach {v}, which this build does not have")
        coach = CoachConfig.load(v)
        ours = tools_fingerprint(self.line)
        if config.get("tools_fingerprint") != ours or not coach.tools_match():
            theirs = config.get("tools_fingerprint")
            return self._fallback(
                f"{where} is coach {v}, written for other tools ({theirs} vs {ours})"
            )
        if getattr(p, "prompt", coach.system) != coach.system:
            log.warning("coach: %s text differs from the bundled %s; running the bundled one",
                        where, v)  # fmt: skip
        if self._last_reason is not None or getattr(self, "_last_version", None) != v:
            log.info("coach: serving %s from %s", v, where)
        self._last_reason = None
        self._last_version = v
        return CoachChoice(coach, {"name": prompt_name(self.line), "version": p.version})
