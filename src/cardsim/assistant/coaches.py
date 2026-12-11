"""Coach versions: the prompt, model, effort and tools that define the coach.

An LLM app has no trained weights; "the model" is the system prompt, the model id, its
settings and the tools it can call. A :class:`CoachConfig` is that bundle, loaded by
version from ``coach_configs/<line>/<version>.toml`` beside this module, so any version
can be run and compared with another (see :mod:`cardsim.assistant.evals`).

Each variant has its own **coach line** (``two_handed``, ``four_handed``: the
variant's :attr:`~cardsim.variants.Variant.coach_line`), with its own folder, lock file,
default version, tools and Langfuse prompt. Versions are unique across lines (the
four-handed ones are ``4h-1.0.0`` and so on), so a version names its line.

Released configs are never edited: ``coach_configs/<line>/lock.json`` records each
file's SHA-256 and a unit test fails when a file no longer matches, so a change needs a
new version. Versions are semver (after the line's prefix): major when the tools change
(``tools_fingerprint``), minor for new prompt sections or a new default model, patch
for wording or effort.

Each config also records ``tools_fingerprint``, a hash of its line's tool specs as
they were when it was written. A config whose tools no longer match the code's cannot
be run (:meth:`CoachConfig.check_tools`): its prompt would describe tools that are gone.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cardsim.variants import VARIANTS, get_variant

__all__ = [
    "CONFIG_DIR",
    "CONFIG_ROOT",
    "DEFAULT_COACH_VERSION",
    "DEFAULT_LINE",
    "DEFAULT_VERSIONS",
    "CoachConfig",
    "all_versions",
    "check_locks",
    "config_dir",
    "default_version",
    "file_hash",
    "line_of",
    "lines",
    "list_versions",
    "tool_specs_of",
    "tools_fingerprint",
]

CONFIG_ROOT = Path(__file__).with_name("coach_configs")
"""Path: folder holding one subfolder of configs per coach line."""

DEFAULT_LINE = "two_handed"
"""str: the coach line used when none is named (the two-handed coach)."""

CONFIG_DIR = CONFIG_ROOT / DEFAULT_LINE
"""Path: folder of the two-handed configs and their ``lock.json`` (see :func:`config_dir`)."""

DEFAULT_COACH_VERSION = "2.0.0"
"""str: the two-handed coach version used when none is chosen."""

DEFAULT_VERSIONS: dict[str, str] = {"four_handed": "4h-1.1.0"}
"""dict: line -> default version, for lines other than :data:`DEFAULT_LINE` (whose
default is :data:`DEFAULT_COACH_VERSION`)."""

LATER_FIELDS: dict[str, Any] = {
    "bid_guard": False,
    "explain": False,
    "explain_play": False,
    "line": DEFAULT_LINE,
}
"""dict: config fields added after 1.0.0, with the value older configs get. A field at
that value is left out of :meth:`CoachConfig.fingerprint`."""


def lines() -> list[str]:
    """Return the coach lines, in variant order (each variant with a coach line)."""
    return [v.coach_line for v in VARIANTS.values() if v.coach_line]


def config_dir(line: str = DEFAULT_LINE) -> Path:
    """Return the config folder of a coach line.

    Parameters
    ----------
    line : str, default "two_handed"
        The line.

    Returns
    -------
    Path
        ``coach_configs/<line>`` (for the default line, :data:`CONFIG_DIR`).
    """
    return CONFIG_DIR if line == DEFAULT_LINE else CONFIG_ROOT / line


def default_version(line: str = DEFAULT_LINE) -> str:
    """Return the default version of a coach line.

    Parameters
    ----------
    line : str, default "two_handed"
        The line.

    Returns
    -------
    str
        The version.
    """
    return DEFAULT_COACH_VERSION if line == DEFAULT_LINE else DEFAULT_VERSIONS[line]


def _variant_of(line: str) -> Any:
    for v in VARIANTS.values():
        if v.coach_line == line:
            return v
    return get_variant(line)


def tool_specs_of(line: str = DEFAULT_LINE) -> list[dict[str, Any]]:
    """Return a line's tool specs (its variant's ``coach_tools`` part).

    Parameters
    ----------
    line : str, default "two_handed"
        The line.

    Returns
    -------
    list of dict
        The specs, ``mutates`` included.
    """
    return _variant_of(line).load("coach_tools")


def _hash(obj: Any) -> str:
    """Return the first 12 hex digits of the SHA-256 of ``obj`` as sorted JSON."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def tools_fingerprint(line: str = DEFAULT_LINE) -> str:
    """Return the fingerprint of a line's tool specs (names, descriptions, schemas).

    Parameters
    ----------
    line : str, default "two_handed"
        The coach line.

    Returns
    -------
    str
        12 hex digits; changes whenever any tool spec of the line changes.
    """
    return _hash(tool_specs_of(line))


def file_hash(path: str | Path) -> str:
    """Return the full SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.rpartition("-")[2].split("."))


def list_versions(line: str = DEFAULT_LINE) -> list[str]:
    """Return a line's coach versions, oldest first.

    Parameters
    ----------
    line : str, default "two_handed"
        The line.

    Returns
    -------
    list of str
        The versions.
    """
    return sorted((p.stem for p in config_dir(line).glob("*.toml")), key=_version_key)


def all_versions() -> list[str]:
    """Return the versions of every line (line by line, oldest first)."""
    return [v for line in lines() for v in list_versions(line)]


def line_of(version: str) -> str:
    """Return the coach line a version belongs to.

    Parameters
    ----------
    version : str
        A version, e.g. ``"2.0.0"`` or ``"4h-1.0.0"``.

    Returns
    -------
    str
        Its line.

    Raises
    ------
    ValueError
        If no line has that version.
    """
    for line in lines():
        if (config_dir(line) / f"{version}.toml").exists():
            return line
    raise ValueError(f"no coach version {version!r}; have {all_versions()}")


@dataclass(frozen=True)
class CoachConfig:
    """One coach version.

    Parameters
    ----------
    version : str
        Semver, also the config's file name.
    changelog : str
        One line: what changed from the previous version.
    system : str
        System prompt; ``{extra}`` is replaced by :attr:`read_only_extra` for a
        read-only coach and by nothing otherwise.
    read_only_extra : str
        Prompt lines added when the coach cannot record events (the web game).
    model : str
        Model id the version is meant to run on.
    effort : str
        Reasoning effort the version is meant to run at.
    max_steps : int
        Model calls allowed per question.
    tools_fingerprint : str
        :func:`tools_fingerprint` of the tools the prompt was written for.
    bid_guard : bool, default False
        ``record_bid`` accepts only a bid the player's current message names (added in
        1.1.0; see :func:`cardsim.assistant.two_handed.tools.record_bid`).
    explain : bool, default False
        Bid analyses carry plain-words reasons, ``explain`` (added in 1.2.0; see
        :func:`cardsim.assistant.two_handed.explain.explain_bid`).
    explain_play : bool, default False
        Play analyses carry plain-words reasons too (added in 1.3.0; see
        :func:`cardsim.assistant.two_handed.explain_play.explain_play`).
    line : str, default "two_handed"
        The coach line (set from the config's folder, not written in the file).
    """

    version: str
    changelog: str
    system: str
    read_only_extra: str
    model: str
    effort: str
    max_steps: int
    tools_fingerprint: str
    bid_guard: bool = False
    explain: bool = False
    explain_play: bool = False
    line: str = DEFAULT_LINE

    @classmethod
    def load(cls, version: str | None = None, line: str | None = None) -> CoachConfig:
        """Load a version (default: the line's default version).

        Parameters
        ----------
        version : str, optional
            The version to load; its line is found from it.
        line : str, optional
            The coach line, when no version is given (default the two-handed line).

        Returns
        -------
        CoachConfig
            The config.

        Raises
        ------
        ValueError
            If there is no such version, or its file does not name itself.
        """
        if version is None:
            line = line or DEFAULT_LINE
            version = default_version(line)
        found = line_of(version)
        if line is not None and found != line:
            raise ValueError(f"coach version {version!r} is in line {found!r}, not {line!r}")
        path = config_dir(found) / f"{version}.toml"
        data = tomllib.loads(path.read_text())
        if data.pop("line", found) != found:
            raise ValueError(f"{path.name} names another line than its folder, {found!r}")
        if data.get("version") != version:
            raise ValueError(f"{path.name} says version {data.get('version')!r}")
        return cls(**data, line=found)

    def system_prompt(self, read_only: bool = False) -> str:
        """Return the system prompt for a recording or a read-only coach."""
        return self.system.format(extra=self.read_only_extra if read_only else "")

    def tools_match(self) -> bool:
        """Whether the code's tools are the ones this version was written for."""
        return self.tools_fingerprint == tools_fingerprint(self.line)

    def check_tools(self) -> None:
        """Raise ``ValueError`` if the code's tools are not this version's."""
        if not self.tools_match():
            raise ValueError(
                f"coach {self.version} was written for tools {self.tools_fingerprint}, but "
                f"the code's tools are {tools_fingerprint(self.line)}; it cannot be run with them"
            )

    def fingerprint(
        self, *, model: str | None = None, effort: str | None = None, max_steps: int | None = None
    ) -> str:
        """Return a hash of the whole config as run, with any overrides applied.

        Two runs with the same fingerprint used the same prompt, tools, model, effort and
        step limit, even if a flag overrode the version's own model or effort.

        Parameters
        ----------
        model, effort : str, optional
            What the run actually used, if not the version's own.
        max_steps : int, optional
            Likewise.

        Returns
        -------
        str
            12 hex digits.
        """
        d = asdict(self)
        d.pop("changelog")
        for k, default in LATER_FIELDS.items():
            if d[k] == default:  # unset: older versions keep their fingerprints
                d.pop(k)
        d["model"] = model or self.model
        d["effort"] = effort or self.effort
        d["max_steps"] = max_steps or self.max_steps
        return _hash(d)


def check_locks(line: str | None = None) -> list[str]:
    """Return problems with the config locks (empty when every config is locked).

    Every ``<version>.toml`` must have its SHA-256 in its line's ``lock.json`` and match
    it, and every locked version must still exist.

    Parameters
    ----------
    line : str, optional
        Check one line (default: every line).

    Returns
    -------
    list of str
        One message per problem, saying how to fix it.
    """
    if line is None:
        return [p for name in lines() for p in check_locks(name)]
    folder = config_dir(line)
    lock_path = folder / "lock.json"
    locks = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    problems = []
    for v in list_versions(line):
        h = file_hash(folder / f"{v}.toml")
        if v not in locks:
            problems.append(f'{v}.toml is not in lock.json; add "{v}": "{h}" once released')
        elif locks[v] != h:
            problems.append(
                f"{v}.toml changed after release; put the change in a new version instead"
            )
    problems += [f"{line}/lock.json lists {v}, which has no config" for v in locks
                 if not (folder / f"{v}.toml").exists()]  # fmt: skip
    return problems
