"""Coach versions: the prompt, model, effort and tools that define the coach.

An LLM app has no trained weights; "the model" is the system prompt, the model id, its
settings and the tools it can call. A :class:`CoachConfig` is that bundle, loaded by
version from ``coach_configs/two_handed/<version>.toml`` beside this module, so any version can be
run and compared with another (see :mod:`cardsim.assistant.evals`).

Released configs are never edited: ``coach_configs/two_handed/lock.json`` records each file's
SHA-256 and a unit test fails when a file no longer matches, so a change needs a new
version. Versions are semver: major when the tools change (``tools_fingerprint``), minor
for new prompt sections or a new default model, patch for wording or effort.

Each config also records ``tools_fingerprint``, a hash of the tool specs it was written
for. A config whose tools no longer match the code's cannot be run
(:meth:`CoachConfig.check_tools`): its prompt would describe tools that are gone.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cardsim.assistant.two_handed.tools import TOOL_SPECS

__all__ = [
    "CONFIG_DIR",
    "DEFAULT_COACH_VERSION",
    "CoachConfig",
    "check_locks",
    "file_hash",
    "list_versions",
    "tools_fingerprint",
]

CONFIG_DIR = Path(__file__).with_name("coach_configs") / "two_handed"
"""Path: folder of the versioned coach configs and their ``lock.json``."""

DEFAULT_COACH_VERSION = "2.0.0"
"""str: the coach version used when none is chosen."""

LATER_FIELDS: dict[str, Any] = {"bid_guard": False, "explain": False, "explain_play": False}
"""dict: config fields added after 1.0.0, with the value older configs get. A field at
that value is left out of :meth:`CoachConfig.fingerprint`."""


def _hash(obj: Any) -> str:
    """Return the first 12 hex digits of the SHA-256 of ``obj`` as sorted JSON."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def tools_fingerprint() -> str:
    """Return the fingerprint of the code's tool specs (names, descriptions, schemas).

    Returns
    -------
    str
        12 hex digits; changes whenever any tool spec changes.
    """
    return _hash(TOOL_SPECS)


def file_hash(path: str | Path) -> str:
    """Return the full SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def list_versions() -> list[str]:
    """Return the available coach versions, oldest first."""
    return sorted((p.stem for p in CONFIG_DIR.glob("*.toml")), key=_version_key)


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

    @classmethod
    def load(cls, version: str | None = None) -> CoachConfig:
        """Load a version (default :data:`DEFAULT_COACH_VERSION`).

        Parameters
        ----------
        version : str, optional
            The version to load.

        Returns
        -------
        CoachConfig
            The config.

        Raises
        ------
        ValueError
            If there is no such version, or its file does not name itself.
        """
        version = version or DEFAULT_COACH_VERSION
        path = CONFIG_DIR / f"{version}.toml"
        if not path.exists():
            raise ValueError(f"no coach version {version!r}; have {list_versions()}")
        data = tomllib.loads(path.read_text())
        if data.get("version") != version:
            raise ValueError(f"{path.name} says version {data.get('version')!r}")
        return cls(**data)

    def system_prompt(self, read_only: bool = False) -> str:
        """Return the system prompt for a recording or a read-only coach."""
        return self.system.format(extra=self.read_only_extra if read_only else "")

    def tools_match(self) -> bool:
        """Whether the code's tools are the ones this version was written for."""
        return self.tools_fingerprint == tools_fingerprint()

    def check_tools(self) -> None:
        """Raise ``ValueError`` if the code's tools are not this version's."""
        if not self.tools_match():
            raise ValueError(
                f"coach {self.version} was written for tools {self.tools_fingerprint}, but "
                f"the code's tools are {tools_fingerprint()}; it cannot be run with them"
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


def check_locks() -> list[str]:
    """Return problems with the config locks (empty when every config is locked).

    Every ``<version>.toml`` must have its SHA-256 in ``lock.json`` and match it, and
    every locked version must still exist.

    Returns
    -------
    list of str
        One message per problem, saying how to fix it.
    """
    lock_path = CONFIG_DIR / "lock.json"
    locks = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    problems = []
    for v in list_versions():
        h = file_hash(CONFIG_DIR / f"{v}.toml")
        if v not in locks:
            problems.append(f'{v}.toml is not in lock.json; add "{v}": "{h}" once released')
        elif locks[v] != h:
            problems.append(
                f"{v}.toml changed after release; put the change in a new version instead"
            )
    problems += [f"lock.json lists {v}, which has no config" for v in locks
                 if not (CONFIG_DIR / f"{v}.toml").exists()]  # fmt: skip
    return problems
