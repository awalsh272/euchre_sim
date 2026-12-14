"""What code and environment made a dataset: git state, dependency versions, label code.

:func:`code_provenance` goes into each chunk's ``done.json`` (when the chunk was
played) and the dataset card (when it was assembled). :func:`label_code_sha256` hashes
the modules that compute labels; ``tests/test_label_code.py`` keeps a copy of each
hash beside its ``LABEL_VERSION``, so a PR that changes those modules without bumping
the label version fails CI.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = ["LABEL_CODE", "code_provenance", "git_describe", "label_code_sha256"]

_PKG = Path(__file__).resolve().parents[1]  # src/cardsim

LABEL_CODE: dict[str, tuple[str, ...]] = {
    "generate": (
        "solvers/pimc.py",
        "games/euchre/two_handed/dd.py",
        "games/euchre/two_handed/dd_numba.py",
        "analysis/two_handed/bidding.py",
    ),
    "human": (
        "solvers/pimc.py",
        "games/euchre/two_handed/dd.py",
        "games/euchre/two_handed/dd_numba.py",
        "games/euchre/four_handed/dd.py",
        "games/euchre/four_handed/dd_numba.py",
        "games/euchre/four_handed/cfr_bidding.py",
        "analysis/two_handed/advice.py",
        "analysis/two_handed/bidding.py",
        "analysis/two_handed/review.py",
        "analysis/four_handed/advice.py",
        "analysis/four_handed/bidding.py",
        "analysis/four_handed/review.py",
    ),
}
"""dict: Labeller -> the modules (relative to ``src/cardsim``) whose code decides its
labels: ``generate`` (``cardsim.data.generate.LABEL_VERSION``: PIMC play labels and
``evaluate_bid`` bid labels) and ``human`` (``cardsim.data.human.LABEL_VERSION``: the
Review button's grades)."""

DEPENDENCIES = ("numpy", "pyarrow", "numba", "pydantic")
"""tuple of str: Packages whose versions are recorded (RNG and float paths can change)."""


def label_code_sha256(which: str) -> str:
    """Return the SHA-256 of a labeller's modules (:data:`LABEL_CODE`).

    Line endings are normalised, so a checkout on Windows hashes the same.

    Parameters
    ----------
    which : str
        ``"generate"`` or ``"human"``.

    Returns
    -------
    str
        Hex digest over each module's path and bytes, in order.
    """
    h = hashlib.sha256()
    for rel in LABEL_CODE[which]:
        h.update(rel.encode() + b"\0")
        h.update((_PKG / rel).read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                             cwd=_PKG, check=False)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def git_describe() -> str | None:
    """Return ``git describe --always --dirty --abbrev=12`` of the code, or ``None``.

    Returns
    -------
    str or None
        E.g. ``v0.10.1-12-g1234abcd5678-dirty``; ``None`` outside a git checkout.
    """
    return _git("describe", "--always", "--dirty", "--abbrev=12")


def _uv_lock_sha256() -> str | None:
    path = _PKG.parents[1] / "uv.lock"
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


@cache
def code_provenance() -> dict[str, Any]:
    """Return the code and environment of this process (computed once).

    Returns
    -------
    dict
        ``git_sha``, ``git_describe``, ``dirty`` (``None`` if unknown), ``python``,
        ``packages`` (version of each of :data:`DEPENDENCIES`), ``uv_lock_sha256`` and
        ``label_code_sha256`` (``generate`` and ``human``).
    """
    desc = git_describe()
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_describe": desc,
        "dirty": None if desc is None else desc.endswith("-dirty"),
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in DEPENDENCIES},
        "uv_lock_sha256": _uv_lock_sha256(),
        "label_code_sha256": {k: label_code_sha256(k) for k in LABEL_CODE},
    }
