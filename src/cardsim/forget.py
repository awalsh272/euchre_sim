"""Delete one person's data: ``cardsim data forget`` and ``cardsim data redact``.

A person's hands are the hand-log lines whose ``player`` is their name (any case); their
coach traces (one JSON line per question, ``/data/coach_traces``) carry the same
``player`` field. They are in five places, and :func:`plan_forget` finds every one:

* ``raw/`` in the bucket: sealed days (gzipped), today's snapshots and conflict copies,
  and the old versions of each (versioning keeps them). Their lines are dropped from
  the current version (the other lines are kept byte for byte, so a sealed day still
  matches the volume's file once that is redacted the same way), and every version
  that held them is deleted for good.
* ``derived/human/``: the graded rows of their hands (named by hand id), every version.
* ``derived/players/``: the stats page names everyone, so its versions are all deleted;
  rebuild it with ``cardsim players ... --push``.
* Local copies (a ``data pull`` mirror, ``results/players``, restored logs): redacted or
  deleted the same way.
* The Fly volume's ``/data/hand_logs`` and ``/data/coach_traces``: not reachable from
  here. :func:`redact_files` (``cardsim data redact``) does it on the machine, and it
  must run first, or the shipper puts today's lines back in the next snapshot. It
  rewrites each file under the folder's ``flock`` (:func:`~cardsim.locks.folder_lock`),
  which the app's writers take too, so a line appended meanwhile is kept.
* Fly's own daily volume snapshots (kept 5 days by default) can't be redacted: see
  "Deleting one person's data" in ``docs/deploy.md``.

Nothing changes without ``apply``. Applying needs a key that can delete: the owner's
``aws login`` session, not the app's or the laptop's key. The deletion is logged in
``admin/deletions.jsonl`` as a salted hash of the name (``CARDSIM_FORGET_SALT``),
never the name itself.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardsim.locks import folder_lock
from cardsim.storage import ObjectStore, gzip_bytes, sha256

__all__ = [
    "DELETIONS_KEY",
    "ForgetPlan",
    "apply_forget",
    "name_hash",
    "plan_forget",
    "redact",
    "redact_files",
]

DELETIONS_KEY = "admin/deletions.jsonl"
"""str: The deletion log in the bucket (salted hashes, dates and counts only)."""

_RAW = "raw/"
_HUMAN = "derived/human/"
_PLAYERS = "derived/players/"

REDACT_LOCK_TIMEOUT = 30.0
"""float: Seconds ``redact`` waits for a folder's lock (writers hold it for one append)."""


def _matches(line: bytes, name: str) -> str | None:
    """Return the line's hand id (``""`` for a coach trace) if it is ``name``'s, else ``None``."""
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if isinstance(rec, dict) and str(rec.get("player", "")).casefold() == name.casefold():
        return str(rec.get("hand_id") or "")
    return None


def _redact(data: bytes, name: str) -> tuple[bytes, set[str], int]:
    """Return ``(kept bytes, hand ids dropped, other records dropped)``.

    The other records are coach traces, which have no ``hand_id``.
    """
    kept, ids, other = [], set(), 0
    for line in data.splitlines(keepends=True):
        hand = _matches(line, name)
        if hand is None:
            kept.append(line)
        elif hand:
            ids.add(hand)
        else:
            other += 1
    return b"".join(kept), ids, other


def redact(data: bytes, name: str) -> tuple[bytes, set[str]]:
    """Drop ``name``'s records from JSONL bytes, keeping every other line as it was.

    Parameters
    ----------
    data : bytes
        Hand-log lines.
    name : str
        The player (compared ignoring case).

    Returns
    -------
    tuple
        ``(kept bytes, hand ids dropped)``.
    """
    kept, ids, _ = _redact(data, name)
    return kept, ids


def _is_gz(key: str) -> bool:
    return key.endswith(".gz") or ".gz.conflict-" in key


def name_hash(name: str, salt: str) -> str:
    """Return the salted SHA-256 of a name, as the deletion log keeps it.

    Parameters
    ----------
    name : str
        The player (case-folded first).
    salt : str
        The owner's secret salt.

    Returns
    -------
    str
        Hex digest.
    """
    return hashlib.sha256(f"{salt}:{name.casefold()}".encode()).hexdigest()


@dataclass
class ForgetPlan:
    """Everything :func:`apply_forget` will change, found by :func:`plan_forget`.

    Attributes
    ----------
    name : str
        The player.
    hands : set of str
        Hand ids of theirs found anywhere.
    traces : int
        Their coach-trace records (lines without a hand id) in local files.
    replace : dict
        Key -> (redacted body, metadata) for current versions that held their lines.
    purge : list of (str, str or None)
        Versions to delete for good: every version that held their lines (the current
        one after it is replaced), their ``derived/human/`` rows, every version of
        ``derived/players/``.
    manifest : bytes or None
        ``derived/human/MANIFEST.sha256`` without their files.
    local_redact : dict
        Path -> redacted bytes for local files.
    local_delete : list of Path
        Local files to delete.
    """

    name: str
    hands: set[str] = field(default_factory=set)
    traces: int = 0
    replace: dict[str, tuple[bytes, dict[str, str]]] = field(default_factory=dict)
    purge: list[tuple[str, str | None]] = field(default_factory=list)
    manifest: bytes | None = None
    local_redact: dict[Path, bytes] = field(default_factory=dict)
    local_delete: list[Path] = field(default_factory=list)

    @property
    def found(self) -> bool:
        """Whether anything of theirs was found (hands or coach traces)."""
        return bool(self.hands or self.traces or self.replace or self.local_redact)

    def summary(self) -> str:
        """Return what the plan changes, in a few lines."""
        purged = len(self.purge)
        lines = [f"{self.name}: {len(self.hands)} hand(s), {self.traces} coach trace(s)",
                 f"  bucket: {len(self.replace)} object(s) redacted, {purged} version(s) "
                 f"deleted for good" + (", MANIFEST rewritten" if self.manifest else ""),
                 f"  local: {len(self.local_redact)} file(s) redacted, "
                 f"{len(self.local_delete)} deleted"]  # fmt: skip
        lines += [f"    redact {k}" for k in sorted(self.replace)]
        lines += [f"    delete {k} ({v or 'current'})" for k, v in self.purge]
        lines += [f"    local redact {p}" for p in sorted(self.local_redact)]
        lines += [f"    local delete {p}" for p in sorted(self.local_delete)]
        return "\n".join(lines)


def _local(plan: ForgetPlan, paths: list[Path]) -> None:
    files = [f for p in paths if p.exists() for f in ([p] if p.is_file() else p.rglob("*"))]
    for f in sorted(x for x in files if x.is_file()):
        n = f.name
        if n.endswith(".jsonl") or _is_gz(n):
            data = f.read_bytes()
            raw = gzip.decompress(data) if _is_gz(n) else data
            kept, ids, other = _redact(raw, plan.name)
            if ids or other:
                plan.hands |= ids
                plan.traces += other
                plan.local_redact[f] = gzip_bytes(kept) if _is_gz(n) else kept
    for f in sorted(x for x in files if x.is_file()):
        n = f.name
        page = n in ("players.json", "players.html") and bool(plan.hands)
        rows = n.endswith(".parquet") and any(n.startswith(f"{h}-") for h in plan.hands)
        if page or rows:
            plan.local_delete.append(f)


def plan_forget(store: ObjectStore | None, name: str, *,
                local: list[str | Path] = ()) -> ForgetPlan:  # fmt: skip
    """Find every copy of a person's hands; change nothing.

    Parameters
    ----------
    store : ObjectStore or None
        The bucket (``versions``, ``get_version`` and ``head`` are read), or ``None``
        for local files only.
    name : str
        The player (compared ignoring case).
    local : list of str or Path
        Local files or folders to redact too (hand-log or coach-trace JSONL, a pulled
        mirror, a ``cardsim players`` output folder).

    Returns
    -------
    ForgetPlan
        What :func:`apply_forget` would do.
    """
    plan = ForgetPlan(name)
    if store is not None:
        for key, vid, latest in list(store.versions(_RAW)):  # type: ignore[attr-defined]
            data = store.get_version(key, vid)  # type: ignore[attr-defined]
            raw = gzip.decompress(data) if _is_gz(key) else data
            kept, ids, other = _redact(raw, name)
            if not ids and not other:
                continue
            plan.hands |= ids
            if latest:
                if _is_gz(key):
                    meta = {"raw_sha256": sha256(kept), "raw_size": str(len(kept))}
                    plan.replace[key] = (gzip_bytes(kept), meta)
                else:
                    plan.replace[key] = (kept, {})
            if vid is not None or not latest:  # an unversioned store just rewrites it
                plan.purge.append((key, vid))
    _local(plan, [Path(p) for p in local])
    if store is not None and plan.hands:
        for key, vid, _ in list(store.versions(_HUMAN)):  # type: ignore[attr-defined]
            if any(key.rsplit("/", 1)[-1].startswith(f"{h}-") for h in plan.hands):
                plan.purge.append((key, vid))
        man = f"{_HUMAN}MANIFEST.sha256"
        if store.head(man) is not None:
            old = store.get(man).decode().splitlines(keepends=True)
            new = [ln for ln in old if not any(
                ln.split("  ", 1)[-1].rsplit("/", 1)[-1].startswith(f"{h}-")
                for h in plan.hands)]  # fmt: skip
            if new != old:
                plan.manifest = "".join(new).encode()
        plan.purge += [(k, v) for k, v, _ in store.versions(_PLAYERS)]  # type: ignore[attr-defined]
    return plan


def apply_forget(store: ObjectStore | None, plan: ForgetPlan, *,
                 salt: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Carry out a plan: redact, delete, and log the deletion.

    Parameters
    ----------
    store : ObjectStore or None
        The bucket, through a key that can delete (the owner's ``aws login``).
    plan : ForgetPlan
        From :func:`plan_forget`.
    salt : str, optional
        For the log's name hash (default ``$CARDSIM_FORGET_SALT``); required when
        ``store`` is given.

    Returns
    -------
    dict
        The line appended to ``admin/deletions.jsonl`` (or that would be, locally).

    Raises
    ------
    ValueError
        If a bucket is given without a salt.
    """
    salt = salt or os.environ.get("CARDSIM_FORGET_SALT")
    if store is not None and not salt:
        raise ValueError("set CARDSIM_FORGET_SALT: the deletion log keeps a salted hash")
    entry = {"name_sha256": name_hash(plan.name, salt or ""),
             "date": datetime.now(UTC).isoformat(timespec="seconds"),
             "hands": len(plan.hands), "objects_redacted": len(plan.replace),
             "versions_deleted": len(plan.purge),
             "local_files": len(plan.local_redact) + len(plan.local_delete)}  # fmt: skip
    if store is not None:
        for key, (body, meta) in plan.replace.items():  # the new version first
            store.put(key, body, meta)
        for key, vid in plan.purge:
            store.delete(key, vid)  # type: ignore[attr-defined]
        if plan.manifest is not None:
            store.put(f"{_HUMAN}MANIFEST.sha256", plan.manifest)
        log = store.get(DELETIONS_KEY) if store.head(DELETIONS_KEY) is not None else b""
        store.put(DELETIONS_KEY, log + (json.dumps(entry, sort_keys=True) + "\n").encode())
    for path in plan.local_redact:
        # Read and replace under the folder's lock, which the app's writers take for each
        # append: a line written since the plan was made is in this read, and none can
        # land between the read and the replace.
        with folder_lock(path.parent, REDACT_LOCK_TIMEOUT, required=True):
            data = path.read_bytes()
            gz = _is_gz(path.name)
            kept, ids, _ = _redact(gzip.decompress(data) if gz else data, plan.name)
            plan.hands |= ids
            body = gzip_bytes(kept) if gz else kept
            plan.local_redact[path] = body
            st = path.stat()
            tmp = path.with_name(path.name + ".forget")
            tmp.write_bytes(body)
            os.chmod(tmp, st.st_mode & 0o7777)
            if hasattr(os, "chown") and os.geteuid() == 0:  # as root over fly ssh: keep
                os.chown(tmp, st.st_uid, st.st_gid)  # the app's ownership, so it appends
            tmp.replace(path)
        side = path.with_name(path.name + ".meta")  # a pulled mirror's metadata
        if side.is_file():
            raw = gzip.decompress(body) if _is_gz(path.name) else body
            meta = {"sha256": sha256(body)}
            if _is_gz(path.name):
                meta |= {"raw_sha256": sha256(raw), "raw_size": str(len(raw))}
            side.write_text("".join(f"{k}={v}\n" for k, v in sorted(meta.items())))
    for path in plan.local_delete:
        path.unlink(missing_ok=True)
    return entry


def redact_files(paths: list[str | Path], name: str, *, apply: bool = False) -> ForgetPlan:
    """Redact local hand-log and coach-trace files only (the Fly volume: ``data redact``).

    Each file is re-read and replaced under its folder's ``flock``, so a record the app
    appends while this runs is kept (and dropped too if it is theirs).

    Parameters
    ----------
    paths : list of str or Path
        Files or folders (hosted: ``/data/hand_logs`` and ``/data/coach_traces``).
    name : str
        The player.
    apply : bool, default False
        Write the changes; otherwise only report them.

    Returns
    -------
    ForgetPlan
        What was (or would be) changed.
    """
    plan = plan_forget(None, name, local=list(paths))
    if apply:
        apply_forget(None, plan)
    return plan
