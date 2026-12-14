"""Upload the web app's hand logs to object storage, off the request path.

With ``play-web --ship-logs`` (off by default; ``CARDSIM_SHIP_LOGS=1`` turns it on) a
:class:`LogShipper` keeps a second copy of the hand logs in a bucket
(:mod:`cardsim.storage`):

* **Sealing.** A closed day (any ``YYYY-MM-DD.jsonl`` before today, UTC) is uploaded
  once, gzip'd, to ``raw/hand_logs/env=<env>/<yyyy>/<day>.jsonl.gz`` and read back to
  check it. A sealed key is never overwritten: if the local file later differs, the new
  version goes beside it as ``.conflict-<n>`` and a warning is logged. Sealed keys and
  conflict copies are written with ``If-None-Match: *``, so the bucket refuses an
  overwrite too (and its policy refuses any unconditional write there).
* **Today's snapshot.** Today's file is uploaded to
  ``raw/hand_logs_today/env=<env>/<day>.jsonl`` (overwritten), at most every
  ``snapshot_every`` seconds, after a hand is written. The gap is wall-clock time, not
  ``time.monotonic``: a suspended Fly machine's monotonic clock stops, so the first
  hand after a long idle spell would otherwise wait for 15 more awake minutes.

The hosted machine suspends when idle, so there are no timers: one background thread
ships at start (sealing any day not sealed yet), when a hand is written
(:meth:`notify`, called by :class:`~cardsim.web.hand_log.HandLog`) and at shutdown
(:meth:`close`, after open hands are logged, with a time limit). Nothing here blocks a
request or raises into the game, and local files are never changed or deleted.

Environments never mix: every key carries ``env=<env>``, and with ``require_env`` (set
for ``development`` logs: ``cardsim data ship-dev`` and a local ``play-web --ship-logs``)
a file is uploaded only if every record in it says that environment.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardsim.storage import ObjectStore, gzip_bytes, sealed_key, sha256, snapshot_key

__all__ = ["LogShipper", "wrong_environment"]

log = logging.getLogger(__name__)


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def wrong_environment(data: bytes, environment: str) -> int:
    """Count the records in JSONL bytes whose ``environment`` is not ``environment``.

    A line that is not a JSON object, or has no ``environment``, counts as wrong.

    Parameters
    ----------
    data : bytes
        Hand-log lines.
    environment : str
        The environment every record should carry.

    Returns
    -------
    int
        How many records do not carry it (0: the file is all ``environment``).
    """
    bad = 0
    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(rec, dict) or rec.get("environment") != environment:
            bad += 1
    return bad


class LogShipper:
    """Ship a hand-log folder to a store in a background thread.

    Parameters
    ----------
    store : ObjectStore
        Where to.
    folder : str or Path
        The hand-log folder (``YYYY-MM-DD.jsonl`` files).
    environment : str
        The logs' environment (``production`` or ``development``): part of every key.
    snapshot_every : float, default 900
        Least seconds between snapshots of today's file (15 minutes).
    today : callable, optional
        Returns today's ``YYYY-MM-DD`` (UTC); for tests.
    require_env : bool, default False
        Upload a file only if every record in it carries ``environment``; a file that
        does not is refused (logged, counted in ``errors``). On for ``development``
        logs, so a production copy in a local folder can never land under
        ``env=development`` (or the other way round).
    """

    def __init__(self, store: ObjectStore, folder: str | Path, environment: str, *,
                 snapshot_every: float = 900.0, today: Any = None,
                 require_env: bool = False) -> None:  # fmt: skip
        self.store = store
        self.require_env = require_env
        self.folder = Path(folder)
        self.environment = environment
        self.snapshot_every = snapshot_every
        self._today = today or _today
        self._sealed: dict[str, str] = {}  # day -> raw sha256 of what is sealed
        self._snapshot: tuple[str, str] | None = None  # (day, sha256) last uploaded
        self._last_snapshot = 0.0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._force = False
        self._thread: threading.Thread | None = None
        self.errors = 0

    # ------------------------------------------------------------------ the game's side
    def start(self) -> None:
        """Start the thread; it seals closed days and snapshots today at once."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="log-shipper", daemon=True)
            self._force = True
            self._wake.set()
            self._thread.start()

    def notify(self) -> None:
        """Note that a hand was written: ship if the last snapshot is old enough.

        Returns at once (only sets a flag); never raises.
        """
        if time.time() - self._last_snapshot >= self.snapshot_every:
            self._wake.set()

    def close(self, timeout: float = 10.0) -> bool:
        """Ship everything once more (sealing and today's snapshot) and stop the thread.

        Called at shutdown after open hands are logged. Gives up after ``timeout``
        seconds (a hanging store must not hold the shutdown).

        Parameters
        ----------
        timeout : float, default 10
            Seconds to wait.

        Returns
        -------
        bool
            Whether the final shipment finished in time.
        """
        if self._thread is None:
            return True
        self._force = True
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout)
        done = not self._thread.is_alive()
        if not done:
            log.warning("log shipper: did not finish within %.0f s at shutdown", timeout)
        return done

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Wait until no shipment is pending or running (for tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._idle.is_set() and not self._wake.is_set():
                return True
            time.sleep(0.01)
        return False

    # ------------------------------------------------------------------ the thread
    def _run(self) -> None:
        while True:
            self._wake.wait()
            self._idle.clear()
            self._wake.clear()
            stopping = self._stop.is_set()  # a stop during this pass gets one more pass
            force, self._force = self._force, False
            self.ship_once(force=force or stopping)
            self._idle.set()
            if stopping:
                return

    def ship_once(self, *, force: bool = False) -> None:
        """Seal closed days and snapshot today (if due, or ``force``); never raises.

        Parameters
        ----------
        force : bool, default False
            Snapshot today even if the last one is recent.
        """
        try:
            self._seal_closed_days()
        except Exception as exc:
            self.errors += 1
            log.warning("log shipper: sealing failed (%s: %s)", type(exc).__name__, exc)
        if force or time.time() - self._last_snapshot >= self.snapshot_every:
            try:
                self._snapshot_today()
            except Exception as exc:
                self.errors += 1
                log.warning("log shipper: snapshot failed (%s: %s)", type(exc).__name__, exc)

    def _check(self, day: str, data: bytes) -> None:
        if self.require_env:
            bad = wrong_environment(data, self.environment)
            if bad:
                raise ValueError(f"{day}.jsonl: {bad} record(s) not in environment "
                                 f"{self.environment!r}; not uploaded")  # fmt: skip

    def plan(self) -> list[str]:
        """Say what :meth:`ship_once` with ``force`` would upload; change nothing.

        Returns
        -------
        list of str
            One line per day file: the key it goes to and why (or why not).
        """
        today, out = self._today(), []
        for day, path in self._days():
            data = path.read_bytes()
            bad = wrong_environment(data, self.environment) if self.require_env else 0
            if bad:
                out.append(f"refuse {path.name}: {bad} record(s) not in {self.environment!r}")
            elif day >= today:
                out.append(f"snapshot {snapshot_key(self.environment, day)}")
            else:
                key = sealed_key(self.environment, day)
                there = self.store.head(key)
                if there is None:
                    out.append(f"seal {key}")
                elif there.meta.get("raw_sha256") == sha256(data):
                    out.append(f"already sealed {key}")
                else:
                    out.append(f"changed since sealed: a conflict copy beside {key}")
        return out

    def _days(self) -> list[tuple[str, Path]]:
        out = []
        for p in sorted(self.folder.glob("????-??-??.jsonl")):
            try:
                datetime.strptime(p.stem, "%Y-%m-%d")
            except ValueError:
                continue
            out.append((p.stem, p))
        return out

    def _seal_closed_days(self) -> None:
        today = self._today()
        for day, path in self._days():
            if day >= today:
                continue
            data = path.read_bytes()
            raw = sha256(data)
            if self._sealed.get(day) == raw:
                continue
            self._seal(day, data, raw)

    def _seal(self, day: str, data: bytes, raw: str, *, again: bool = True) -> None:
        key = sealed_key(self.environment, day)
        there = self.store.head(key)
        if there is not None:
            if there.meta.get("raw_sha256") == raw:
                self._sealed[day] = raw
                return
            n = 1
            while True:  # keep every differing version; never overwrite a sealed key
                other = self.store.head(f"{key}.conflict-{n}")
                if other is None:
                    break
                if other.meta.get("raw_sha256") == raw:
                    self._sealed[day] = raw
                    return
                n += 1
            key = f"{key}.conflict-{n}"
            log.warning("log shipper: %s changed after it was sealed; uploading %s", day, key)
        self._check(day, data)
        body = gzip_bytes(data)
        try:  # If-None-Match: the bucket itself refuses to replace a sealed key
            self.store.put(key, body, {"raw_sha256": raw, "raw_size": str(len(data))},
                           if_none_match=True)  # fmt: skip
        except FileExistsError:
            if not again:
                raise
            # Written since the head above (another shipper?): decide again, which
            # finds it identical or picks the next conflict copy.
            self._seal(day, data, raw, again=False)
            return
        check = self.store.head(key)
        if check is None or check.size != len(body) or check.meta.get("raw_sha256") != raw:
            raise OSError(f"{key}: the upload does not read back as written")
        self._sealed[day] = raw
        log.info("log shipper: sealed %s (%d bytes)", key, len(data))

    def _snapshot_today(self) -> None:
        today = self._today()
        path = self.folder / f"{today}.jsonl"
        self._last_snapshot = time.time()
        if not path.is_file():
            return
        data = path.read_bytes()
        digest = sha256(data)
        if self._snapshot == (today, digest):
            return
        self._check(today, data)
        self.store.put(snapshot_key(self.environment, today), data)
        self._snapshot = (today, digest)
        log.info("log shipper: snapshot %s (%d bytes)", snapshot_key(self.environment, today),
                 len(data))  # fmt: skip
