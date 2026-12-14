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

**Heartbeat.** After every pass the shipper overwrites ``raw/_status/env=<env>.json``
with its state (:meth:`LogShipper.status`): when the last pass succeeded, the last
error, the error count, the last sealed day and the newest local hand. Writing it never
raises; a failure is logged and counted apart. ``cardsim data status`` reads it (a
scheduled GitHub Action runs that daily) and fails when :func:`heartbeat_problems`
finds a problem, and ``/healthz?deep=1`` shows the same state from inside the app.
Failures are logged at ``ERROR``.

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

from cardsim import __version__
from cardsim.storage import (
    ObjectStore,
    gzip_bytes,
    sealed_key,
    sha256,
    snapshot_key,
    status_key,
)

__all__ = ["HEARTBEAT_SCHEMA", "LogShipper", "heartbeat_problems", "wrong_environment"]

HEARTBEAT_SCHEMA = 1
"""int: Version of the heartbeat object's fields."""

log = logging.getLogger(__name__)


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _iso(t: float | None) -> str | None:
    """Return a POSIX time as ``YYYY-MM-DDTHH:MM:SS.mmm+00:00``, or ``None``."""
    return None if t is None else datetime.fromtimestamp(t, UTC).isoformat(timespec="milliseconds")


def _time(value: Any) -> float | None:
    """Parse :func:`_iso`'s output (or a datetime) back to a POSIX time; ``None`` if absent."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.timestamp()
    return datetime.fromisoformat(str(value)).timestamp()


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
    heartbeat : bool, default True
        Write ``raw/_status/env=<env>.json`` after every pass (off for the one-off
        ``cardsim data ship-dev``).

    Attributes
    ----------
    errors : int
        Failed seals or snapshots so far.
    heartbeat_errors : int
        Heartbeats that could not be written.
    last_ok, last_error : float or None
        POSIX time of the end of the last pass without an error, and of the last error.
    last_error_message : str or None
        What the last error was.
    """

    def __init__(self, store: ObjectStore, folder: str | Path, environment: str, *,
                 snapshot_every: float = 900.0, today: Any = None,
                 require_env: bool = False, heartbeat: bool = True) -> None:  # fmt: skip
        self.store = store
        self.heartbeat = heartbeat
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
        self.heartbeat_errors = 0
        self.started = time.time()
        self.last_ok: float | None = None
        self.last_error: float | None = None
        self.last_error_message: str | None = None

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
            log.error("log shipper: did not finish within %.0f s at shutdown", timeout)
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
        ok = True
        try:
            self._seal_closed_days()
        except Exception as exc:
            ok = self._failed("sealing", exc)
        if force or time.time() - self._last_snapshot >= self.snapshot_every:
            try:
                self._snapshot_today()
            except Exception as exc:
                ok = self._failed("snapshot", exc)
        if ok:
            self.last_ok = time.time()
        if self.heartbeat:
            self.write_heartbeat()

    def _failed(self, what: str, exc: Exception) -> bool:
        """Count and log a failed step at ``ERROR``; return ``False`` (the pass failed)."""
        self.errors += 1
        self.last_error = time.time()
        self.last_error_message = f"{what} failed ({type(exc).__name__}: {exc})"[:300]
        log.error("log shipper: %s", self.last_error_message)
        return False

    # ------------------------------------------------------------------ the heartbeat
    def _last_hand(self) -> float | None:
        """Return the newest local day file's modification time (the last hand written)."""
        times = [p.stat().st_mtime for _, p in self._days()]
        return max(times) if times else None

    def state(self) -> str:
        """Say how shipping stands: ``starting``, ``ok`` or ``error``.

        Returns
        -------
        str
            ``error`` when the last error is newer than the last success, ``starting``
            before the first pass ends, else ``ok``.
        """
        if self.last_error is not None and (self.last_ok is None or
                                            self.last_error >= self.last_ok):  # fmt: skip
            return "error"
        return "ok" if self.last_ok is not None else "starting"

    def status(self, *, public: bool = False) -> dict[str, Any]:
        """Return the shipper's state, as the heartbeat object holds it.

        Parameters
        ----------
        public : bool, default False
            Leave out the error message (for ``/healthz?deep=1``, which anyone can read);
            only its kind (the exception's name) is kept.

        Returns
        -------
        dict
            ``schema``, ``environment``, ``state`` (see :meth:`state`), ``updated``,
            ``started``, ``last_ok``, ``last_error``, ``last_error_message``,
            ``errors``, ``heartbeat_errors``, ``last_sealed_day``, ``last_hand``,
            ``snapshot_every`` and ``version``. Times are ISO 8601, UTC.
        """
        try:
            last_hand = self._last_hand()
        except OSError:
            last_hand = None
        out: dict[str, Any] = {
            "schema": HEARTBEAT_SCHEMA,
            "environment": self.environment,
            "state": self.state(),
            "updated": _iso(time.time()),
            "started": _iso(self.started),
            "last_ok": _iso(self.last_ok),
            "last_error": _iso(self.last_error),
            "last_error_message": self.last_error_message,
            "errors": self.errors,
            "heartbeat_errors": self.heartbeat_errors,
            "last_sealed_day": max(self._sealed) if self._sealed else None,
            "last_hand": _iso(last_hand),
            "snapshot_every": self.snapshot_every,
            "version": __version__,
        }
        if public:
            msg = out.pop("last_error_message")
            out["last_error_kind"] = msg.split("(", 1)[1].split(":", 1)[0] if msg else None
        return out

    def write_heartbeat(self) -> bool:
        """Overwrite ``raw/_status/env=<env>.json`` with :meth:`status`; never raises.

        Returns
        -------
        bool
            Whether it was written (a failure is logged at ``ERROR`` and counted in
            ``heartbeat_errors``).
        """
        try:
            body = json.dumps(self.status(), indent=1, sort_keys=True).encode()
            self.store.put(status_key(self.environment), body)
        except Exception as exc:
            self.heartbeat_errors += 1
            log.error("log shipper: heartbeat not written (%s: %s)", type(exc).__name__, exc)
            return False
        return True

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


def heartbeat_problems(heartbeat: dict[str, Any] | None, *, newest_log: Any = None,
                       app: dict[str, Any] | None = None,
                       slack: float = 1800.0) -> list[str]:  # fmt: skip
    """Say what is wrong with hand-log shipping, from its heartbeat (``cardsim data status``).

    A healthy shipper passes at least every ``snapshot_every`` seconds while hands are
    being written (:meth:`LogShipper.notify`), and writes the heartbeat after every pass.
    So each check below holds while shipping works, whatever the machine's idle spells:

    * the heartbeat exists;
    * its last error is not newer than its last success;
    * its newest local hand is no more than ``snapshot_every + slack`` newer than its
      last success (a hand that did not ship);
    * the newest hand-log object in the bucket is not more than ``slack`` newer than the
      heartbeat (heartbeats not being written);
    * if the app was asked (``app``, from ``/healthz?deep=1``): it ships, it is not in
      error, and its last hand is no more than ``snapshot_every + slack`` newer than the
      heartbeat's last success (the shipper stopped, or the store went missing).

    Parameters
    ----------
    heartbeat : dict or None
        The heartbeat object (``None``: there is none).
    newest_log : datetime, str or float, optional
        When the newest object under the environment's ``raw/hand_logs*`` prefixes was
        written.
    app : dict, optional
        The ``shipper`` part of the app's ``/healthz?deep=1``.
    slack : float, default 1800
        Seconds of leeway for clocks and pass durations.

    Returns
    -------
    list of str
        One line per problem; empty when all is well.
    """
    if heartbeat is None:
        out = ["no heartbeat: shipping has never run with a heartbeat, or cannot write one"]
        if app is not None and app.get("state") not in ("ok", "starting"):
            out.append(f"the app says shipping is {app.get('state')}"
                       f"{': ' + str(app['reason']) if app.get('reason') else ''}")  # fmt: skip
        return out
    out = []
    every = float(heartbeat.get("snapshot_every") or 900.0)
    ok, err = _time(heartbeat.get("last_ok")), _time(heartbeat.get("last_error"))
    updated = _time(heartbeat.get("updated"))
    if err is not None and (ok is None or err >= ok):
        out.append(f"last error {heartbeat.get('last_error')} is newer than the last success "
                   f"({heartbeat.get('last_ok') or 'never'}): "
                   f"{heartbeat.get('last_error_message') or 'no message'}")  # fmt: skip
    hand = _time(heartbeat.get("last_hand"))
    if hand is not None and (ok is None or hand > ok + every + slack):
        out.append(f"a hand written at {heartbeat.get('last_hand')} had not shipped by the "
                   f"last success ({heartbeat.get('last_ok') or 'never'})")  # fmt: skip
    if heartbeat.get("heartbeat_errors"):
        out.append(f"{heartbeat['heartbeat_errors']} heartbeat(s) could not be written")
    newest = _time(newest_log)
    if newest is not None and (updated is None or newest > updated + slack):
        out.append(f"the heartbeat ({heartbeat.get('updated')}) is older than the newest "
                   f"hand log in the bucket ({_iso(newest)}): heartbeats are not being "
                   "written")  # fmt: skip
    if app is not None:
        state = app.get("state")
        if state not in ("ok", "starting"):
            out.append(f"the app says shipping is {state}"
                       f"{': ' + str(app['reason']) if app.get('reason') else ''}")  # fmt: skip
        app_hand = _time(app.get("last_hand"))
        if app_hand is not None and (ok is None or app_hand > ok + every + slack):
            since = heartbeat.get("last_ok") or "never"
            out.append(f"the app's last hand ({app.get('last_hand')}) is newer than the "
                       f"heartbeat's last success ({since})")  # fmt: skip
    return out
