"""A short-lived ``flock`` on a folder, shared by the log writers and ``data redact``.

The game appends hand records and coach traces to daily files on the volume, and
``cardsim data redact`` (run over ``fly ssh``, in another process) reads such a file,
drops one person's lines and replaces it. Without a lock a line appended between the
read and the replace is lost. Both sides take :func:`folder_lock` on the file's folder:
the writer for one append, ``redact`` for one file's read-and-replace.

The game must never wait long or fail because of the lock: writers pass a short
timeout and write anyway (with a warning) if they don't get it. ``redact`` waits longer
and gives up rather than risk losing a line.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

__all__ = ["LOCK_NAME", "folder_lock"]

log = logging.getLogger(__name__)

LOCK_NAME = ".append.lock"
"""str: The lock file in each locked folder (empty; never read)."""


def _open_lock(folder: Path) -> int:
    path = folder / LOCK_NAME
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    except PermissionError:  # made by another user: flock works on a read-only fd too
        return os.open(path, os.O_RDONLY)
    if hasattr(os, "chown") and os.geteuid() == 0:  # root over fly ssh: leave the lock
        try:  # file to the folder's owner (the app), so the app can still open it
            st = folder.stat()
            os.fchown(fd, st.st_uid, st.st_gid)
        except OSError:
            pass
    return fd


@contextmanager
def folder_lock(folder: str | Path, timeout: float, *, required: bool = False) -> Iterator[bool]:
    """Hold an exclusive ``flock`` on ``folder/.append.lock`` for the ``with`` block.

    Parameters
    ----------
    folder : str or Path
        An existing folder.
    timeout : float
        Seconds to keep trying (polling every 10 ms).
    required : bool, default False
        Raise instead of yielding ``False`` when the lock is not acquired.

    Yields
    ------
    bool
        Whether the lock is held. ``True`` too on a platform without ``flock`` (there is
        nothing to wait for). ``False`` if it timed out or the lock file can't be opened:
        the caller goes on unlocked.

    Raises
    ------
    TimeoutError
        If ``required`` and the lock was not acquired.
    """
    try:
        import fcntl
    except ImportError:  # no flock (Windows): nothing to coordinate with
        yield True
        return
    try:
        fd = _open_lock(Path(folder))
    except OSError as exc:
        if required:
            raise TimeoutError(f"cannot open the lock in {folder} ({exc})") from exc
        yield False
        return
    held = False
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
        if not held and required:
            raise TimeoutError(f"{folder} stayed locked for {timeout:g} s")
        yield held
    finally:
        if held:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
