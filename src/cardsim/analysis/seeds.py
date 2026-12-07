"""Seeds derived from a tracked position, shared by every variant's advice."""

from __future__ import annotations

import hashlib
import json
from typing import Any

__all__ = ["position_seed"]


def position_seed(tracker: Any) -> int:
    """Return a random seed that depends only on the tracked position.

    The seed hashes the rules, the player's initial view and every event so far
    (``tracker.to_dict()``), so two trackers in the same position (for example the live
    hand and one replayed to that point) give the same seed, and any other position
    gives a different one.

    Parameters
    ----------
    tracker : TableTracker or FourHandedTracker
        The hand so far, from the player's seat.

    Returns
    -------
    int
        A 64-bit seed for :func:`numpy.random.default_rng`.
    """
    record = json.dumps(tracker.to_dict(), sort_keys=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(record.encode()).digest()[:8], "big")
