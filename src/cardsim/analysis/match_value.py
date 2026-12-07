"""Match-win probabilities from the distribution of single-hand results.

A match is played to ``target`` points (10 in euchre). If hands are independent and
each hand gives ``(x, y)`` points to us and them with probability ``p(x, y)``,
the chance to win from a score of ``(a, b)`` is

``W(a, b) = sum p(x, y) W(a + x, b + y)``, with ``W = 1`` once ``a >= target`` and
``W = 0`` once ``b >= target``.

This turns a method's points per deal into the match-win rate it implies, and the
table ``W`` is the score-aware value a match-level decision would maximise. It ignores
that the deal alternates (the hand distribution depends on who deals) and that
players change strategy with the score.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import numpy as np

__all__ = ["hand_distribution", "match_win_prob", "match_win_table"]


def hand_distribution(results: Iterable[tuple[int, int]]) -> dict[tuple[int, int], float]:
    """Return the empirical distribution of ``(our points, their points)`` per hand.

    Parameters
    ----------
    results : Iterable[tuple[int, int]]
        One ``(x, y)`` per hand. Hands where nobody scores are dropped.

    Returns
    -------
    dict
        ``(x, y)`` -> probability.
    """
    counts = Counter((int(x), int(y)) for x, y in results if x or y)
    n = sum(counts.values())
    return {k: v / n for k, v in counts.items()} if n else {}


def match_win_table(dist: dict[tuple[int, int], float], target: int = 10) -> np.ndarray:
    """Return ``W[a, b]``, the chance to win the match from score ``(a, b)``.

    Parameters
    ----------
    dist : dict
        ``(x, y)`` -> probability of one hand's points to us and to them (each hand
        gives at least one side points).
    target : int, default 10
        Points needed to win.

    Returns
    -------
    numpy.ndarray
        ``(target, target)`` array of win probabilities.

    Raises
    ------
    ValueError
        If ``dist`` is empty or gives a hand where nobody scores.
    """
    if not dist or any(x <= 0 and y <= 0 for x, y in dist):
        raise ValueError("need a non-empty distribution where every hand scores")
    w = np.zeros((target, target))
    for a in range(target - 1, -1, -1):
        for b in range(target - 1, -1, -1):
            total = 0.0
            for (x, y), p in dist.items():
                na, nb = a + x, b + y
                if na >= target:
                    total += p
                elif nb < target:
                    total += p * w[na, nb]
            w[a, b] = total
    return w


def match_win_prob(dist: dict[tuple[int, int], float], target: int = 10) -> float:
    """Return the chance to win a match from 0-0.

    Parameters
    ----------
    dist : dict
        Hand distribution (see :func:`match_win_table`).
    target : int, default 10
        Points needed to win.

    Returns
    -------
    float
        ``W[0, 0]``.
    """
    return float(match_win_table(dist, target)[0, 0])
