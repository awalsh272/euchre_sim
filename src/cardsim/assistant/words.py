"""Plain-words sizes shared by every coach line: odds and costs said as frequencies.

Promoted from the two-handed explanations when the four-handed coach needed them too
(the rule of two, see AGENTS.md).
"""

from __future__ import annotations

from fractions import Fraction

__all__ = ["cost_in_words", "odds_in_words"]


def odds_in_words(p: float) -> str:
    """Say a probability as a simple frequency, e.g. ``"about 3 times in 4"``.

    Parameters
    ----------
    p : float
        Probability in [0, 1].

    Returns
    -------
    str
        The nearest fraction with a small denominator (2-6, or 10 when nothing closer).
    """
    if p >= 0.985:
        return "almost always"
    if p <= 0.015:
        return "almost never"
    if p < 0.09:
        return f"about 1 time in {round(1 / p)}"
    if p > 0.91:
        n = round(1 / (1 - p))
        return f"about {n - 1} times in {n}"
    best = min(
        (Fraction(n, d) for d in (2, 3, 4, 5, 6, 10) for n in range(1, d)),
        key=lambda f: (round(abs(float(f) - p), 3), f.denominator),
    )
    if best == Fraction(1, 2):
        return "about half the time"
    return f"about {best.numerator} time{'s' if best.numerator > 1 else ''} in {best.denominator}"


def cost_in_words(ev_lost: float) -> str:
    """Say an expected-points loss as "about a point every N hands like this".

    Parameters
    ----------
    ev_lost : float
        Expected points given up per hand (0 or more).

    Returns
    -------
    str
        Plain-words size of the loss.
    """
    if ev_lost < 0.02:
        return "next to nothing"
    if ev_lost >= 0.75:
        return f"about {round(ev_lost)} point{'s' if round(ev_lost) > 1 else ''} a hand"
    if ev_lost >= 0.4:
        f = Fraction(ev_lost).limit_denominator(4)
        return (f"about {f.numerator} point{'s' if f.numerator > 1 else ''} every "
                f"{f.denominator} hands like this")  # fmt: skip
    return f"about 1 point every {round(1 / ev_lost)} hands like this"
