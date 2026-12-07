"""Shared helpers for the bid-study analysis scripts.

The feature and fitting code lives in :mod:`cardsim.analysis.two_handed.guides` (the dashboard uses
it too); this module re-exports it with the scripts' names. ``load_pooled("a+b")`` pools
runs (duplicate seeds dropped).
"""

from cardsim.analysis.query import load_pooled
from cardsim.analysis.two_handed.guides import (
    FEATURES,
    SUITS,
    fit_linear,
    folds,
    mean_se,
    predict_linear,
    suit_features,
)
from cardsim.analysis.two_handed.guides import suit_pick_oof as linear_suit_ev

__all__ = [
    "FEATURES",
    "SUITS",
    "fit_linear",
    "fmt",
    "folds",
    "linear_suit_ev",
    "load_pooled",
    "mean_se",
    "predict_linear",
    "suit_features",
]


def fmt(m: float, se: float) -> str:
    """``mean ± se`` to three decimals."""
    return f"{m:+.3f} ± {se:.3f}"
