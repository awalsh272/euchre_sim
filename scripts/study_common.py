"""Shared helpers for the bid-study analysis scripts.

``load_pooled("a+b")`` pools runs (duplicate seeds dropped); ``suit_features`` gives one
row per (deal, candidate trump) with visible-card features richer than the stored ones;
``folds`` assigns each deal a cross-validation fold from its seed, so pooled runs split
the same way whatever order they were run in.
"""

import numpy as np
import pandas as pd

from cardsim.analysis.query import load_run

SUITS = ["clubs", "diamonds", "hearts", "spades"]
LETTER = {"clubs": "C", "diamonds": "D", "hearts": "H", "spades": "S"}
PARTNER = {"C": "S", "S": "C", "D": "H", "H": "D"}  # same colour: left bower's suit

FEATURES = [
    "trumps",  # own visible trumps, bowers included
    "right",
    "left",
    "trump_ace",
    "trump_king",
    "low_trumps",  # Q, T, 9 of trump
    "off_aces",
    "voids",  # off suits with no own visible card
    "opp_trumps",  # trumps on the opponent's face-up cards
    "opp_bowers",
    "hand_trumps",  # of the own trumps, how many are in hand (not on the table)
]


def load_pooled(spec: str, results: str = "results") -> pd.DataFrame:
    """Load runs joined with ``+`` and drop repeated (seed, role) rows."""
    df = pd.concat([load_run(r, results) for r in spec.split("+")], ignore_index=True)
    return df.drop_duplicates(subset=["seed", "decision_role"]).reset_index(drop=True)


def _eff_suit(card: str, trump: str) -> str:
    r, s = card[0], card[1]
    if r == "J" and s == PARTNER[trump]:
        return trump
    return s


def _suit_row(hand: list[str], up: list[str], opp_up: list[str], trump: str) -> dict:
    mine = hand + up
    t = [c for c in mine if _eff_suit(c, trump) == trump]
    opp_t = [c for c in opp_up if _eff_suit(c, trump) == trump]
    present = {_eff_suit(c, trump) for c in mine}
    return {
        "trumps": len(t),
        "right": int(f"J{trump}" in mine),
        "left": int(f"J{PARTNER[trump]}" in mine),
        "trump_ace": int(f"A{trump}" in mine),
        "trump_king": int(f"K{trump}" in mine),
        "low_trumps": sum(c[0] in "QT9" and c[1] == trump for c in mine),
        "off_aces": sum(c[0] == "A" and c[1] != trump for c in mine),
        "voids": sum(s not in present for s in "CDHS" if s != trump),
        "opp_trumps": len(opp_t),
        "opp_bowers": sum(c[0] == "J" for c in opp_t),
        "hand_trumps": sum(_eff_suit(c, trump) == trump for c in hand),
    }


def suit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (deal row, suit) with FEATURES, strength and ev."""
    out = []
    for idx, row in df.iterrows():
        hand, up, opp = row["hand"].split(), row["up"].split(), row["opp_up"].split()
        for suit in SUITS:
            f = _suit_row(hand, up, opp, LETTER[suit])
            f.update(row=idx, suit=suit, strength=row[f"strength_{suit}"], ev=row[f"ev_{suit}"])
            out.append(f)
    return pd.DataFrame(out)


def folds(df: pd.DataFrame, k: int = 5) -> np.ndarray:
    """Cross-validation fold of each row, from its seed (stable across pooling)."""
    return (df["seed"].to_numpy() * 2654435761 % 2**32) % k


def fit_linear(long: pd.DataFrame, cols: list[str], target: str = "ev") -> np.ndarray:
    """Least-squares coefficients (intercept first) of ``target`` on ``cols``."""
    X = np.column_stack([np.ones(len(long)), long[cols].to_numpy(float)])
    coef, *_ = np.linalg.lstsq(X, long[target].to_numpy(float), rcond=None)
    return coef


def predict_linear(long: pd.DataFrame, cols: list[str], coef: np.ndarray) -> np.ndarray:
    """Predictions of a :func:`fit_linear` model."""
    return coef[0] + long[cols].to_numpy(float) @ coef[1:]


def linear_suit_ev(
    sub: pd.DataFrame, long: pd.DataFrame, cols: list[str], k: int = 5
) -> tuple[pd.Series, pd.Series]:
    """Out-of-fold suit pick and its predicted EV for each row of ``sub``.

    The EV of each suit is regressed on ``cols`` over the other folds' deals, and each
    deal gets the suit with the highest prediction.
    """
    fold = pd.Series(folds(sub, k), index=sub.index)
    long = long.assign(fold=fold.loc[long["row"]].to_numpy())
    pred = pd.Series(np.nan, index=long.index)
    for f in range(k):
        train, test = long["fold"] != f, long["fold"] == f
        pred[test] = predict_linear(long[test], cols, fit_linear(long[train], cols))
    long = long.assign(pred=pred)
    best = long.loc[long.groupby("row")["pred"].idxmax()]
    suit = pd.Series(best["suit"].to_numpy(), index=best["row"].to_numpy()).loc[sub.index]
    ev = pd.Series(best["pred"].to_numpy(), index=best["row"].to_numpy()).loc[sub.index]
    return suit, ev


def mean_se(x) -> tuple[float, float, int]:
    """Mean, standard error and n of the non-missing values."""
    x = pd.Series(x, dtype=float).dropna()
    n = len(x)
    return x.mean(), (x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan), n


def fmt(m: float, se: float) -> str:
    """``mean ± se`` to three decimals."""
    return f"{m:+.3f} ± {se:.3f}"
