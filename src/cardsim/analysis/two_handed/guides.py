"""Player guides fitted from bidding-study records.

Turns a study's per-deal solver EVs into rules a player can use at the table, as in
``docs/findings/bid_10k_w200.md``:

- :func:`suit_guide`: a linear model of a suit's EV on its visible features; pick the
  suit with the highest total.
- :func:`call_guide`: for the non-dealer, an integer point count for calling the chosen
  suit (``suit_strength``'s pick, the bots' suit before 2026-12-06) over passing, its
  threshold, the gain of calling at each total, a cautious/aggressive threshold table
  and a trump x bower chart.

Fitted rules are also scored out of fold (K folds by a hash of the seed, see
:func:`folds`), so the reported gains are never measured on the deals a rule was fitted
to. Everything returned is JSON-safe. Only numpy and pandas are needed; the scripts in
``scripts/`` add tree and logistic models on top.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "COUNT_COLS",
    "FEATURES",
    "call_guide",
    "count_rule",
    "fit_linear",
    "folds",
    "mean_se",
    "predict_linear",
    "suit_features",
    "suit_guide",
]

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
"""list of str: visible-card features of one candidate trump suit."""

COUNT_COLS = ["trumps", "right", "left", "off_aces", "voids", "opp_trumps"]
"""list of str: features the integer point count may use."""

FEATURE_LABELS = {
    "trumps": "each visible trump (bowers included)",
    "right": "right bower (on top of being a trump)",
    "left": "left bower (on top of being a trump)",
    "trump_ace": "ace of trump",
    "trump_king": "king of trump",
    "low_trumps": "each of Q, 10, 9 of trump",
    "off_aces": "each off-suit ace",
    "voids": "each void in an off suit",
    "opp_trumps": "each trump on the opponent's face-up cards",
    "opp_bowers": "each bower among them",
    "hand_trumps": "each of your trumps that is in hand, not face up",
}
"""dict: plain-language name of each feature, for display."""


# --------------------------------------------------------------- features
def _eff_suit(card: str, trump: str) -> str:
    if card[0] == "J" and card[1] == PARTNER[trump]:
        return trump
    return card[1]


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
    """Long table: one row per (deal row, candidate suit) with features and EV.

    Parameters
    ----------
    df : pandas.DataFrame
        Study records (``hand``, ``up``, ``opp_up``, ``strength_<suit>``,
        ``ev_<suit>``).

    Returns
    -------
    pandas.DataFrame
        Columns :data:`FEATURES`, ``row`` (index in ``df``), ``suit``, ``strength`` and
        ``ev``.
    """
    out = []
    cols = zip(df.index, df["hand"], df["up"], df["opp_up"], strict=True)
    for idx, hand, up, opp in cols:
        hand, up, opp = hand.split(), up.split(), opp.split()
        for suit in SUITS:
            f = _suit_row(hand, up, opp, LETTER[suit])
            f.update(row=idx, suit=suit, strength=df.at[idx, f"strength_{suit}"],
                     ev=df.at[idx, f"ev_{suit}"])  # fmt: skip
            out.append(f)
    return pd.DataFrame(out)


# ------------------------------------------------------------ statistics
def folds(df: pd.DataFrame, k: int = 5) -> np.ndarray:
    """Cross-validation fold of each row, from its seed (stable across pooling).

    Parameters
    ----------
    df : pandas.DataFrame
        Rows with a ``seed`` column.
    k : int, default 5
        Number of folds.

    Returns
    -------
    numpy.ndarray
        Fold index (0..k-1) per row.
    """
    return (df["seed"].to_numpy().astype(np.int64) * 2654435761 % 2**32) % k


def fit_linear(frame: pd.DataFrame, cols: list[str], target: str = "ev") -> np.ndarray:
    """Least-squares coefficients (intercept first) of ``target`` on ``cols``."""
    X = np.column_stack([np.ones(len(frame)), frame[cols].to_numpy(float)])
    coef, *_ = np.linalg.lstsq(X, frame[target].to_numpy(float), rcond=None)
    return coef


def predict_linear(frame: pd.DataFrame, cols: list[str], coef: np.ndarray) -> np.ndarray:
    """Predictions of a :func:`fit_linear` model."""
    return coef[0] + frame[cols].to_numpy(float) @ coef[1:]


def mean_se(x: Any) -> tuple[float, float, int]:
    """Mean, standard error and n of the non-missing values."""
    x = pd.Series(x, dtype=float).dropna()
    n = len(x)
    return x.mean(), (x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan), n


def _ms(x: Any) -> dict[str, Any]:
    m, se, n = mean_se(x)
    return {"mean": _f(m), "se": _f(se), "n": int(n)}


def _f(x: Any) -> float | None:
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


# ------------------------------------------------------------ suit choice
def suit_pick_oof(sub: pd.DataFrame, long: pd.DataFrame, cols: list[str], k: int = 5):
    """Out-of-fold suit pick and its predicted EV for each row of ``sub``.

    The EV of each suit is regressed on ``cols`` over the other folds' deals, and each
    deal gets the suit with the highest prediction.

    Returns
    -------
    tuple of pandas.Series
        The picked suit and its predicted EV, indexed like ``sub``.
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


def _ev_of(sub: pd.DataFrame, choice: pd.Series) -> np.ndarray:
    vals = np.full(len(sub), np.nan)
    for s in SUITS:
        m = (choice == s).to_numpy()
        vals[m] = sub.loc[m, f"ev_{s}"].to_numpy()
    return vals


def suit_guide(sub: pd.DataFrame, k: int = 5, long: pd.DataFrame | None = None) -> dict:
    """Linear suit-choice rule for one role, with its out-of-fold score.

    Parameters
    ----------
    sub : pandas.DataFrame
        Records of one ``decision_role``.
    k : int, default 5
        Folds for the out-of-fold score.
    long : pandas.DataFrame, optional
        ``suit_features(sub)``, if already computed.

    Returns
    -------
    dict
        ``n``; ``weights`` (``feature``, ``label``, ``points`` per unit, fitted on all
        deals, plus the ``intercept``); ``vs_strength`` (out-of-fold EV gain per deal of
        the linear pick over ``suit_strength``'s, mean/se/n); ``picks_best`` and
        ``strength_picks_best`` (how often each picks the solver's best suit).
    """
    long = suit_features(sub) if long is None else long
    coef = fit_linear(long, FEATURES)
    pick, _ = suit_pick_oof(sub, long, FEATURES, k)
    gain = _ev_of(sub, pick) - _ev_of(sub, sub["best_strength_suit"])
    return {
        "n": len(sub),
        "intercept": _f(coef[0]),
        "weights": [
            {"feature": c, "label": FEATURE_LABELS[c], "points": _f(w)}
            for c, w in zip(FEATURES, coef[1:], strict=True)
        ],
        "vs_strength": _ms(gain),
        "picks_best": _f((pick == sub["best_call"]).mean()),
        "strength_picks_best": _f((sub["best_strength_suit"] == sub["best_call"]).mean()),
    }


# ------------------------------------------------------------- call/pass
def count_rule(
    frame: pd.DataFrame, unit: int = 3, cols: list[str] = COUNT_COLS
) -> tuple[np.ndarray, int]:
    """Integer point count from a linear fit of the gain of calling.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows with ``cols`` and ``gain`` (EV of calling minus EV of passing).
    unit : int, default 3
        Points per visible trump; the other weights are rounded on that scale.
    cols : list of str, default COUNT_COLS
        Features; ``cols[0]`` must be ``"trumps"``.

    Returns
    -------
    tuple of (numpy.ndarray, int)
        Integer weights for ``cols`` and the threshold ("call at t or more") that
        maximizes the total gain on ``frame``.
    """
    coef = fit_linear(frame, cols, "gain")
    weights = np.round(coef[1:] / (coef[1] / unit)).astype(int)
    total = frame[cols].to_numpy(float) @ weights
    gain = frame["gain"].to_numpy()
    cands = np.arange(int(total.min()), int(total.max()) + 2)
    best = max(cands, key=lambda t: gain[total >= t].sum())
    return weights, int(best)


def _verdict(p: float, n: int) -> str:
    if n < 30:
        return "too few"
    return "call" if p >= 2 / 3 else "pass" if p <= 1 / 3 else "close"


def call_guide(nd: pd.DataFrame, unit: int = 3, k: int = 5,
               long: pd.DataFrame | None = None) -> dict:  # fmt: skip
    """Point count, chart and threshold table for the non-dealer's call or pass.

    The chosen suit is ``best_strength_suit`` (what ``HeuristicAgent`` called before the
    linear suit rule became its default on 2026-12-06; the count's weights were fitted
    on it).

    Parameters
    ----------
    nd : pandas.DataFrame
        Non-dealer records (with ``ev_pass``).
    unit : int, default 3
        Points per visible trump.
    k : int, default 5
        Folds for the out-of-fold score.
    long : pandas.DataFrame, optional
        ``suit_features(nd)``, if already computed.

    Returns
    -------
    dict
        ``n``, ``unit``, ``weights`` (``feature``, ``label``, ``points``; zero weights
        dropped), ``threshold``; ``oof_vs_heuristic`` (out-of-fold gain per deal of the
        count, refitted in each fold, over the run's ``heuristic_action``); ``by_total`` (per total:
        ``n``, ``p_call_best``, mean gain of calling, ``verdict``); ``thresholds``
        (threshold - 1, threshold, threshold + 1: call rate and gain over the heuristic,
        in sample); ``chart`` (visible trumps x bowers: verdict, P(call best), mean
        gain, n).
    """
    nd = nd[nd["ev_pass"].notna()]
    long = suit_features(nd) if long is None else long
    chosen = long.set_index(["row", "suit"]).loc[
        list(zip(nd.index, nd["best_strength_suit"], strict=True))]  # fmt: skip
    X = chosen.reset_index(drop=True)
    X.index = nd.index
    ev_call = X["ev"].to_numpy(float)
    ev_pass = nd["ev_pass"].to_numpy(float)
    gain = ev_call - ev_pass
    frame = X.assign(gain=gain)
    heur = (nd["heuristic_action"] != "pass").to_numpy()
    base = np.where(heur, ev_call, ev_pass)  # the heuristic calls this same suit

    weights, t = count_rule(frame, unit)
    total = frame[COUNT_COLS].to_numpy(float) @ weights

    fold = folds(nd, k)
    oof = np.zeros(len(nd), dtype=bool)
    for f in range(k):
        tr, te = fold != f, fold == f
        w, tt = count_rule(frame[tr], unit)
        oof[te] = frame.loc[te, COUNT_COLS].to_numpy(float) @ w >= tt

    by_total = []
    for v in np.unique(total):
        m = total == v
        p = float((gain[m] > 0).mean())
        by_total.append({"points": int(v), "n": int(m.sum()), "p_call_best": _f(p),
                         "gain": _ms(gain[m]), "verdict": _verdict(p, int(m.sum()))})  # fmt: skip

    thresholds = []
    for v in (t - 1, t, t + 1):
        call = total >= v
        rule_gain = np.where(call, ev_call, ev_pass) - base
        thresholds.append({"t": int(v), "call_rate": _f(call.mean()),
                           "vs_heuristic": _ms(rule_gain)})  # fmt: skip

    bowers = np.select([X["right"].eq(1) & X["left"].eq(1), X["right"].eq(1),
                        X["left"].eq(1)], ["both", "right", "left"], "none")  # fmt: skip
    trumps = X["trumps"].clip(upper=6).astype(int)
    chart = []
    for tr_n in sorted(trumps.unique()):
        cells = {}
        for bw in ("none", "left", "right", "both"):
            m = (trumps.to_numpy() == tr_n) & (bowers == bw)
            n = int(m.sum())
            if n:
                p = float((gain[m] > 0).mean())
                cells[bw] = {"n": n, "p_call_best": _f(p), "gain": _f(gain[m].mean()),
                             "verdict": _verdict(p, n)}  # fmt: skip
        chart.append({"trumps": f"{tr_n}+" if tr_n == 6 else str(tr_n), "cells": cells})

    return {
        "n": len(nd),
        "unit": unit,
        "weights": [
            {"feature": c, "label": FEATURE_LABELS[c], "points": int(w)}
            for c, w in zip(COUNT_COLS, weights, strict=True)
            if w
        ],
        "threshold": t,
        "oof_vs_heuristic": _ms(np.where(oof, ev_call, ev_pass) - base),
        "oof_call_rate": _f(oof.mean()),
        "heuristic_call_rate": _f(heur.mean()),
        "by_total": by_total,
        "thresholds": thresholds,
        "chart": chart,
    }
