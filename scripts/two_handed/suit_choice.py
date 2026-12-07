"""How well do simple rules pick the trump suit, and can a fitted rule do better?

Usage::

    uv run --with tabulate python scripts/two_handed/suit_choice.py RUN[+RUN...] [--results DIR] [--folds K]

For each role (non-dealer, stuck dealer) every deal has the solver's EV for all four
trump suits, so any suit-picking rule can be scored on the same deals. Rules:

- ``suit_strength``: the current heuristic (``best_strength_suit``).
- ``most_trumps``: most visible trumps, ties broken by strength.
- ``linear``: EV regressed on the suit's visible features (see ``study_common.FEATURES``);
  pick the suit with the highest prediction. Scored out of fold (K-fold by seed), so it is
  never judged on deals it was fitted to.
- ``oracle``: the suit with the highest solver EV (``best_call``). Its EV is biased
  upward by PIMC noise (it picks noise as well as signal), so regret against it is a
  slight overstatement.

Reported per rule: mean EV of the chosen suit, regret vs oracle, how often it picks the
oracle's suit, and the paired difference against ``suit_strength`` (mean ± SE over deals).
For the non-dealer, also restricted to deals where the heuristic would call, where the
choice actually matters to play.
"""

import argparse

import numpy as np
import pandas as pd
from study_common import (
    FEATURES,
    SUITS,
    fit_linear,
    fmt,
    linear_suit_ev,
    load_pooled,
    mean_se,
    suit_features,
)

ap = argparse.ArgumentParser()
ap.add_argument("runs", help="run id, or several joined with +")
ap.add_argument("--results", default="results")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--with-strength", action="store_true", help="add suit_strength as a feature")
args = ap.parse_args()

df = load_pooled(args.runs, args.results)
X_COLS = [*FEATURES, "strength"] if args.with_strength else list(FEATURES)


def pick_linear(sub: pd.DataFrame, long: pd.DataFrame) -> pd.Series:
    """Out-of-fold linear pick for each row of ``sub``."""
    return linear_suit_ev(sub, long, X_COLS, args.folds)[0]


def ev_of(sub: pd.DataFrame, choice: pd.Series) -> np.ndarray:
    vals = np.full(len(sub), np.nan)
    for s in SUITS:
        m = (choice == s).to_numpy()
        vals[m] = sub.loc[m, f"ev_{s}"].to_numpy()
    return vals


def report(sub: pd.DataFrame, choices: dict[str, pd.Series], title: str) -> None:
    oracle = ev_of(sub, choices["oracle"])
    base = ev_of(sub, choices["suit_strength"])
    rows = []
    for name, ch in choices.items():
        ev = ev_of(sub, ch)
        m, se, n = mean_se(ev)
        rm, rse, _ = mean_se(oracle - ev)
        dm, dse, _ = mean_se(ev - base)
        hit = (ch == choices["oracle"]).mean()
        rows.append({"rule": name, "n": n, "mean ev": fmt(m, se), "regret": fmt(rm, rse),
                     "picks best": f"{hit:.1%}", "vs suit_strength": fmt(dm, dse)})  # fmt: skip
    print(f"### {title}\n")
    print(pd.DataFrame(rows).to_markdown(index=False))
    print()


print(f"# Suit choice: {args.runs} ({df['seed'].nunique()} deals)\n")
for role in ["non_dealer", "dealer_stuck"]:
    sub = df[df["decision_role"] == role]
    long = suit_features(sub)
    choices = {"suit_strength": sub["best_strength_suit"]}
    best_by_trumps = long.sort_values(["trumps", "strength"]).groupby("row").tail(1)
    choices["most_trumps"] = pd.Series(
        best_by_trumps["suit"].to_numpy(), index=best_by_trumps["row"].to_numpy()
    ).loc[sub.index]
    choices["linear (out of fold)"] = pick_linear(sub, long)
    choices["oracle"] = sub["best_call"]
    report(sub, choices, f"{role}: all deals")
    if role == "non_dealer":
        calls = sub["heuristic_action"] != "pass"
        report(sub[calls], {k: v[calls] for k, v in choices.items()},
               "non_dealer: deals where the heuristic calls")  # fmt: skip

    coef = fit_linear(long, X_COLS)
    print(f"Linear EV model for {role}, fitted on all {len(sub)} deals "
          "(EV per unit of each feature, others held fixed):\n")  # fmt: skip
    print(pd.Series(coef, index=["intercept", *X_COLS]).round(3).to_markdown())
    print()

print(
    "Notes: the oracle's EV includes PIMC noise it selected for, so regret is slightly "
    "overstated. Dealer EVs assume double-dummy play after the bid (strategy fusion)."
)
