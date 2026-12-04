"""Can a learned call/pass rule for the non-dealer beat the current heuristic?

Usage::

    uv run --with tabulate --with scikit-learn python scripts/call_rule.py RUN[+RUN...] \\
        [--results DIR] [--folds K] [--suit strength|linear] [--pass-shift 0,0.052] [--count-unit 3]

The non-dealer first picks a suit (``--suit``: the current ``suit_strength`` heuristic,
or the fitted linear rule from ``suit_choice.py``), then calls it or passes. Each deal
has the solver's EV for that call and for passing, so every rule is scored on the same
deals. All fitted rules are scored out of fold (K-fold by seed). Rules:

- ``heuristic (current agent)``: ``HeuristicAgent`` as it is (call its suit_strength
  suit if strength >= 6.0). It is the baseline for "vs heuristic" in both suit modes, so
  ``--suit linear`` shows the combined gain of the new suit and call rules.
- ``trumps >= k``: call with at least k visible trumps in the chosen suit.
- ``points``: linear regression of the call's gain over passing on the chosen suit's
  features; call if the predicted gain is positive. Printed as a point count.
- ``logistic``: logistic regression of "calling is better", weighted by how much it
  matters (|gain|), so it minimizes EV lost rather than mistakes.
- ``tree d2`` / ``tree d3``: shallow decision trees with the same weights (printed).
- ``point count (integers)``: the points rule on fewer features, rounded so one trump is
  ``--count-unit`` points (default 3: at 2 the rounding loses about 0.006 per deal on 10k
  deals), with the threshold that maximizes EV in the training folds.
- ``oracle``: call exactly when the solver says calling is better (a ceiling).

``--pass-shift`` subtracts a constant from the pass EV, for sensitivity to the dealer
model: the heuristic dealer overstates passing by about 0.052 relative to the nested
dealer (see docs/findings/pilot_2k_w200.md, section g). Each shift is a separate table.

For the first shift the script also prints player guides (see docs/prior_work.md): the
integer point count with the gain of calling at each total and at thresholds one
below and above the fitted one (aggressive and cautious versions), a trump-count x bower chart
labelled call / pass / close (the solver prefers calling at least 2 times in 3, at most
1 in 3, or in between), and EV against tree size, to pick the simplest tree worth using.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from study_common import (
    FEATURES,
    fit_linear,
    fmt,
    folds,
    linear_suit_ev,
    load_pooled,
    mean_se,
    predict_linear,
    suit_features,
)

ap = argparse.ArgumentParser()
ap.add_argument("runs", help="run id, or several joined with +")
ap.add_argument("--results", default="results")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--suit", choices=["strength", "linear"], default="strength")
ap.add_argument("--pass-shift", default="0,0.052", help="comma-separated pass EV shifts")
ap.add_argument("--count-unit", type=int, default=3, help="points per trump in the count")
args = ap.parse_args()

df = load_pooled(args.runs, args.results)
nd = df[df["decision_role"] == "non_dealer"].copy()
long = suit_features(nd)
COLS = list(FEATURES)

if args.suit == "strength":
    nd["suit"] = nd["best_strength_suit"]
else:
    nd["suit"], _ = linear_suit_ev(nd, long, COLS, args.folds)

# Features of the chosen suit, one row per deal.
chosen = long.set_index(["row", "suit"]).loc[list(zip(nd.index, nd["suit"], strict=True))]
X = chosen[[*COLS, "strength"]].reset_index(drop=True)
X.index = nd.index
ev_call = chosen["ev"].to_numpy()
fold = folds(nd, args.folds)


def oof(make_model, cols, y, w=None) -> np.ndarray:
    """Out-of-fold class predictions of a scikit-learn classifier."""
    out = np.zeros(len(nd), dtype=bool)
    for f in range(args.folds):
        tr, te = fold != f, fold == f
        m = make_model()
        kw = {}
        if w is not None:
            # Pipelines take sample weights per step.
            kw = {f"{m.steps[-1][0]}__sample_weight": w[tr]} if hasattr(m, "steps") else {
                "sample_weight": w[tr]}  # fmt: skip
        m.fit(X.loc[tr, cols], y[tr], **kw)
        out[te] = m.predict(X.loc[te, cols]).astype(bool)
    return out


def oof_points(gain: np.ndarray) -> np.ndarray:
    """Out-of-fold "predicted gain > 0" from a linear model of the gain."""
    frame = X.assign(gain=gain)
    out = np.zeros(len(nd), dtype=bool)
    for f in range(args.folds):
        tr, te = fold != f, fold == f
        coef = fit_linear(frame[tr], COLS, "gain")
        out[te] = predict_linear(frame[te], COLS, coef) > 0
    return out


COUNT_COLS = ["trumps", "right", "left", "off_aces", "voids", "opp_trumps"]


def count_rule(frame: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Integer point count from a linear fit of the gain (one trump = ``--count-unit``).

    The threshold is the integer total that maximizes EV on ``frame``.
    """
    coef = fit_linear(frame, COUNT_COLS, "gain")
    weights = np.round(coef[1:] / (coef[1] / args.count_unit)).astype(int)
    total = frame[COUNT_COLS].to_numpy(float) @ weights
    gain = frame["gain"].to_numpy()
    cands = np.arange(int(total.min()), int(total.max()) + 2)
    best = max(cands, key=lambda t: gain[total >= t].sum())
    return weights, int(best)


def oof_count(gain: np.ndarray) -> np.ndarray:
    """Out-of-fold "count >= threshold" for each deal."""
    frame = X.assign(gain=gain)
    out = np.zeros(len(nd), dtype=bool)
    for f in range(args.folds):
        tr, te = fold != f, fold == f
        weights, t = count_rule(frame[tr])
        out[te] = frame.loc[te, COUNT_COLS].to_numpy(float) @ weights >= t
    return out


def verdict(p: float, n: int) -> str:
    """Chart label: call/pass when the solver agrees at least 2 times in 3."""
    if n < 30:
        return "too few"
    return "call" if p >= 2 / 3 else "pass" if p <= 1 / 3 else "close"


def player_guides(gain: np.ndarray, base: np.ndarray) -> None:
    """Print the integer count, its EV by total, the trump x bower chart, tree curve."""
    frame = X.assign(gain=gain)
    weights, t = count_rule(frame)
    print("### Point count for players (fitted on all deals)\n")
    print(pd.Series(weights, index=COUNT_COLS).to_markdown())
    print(f"\nCall the chosen suit at **{t} points or more**.\n")
    total = frame[COUNT_COLS].to_numpy(float) @ weights
    rows = []
    for v in np.unique(total):
        m = total == v
        gm, gse, n = mean_se(gain[m])
        p = (gain[m] > 0).mean()
        rows.append({"points": int(v), "n": n, "P(call best)": f"{p:.0%}",
                     "gain of calling": fmt(gm, gse) if n > 1 else "",
                     "verdict": verdict(p, n)})  # fmt: skip
    print(pd.DataFrame(rows).to_markdown(index=False))
    print()

    print("Cautious / aggressive: the same weights, threshold moved by one.\n")
    rows = []
    for v in (t - 1, t, t + 1):
        call = total >= v
        dm, dse, _ = mean_se(np.where(call, ev_call, ev_pass) - base)
        rows.append({"call at": v, "call rate": f"{call.mean():.1%}", "vs heuristic": fmt(dm, dse)})
    print(pd.DataFrame(rows).to_markdown(index=False))
    print()

    print("### Chart: visible trumps x bowers in the chosen suit\n")
    print("Each cell: verdict, P(calling is best), mean gain of calling, n.\n")
    bowers = np.select([X["right"].eq(1) & X["left"].eq(1), X["right"].eq(1),
                        X["left"].eq(1)], ["both", "right", "left"], "none")  # fmt: skip
    trumps = X["trumps"].clip(upper=6).astype(int).astype(str).replace("6", "6+")
    cells = pd.DataFrame({"trumps": trumps, "bowers": bowers, "gain": gain})
    grid = {}
    for (tr, bw), g in cells.groupby(["trumps", "bowers"]):
        p = (g["gain"] > 0).mean()
        grid.setdefault(tr, {})[bw] = (f"{verdict(p, len(g))} {p:.0%} "
                                       f"{g['gain'].mean():+.2f} (n={len(g)})")  # fmt: skip
    chart = pd.DataFrame(grid).T.reindex(columns=["none", "left", "right", "both"]).fillna("")
    print(chart.sort_index().to_markdown())
    print()

    print("### Tree size vs EV (out of fold)\n")
    better, w = gain > 0, np.abs(gain)
    rows = []
    for d in range(1, 6):
        call = oof(tree(d), COLS, better, w)
        dm, dse, _ = mean_se(np.where(call, ev_call, ev_pass) - base)
        leaves = tree(d)().fit(X[COLS], better, sample_weight=w).get_n_leaves()
        rows.append({"depth": d, "leaves": leaves, "vs heuristic": fmt(dm, dse)})
    print(pd.DataFrame(rows).to_markdown(index=False))
    print()


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def tree(depth: int):
    return lambda: DecisionTreeClassifier(max_depth=depth, min_samples_leaf=50, random_state=0)


heur_call = (nd["heuristic_action"] != "pass").to_numpy()
# The current agent calls its suit_strength suit, whatever --suit says.
ev_strength = np.array([nd.at[i, f"ev_{s}"] for i, s in nd["best_strength_suit"].items()])
print(f"# Non-dealer call/pass rules: {args.runs} ({len(nd)} deals, suit rule: {args.suit})\n")
if args.suit == "strength":
    same = (nd.loc[heur_call, "heuristic_action"] == nd.loc[heur_call, "suit"]).mean()
    print(f"Check: when the heuristic calls, it calls the chosen suit {same:.1%} of the time.\n")

for i_shift, shift in enumerate(float(s) for s in args.pass_shift.split(",")):
    ev_pass = nd["ev_pass"].to_numpy() - shift
    gain = ev_call - ev_pass
    better = gain > 0
    w = np.abs(gain)
    rules = {
        "heuristic (current agent)": heur_call,
        "trumps >= 3": X["trumps"].to_numpy() >= 3,
        "trumps >= 4": X["trumps"].to_numpy() >= 4,
        "points (linear)": oof_points(gain),
        "point count (integers)": oof_count(gain),
        "logistic": oof(logistic, COLS, better, w),
        "tree d2": oof(tree(2), COLS, better, w),
        "tree d3": oof(tree(3), COLS, better, w),
        "oracle": better,
    }
    base = np.where(heur_call, ev_strength, ev_pass)
    rows = []
    for name, call in rules.items():
        ev = base if name.startswith("heuristic") else np.where(call, ev_call, ev_pass)
        m, se, n = mean_se(ev)
        dm, dse, _ = mean_se(ev - base)
        rows.append({"rule": name, "n": n, "call rate": f"{call.mean():.1%}",
                     "agrees w/ oracle": f"{(call == better).mean():.1%}",
                     "mean ev": fmt(m, se), "vs heuristic": fmt(dm, dse)})  # fmt: skip
    print(f"## Pass EV shifted by -{shift:g}\n")
    print(pd.DataFrame(rows).to_markdown(index=False))
    print()

    coef = fit_linear(X.assign(gain=gain), COLS, "gain")
    print("Points rule (fitted on all deals): call if the sum is above 0.\n")
    print(pd.Series(coef, index=["start at", *COLS]).round(2).to_markdown())
    print()
    t = tree(2)().fit(X[COLS], better, sample_weight=w)
    print("Depth-2 tree (fitted on all deals; class True = call):\n")
    print("```\n" + export_text(t, feature_names=COLS) + "```\n")
    if i_shift == 0:
        player_guides(gain, base)

print(
    "Notes: rule EVs use the solver's per-deal EVs (200 worlds each), so the oracle row is "
    "optimistic by the noise it selects. Play after the bid is double-dummy per world "
    "(strategy fusion). Fitted rules are judged only on deals outside their training folds."
)
