"""Compare bid studies of the same deals that differ only in ``pass_mode``.

Usage::

    uv run python scripts/two_handed/compare_pass_modes.py RUN_ID [RUN_ID ...] [--results DIR]

The runs must share the base seed and samples. They may cover different numbers of
deals; only the deals they share are compared. The call options are then evaluated
on identical worlds, so only the pass value differs. For each dealer model the script
prints the pass value, the call rate and the ``call_threshold`` curve. A
strength-based dealer (``heuristic``) flatters passing; an ``omniscient`` dealer
undervalues it; ``nested`` (the dealer's own PIMC) lies between them.
"""

import argparse

import numpy as np
import pandas as pd

from cardsim.analysis.query import load_manifest, load_run

SUITS = ["clubs", "diamonds", "hearts", "spades"]
CALLS = [f"ev_{s}" for s in SUITS]

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--results", default="results")
args = ap.parse_args()

runs: dict[str, pd.DataFrame] = {}
for rid in args.runs:
    mode = load_manifest(rid, args.results)["pass_mode"]
    df = load_run(rid, args.results)
    runs[mode] = df[df.decision_role == "non_dealer"].set_index("deal_index").sort_index()
common = sorted(set.intersection(*(set(df.index) for df in runs.values())))
runs = {k: v.loc[common] for k, v in runs.items()}
ref = next(iter(runs.values()))
for name, df in runs.items():
    assert (df.hand == ref.hand).all() and (df.up == ref.up).all(), f"{name}: other deals"
    same = np.allclose(df[CALLS].to_numpy(), ref[CALLS].to_numpy())
    note = "" if same else " (worlds drawn differently; compare means, not rows)"
    print(f"{name}: call EVs identical to first run: {same}{note}")
print(f"deals compared: {len(common)}")


def se(x):
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


bc = {name: df[CALLS].max(axis=1) for name, df in runs.items()}  # each run's own calls
print("\nmodel        ev_pass         call rate      mean best_ev")
for name, df in runs.items():
    call = bc[name] > df.ev_pass
    best = np.maximum(bc[name], df.ev_pass)
    print(f"{name:<11}{df.ev_pass.mean():7.3f} ± {se(df.ev_pass):.3f}"
          f"{call.mean():9.3f} ± {se(call):.3f}{best.mean():12.3f}")  # fmt: skip
names = list(runs)
for i, a in enumerate(names):
    for b in names[i + 1 :]:
        d = runs[a].ev_pass - runs[b].ev_pass
        flip = (bc[a] > runs[a].ev_pass) != (bc[b] > runs[b].ev_pass)
        print(f"ev_pass {a} - {b}: {d.mean():.3f} ± {se(d):.3f} (paired); "
              f"call/pass label differs on {flip.mean():.3f}")  # fmt: skip

print("\nP(call is best) by visible trumps in the best_call suit")
tr = np.array([ref.at[i, f"trumps_{s}"] for i, s in ref.best_call.items()])
rows = []
for k in sorted(set(tr)):
    m = tr == k
    if m.sum() < 20:
        continue
    row = {"trumps": int(k), "n": int(m.sum())}
    for name, df in runs.items():
        row[name] = float((bc[name] > df.ev_pass)[m].mean())
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))

print("\ncall_threshold curve (call best_strength_suit if best_strength >= t)")
strength_ev = {
    name: np.array([df.at[i, f"ev_{s}"] for i, s in df.best_strength_suit.items()])
    for name, df in runs.items()
}
rows = []
for t in np.arange(3.0, 8.51, 0.25):
    callm = (ref.best_strength >= t).to_numpy()
    row = {"t": t, "call_rate": callm.mean()}
    for name, df in runs.items():
        row[name] = float(np.where(callm, strength_ev[name], df.ev_pass.to_numpy()).mean())
    rows.append(row)
curve = pd.DataFrame(rows)
print(curve.to_string(index=False, float_format="%.3f"))
for name in runs:
    vals = curve[name]
    top = curve.t[vals >= vals.max() - 0.005]
    print(
        f"best t under {name}: {curve.t[vals.idxmax()]:.2f} "
        f"(within 0.005 of best: {top.min():.2f}-{top.max():.2f})"
    )
