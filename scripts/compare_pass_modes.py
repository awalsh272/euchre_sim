"""Compare two bid studies of the same deals that differ only in ``pass_mode``.

Usage::

    uv run python scripts/compare_pass_modes.py pilot_2k_w200 pilot_2k_w200_omni

Both runs must use the same deals, seed and samples. The call options are then
evaluated on identical worlds, so only the pass value changes. The script prints the
pass value, the call rate and the ``call_threshold`` curve under each model, which
brackets the truth: a strength-based dealer flatters passing, while an omniscient
dealer undervalues it.
"""

import sys

import numpy as np
import pandas as pd

from cardsim.analysis.query import load_manifest, load_run

SUITS = ["clubs", "diamonds", "hearts", "spades"]
a_id, b_id = sys.argv[1], sys.argv[2]
results = sys.argv[3] if len(sys.argv) > 3 else "results"
runs = {}
for rid in (a_id, b_id):
    m = load_manifest(rid, results)
    df = load_run(rid, results)
    runs[m["pass_mode"]] = df[df.decision_role == "non_dealer"].set_index("deal_index").sort_index()
(ma, a), (mb, b) = runs.items()
assert (a.hand == b.hand).all() and (a.up == b.up).all(), "runs are not on the same deals"

calls = [f"ev_{s}" for s in SUITS]
same = np.allclose(a[calls].to_numpy(), b[calls].to_numpy())
print(f"call EVs identical across runs: {same}")


def se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


d = a.ev_pass - b.ev_pass
print(
    f"\nmean ev_pass  {ma}: {a.ev_pass.mean():.3f}  {mb}: {b.ev_pass.mean():.3f}  "
    f"diff {d.mean():.3f} ± {se(d):.3f}"
)
for name, df in ((ma, a), (mb, b)):
    best_call_ev = df[calls].max(axis=1)
    call = best_call_ev > df.ev_pass
    best = np.maximum(best_call_ev, df.ev_pass)
    print(
        f"{name:>10}: call rate {call.mean():.3f} ± {se(call.astype(float)):.3f}, "
        f"mean best_ev {best.mean():.3f}"
    )
flip = (a[calls].max(axis=1) > a.ev_pass) != (b[calls].max(axis=1) > b.ev_pass)
print(f"call/pass label differs on {flip.mean():.3f} of hands")

print("\nby trumps in best_call suit: P(call best) under each model")
tr = np.array([a.at[i, f"trumps_{s}"] for i, s in a.best_call.items()])
rows = []
for k in sorted(set(tr)):
    m = tr == k
    if m.sum() < 20:
        continue
    row = {"trumps": int(k), "n": int(m.sum())}
    for name, df in ((ma, a), (mb, b)):
        row[name] = float((df[calls].max(axis=1) > df.ev_pass)[m].mean())
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))

print("\ncall_threshold curve (call best_strength_suit if best_strength >= t)")
strength_ev = np.array([a.at[i, f"ev_{s}"] for i, s in a.best_strength_suit.items()])
rows = []
for t in np.arange(4.0, 8.01, 0.25):
    callm = (a.best_strength >= t).to_numpy()
    row = {"t": t, "call_rate": callm.mean()}
    for name, df in ((ma, a), (mb, b)):
        row[name] = float(np.where(callm, strength_ev, df.ev_pass.to_numpy()).mean())
    rows.append(row)
curve = pd.DataFrame(rows)
print(curve.to_string(index=False, float_format="%.3f"))
for name in (ma, mb):
    print(f"best t under {name}: {curve.t[curve[name].idxmax()]:.2f}")
