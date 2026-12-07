"""Analyse a stored bidding study and print the findings tables as markdown.

Usage::

    uv run --with tabulate python scripts/two_handed/analyse_bid_study.py <run_id>[+<run_id>...] [results_dir]

Join run ids with ``+`` to pool runs that extend one another (e.g. a pilot with seed 0 and
an extension with ``--seed`` equal to the pilot's deal count). Duplicate seeds are dropped.

Written for ``pilot_2k_w200`` (see docs/findings/pilot_2k_w200.md); works for any
``kind = "bid_study"`` run.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from cardsim.analysis.query import load_run

SUITS = ["clubs", "diamonds", "hearts", "spades"]
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "pilot_2k_w200"
RESULTS = sys.argv[2] if len(sys.argv) > 2 else "results"
df = pd.concat([load_run(r, RESULTS) for r in RUN_ID.split("+")], ignore_index=True)
df = df.drop_duplicates(subset=["seed", "decision_role"])
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))


def md(t, floatfmt=".3f"):
    out.append(t.to_markdown(floatfmt=floatfmt))
    out.append("")


def se(x):
    x = pd.Series(x).dropna()
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def pick(row_df, suit_col, prefix):
    """Per-row value of column prefix_<suit> where suit from suit_col."""
    vals = np.full(len(row_df), np.nan)
    for s in SUITS:
        m = (row_df[suit_col] == s).to_numpy()
        vals[m] = row_df.loc[m, f"{prefix}_{s}"].to_numpy()
    return vals


p("## Columns")
p(", ".join(df.columns))
p("")
p("rows:", len(df), "roles:", df.decision_role.value_counts().to_dict())
p("")

# helpers per row
df["bc_ev"] = pick(df, "best_call", "ev")
for col in [
    "p_make",
    "p_march",
    "p_euchred",
    "tricks",
    "trumps",
    "right",
    "left",
    "off_aces",
    "opp_trumps",
    "strength",
    "ev_se",
]:
    if f"{col}_clubs" in df.columns:
        df[f"bc_{col}"] = pick(df, "best_call", col)
df["bs_ev"] = pick(df, "best_strength_suit", "ev")
df["is_call"] = df.best_action != "pass"

nd = df[df.decision_role == "non_dealer"].copy()
ds = df[df.decision_role == "dealer_stuck"].copy()

# ---------------- a
p("## a. Overall per role")
for name, d in [("non_dealer", nd), ("dealer_stuck", ds)]:
    p(f"### {name} (n={len(d)})")
    vc = d.best_action.value_counts()
    t = pd.DataFrame({"n": vc, "frac": vc / len(d)})
    md(t)
    p(f"- call rate (best_action != pass): {d.is_call.mean():.3f} ± {se(d.is_call):.3f}")
    p(f"- mean best_ev: {d.best_ev.mean():.3f} ± {se(d.best_ev):.3f}")
    p(f"- mean best_call_ev: {d.best_call_ev.mean():.3f} ± {se(d.best_call_ev):.3f}")
    for c in ["p_make", "p_march", "p_euchred", "tricks"]:
        if f"bc_{c}" in d:
            p(f"- mean {c} of best call: {d[f'bc_{c}'].mean():.3f} ± {se(d[f'bc_{c}']):.3f}")
    if name == "non_dealer":
        for c in ["ev_pass", "p_make_pass", "p_march_pass", "p_euchred_pass", "tricks_pass"]:
            p(f"- mean {c} (dealer as caller): {d[c].mean():.3f} ± {se(d[c]):.3f}")
        calls = d[d.is_call]
        p(
            f"- among rows where call is best (n={len(calls)}): mean best_ev {calls.best_ev.mean():.3f}, "
            f"p_make {calls.bc_p_make.mean():.3f}, p_euchred {calls.bc_p_euchred.mean():.3f}"
        )
    p("")

# ---------------- b
p("## b. Non-dealer: call vs pass by best_call suit features")
nd["gain"] = nd.bc_ev - nd.ev_pass
nd["bower"] = np.select(
    [(nd.bc_right == 1) & (nd.bc_left == 1), nd.bc_right == 1, nd.bc_left == 1],
    ["both", "right only", "left only"],
    "none",
)


def by(col):
    g = nd.groupby(col)
    t = pd.DataFrame(
        {
            "n": g.size(),
            "P(call best)": g.is_call.mean(),
            "se": g.is_call.apply(se),
            "mean ev(best_call)-ev(pass)": g.gain.mean(),
            "se ": g.gain.apply(se),
            "mean ev_best_call": g.bc_ev.mean(),
            "mean ev_pass": g.ev_pass.mean(),
        }
    )
    return t


for col in ["bc_trumps", "bower", "bc_off_aces", "bc_opp_trumps"]:
    p(f"### by {col}")
    md(by(col))

p("### trumps x bower (P(call best), n)")
ct = nd.pivot_table(index="bc_trumps", columns="bower", values="is_call", aggfunc="mean")
cn = nd.pivot_table(index="bc_trumps", columns="bower", values="is_call", aggfunc="size")
md(ct)
md(cn, floatfmt=".0f")
p("### trumps x bower (mean ev_best_call - ev_pass)")
md(nd.pivot_table(index="bc_trumps", columns="bower", values="gain", aggfunc="mean"))

p("### Rules (non-dealer; call = call best_call suit... and also with best_strength_suit)")
# Rules evaluated using the hand's best-call suit features (oracle suit) and also
# a realistic version using the suit with most trumps (ties by strength).
# realistic suit: max trumps, tiebreak by strength
tr = nd[[f"trumps_{s}" for s in SUITS]].to_numpy()
st = nd[[f"strength_{s}" for s in SUITS]].to_numpy()
key = tr * 100 + st
nd["mt_suit"] = np.array(SUITS)[key.argmax(axis=1)]
for c in ["ev", "trumps", "right", "left"]:
    nd[f"mt_{c}"] = pick(nd, "mt_suit", c)

rules = {}
for N in range(2, 7):
    rules[f"bc: trumps>={N}"] = ("bc", nd.bc_trumps >= N)
    rules[f"bc: trumps>={N} & bower"] = (
        "bc",
        (nd.bc_trumps >= N) & ((nd.bc_right + nd.bc_left) > 0),
    )
    rules[f"bc: trumps>={N} & right"] = ("bc", (nd.bc_trumps >= N) & (nd.bc_right > 0))
    rules[f"mt: trumps>={N}"] = ("mt", nd.mt_trumps >= N)
    rules[f"mt: trumps>={N} & bower"] = (
        "mt",
        (nd.mt_trumps >= N) & ((nd.mt_right + nd.mt_left) > 0),
    )
rules["always call best_call"] = ("bc", pd.Series(True, index=nd.index))
rules["always pass"] = ("bc", pd.Series(False, index=nd.index))
rows = []
for name, (src, call) in rules.items():
    call_ev = nd.bc_ev if src == "bc" else nd.mt_ev
    val = np.where(call, call_ev, nd.ev_pass)
    agree = np.where(
        call,
        (nd.best_action == (nd.best_call if src == "bc" else nd.mt_suit)),
        nd.best_action == "pass",
    )
    agree_cp = call.to_numpy() == nd.is_call.to_numpy()
    loss = nd.best_ev - val
    rows.append(
        {
            "rule": name,
            "call rate": call.mean(),
            "agree (exact action)": agree.mean(),
            "agree (call/pass)": agree_cp.mean(),
            "mean value": val.mean(),
            "mean EV lost": loss.mean(),
            "se lost": se(loss),
        }
    )
md(pd.DataFrame(rows).set_index("rule").sort_values("mean EV lost"))
p(
    "bc = suit is the row's best_call (oracle suit choice; isolates the call/pass decision);"
    " mt = most visible trumps, ties by strength (implementable)."
)
p("")

# ---------------- c
p("## c. Suit choice: best_call == best_strength_suit")
for name, d in [("non_dealer", nd), ("dealer_stuck", ds)]:
    same = d.best_call == d.best_strength_suit
    lost = d.best_call_ev - d.bs_ev
    p(
        f"- {name}: agree {same.mean():.3f} ± {se(same):.3f} (n={len(d)}); mean EV lost when calling"
        f" best_strength_suit instead of best_call: overall {lost.mean():.3f} ± {se(lost):.3f};"
        f" when differs (n={(~same).sum()}): {lost[~same].mean():.3f} ± {se(lost[~same]):.3f},"
        f" median {lost[~same].median():.3f}"
    )
    # second-guess: is diff within noise? compare to ev_se
    dd = d[~same]
    bse = pick(dd, "best_call", "ev_se")
    sse = pick(dd, "best_strength_suit", "ev_se")
    z = (dd.best_call_ev - dd.bs_ev) / np.sqrt(bse**2 + sse**2)
    p(
        f"  - of differing rows, fraction where gap > 2 combined SE (per-row, ignores correlation): "
        f"{(z > 2).mean():.3f}"
    )
p("")

# ---------------- d
p("## d. Non-dealer call_threshold calibration")
ths = np.arange(3.0, 10.0001, 0.25)
vals = {}
agr = {}
cr = {}
for t in ths:
    call = nd.best_strength >= t
    v = np.where(call, nd.bs_ev, nd.ev_pass)
    vals[t] = v
    agr[t] = np.where(
        call, nd.best_action == nd.best_strength_suit, nd.best_action == "pass"
    ).mean()
    cr[t] = call.mean()
means = {t: v.mean() for t, v in vals.items()}
tbest = max(means, key=means.get)
rows = []
for t in ths:
    diff = vals[t] - vals[tbest]
    rows.append(
        {
            "t": t,
            "call rate": cr[t],
            "mean value": means[t],
            "se(value)": se(vals[t]),
            "diff vs best": diff.mean(),
            "se(diff)": se(diff),
            "agree best_action": agr[t],
            "loss vs best_ev": (nd.best_ev - vals[t]).mean(),
        }
    )
dt = pd.DataFrame(rows).set_index("t")
md(dt)
p(
    f"best threshold: {tbest}  mean value {means[tbest]:.4f}; default 6.0 value {means[6.0]:.4f},"
    f" diff {means[6.0] - means[tbest]:.4f} ± {se(vals[6.0] - vals[tbest]):.4f}"
)
within = dt[(dt["diff vs best"].abs() <= 2 * dt["se(diff)"]) | (dt.index == tbest)].index
p(f"thresholds within 2 SE of best (paired): {list(within)}")
# bootstrap the argmax
rng = np.random.default_rng(1)
V = np.column_stack([vals[t] for t in ths])
B = 2000
idx = rng.integers(0, len(nd), size=(B, len(nd)))
am = np.array([ths[V[i].mean(axis=0).argmax()] for i in idx])
p(
    f"bootstrap argmax threshold (B={B}): median {np.median(am)}, 2.5-97.5% [{np.percentile(am, 2.5)}, "
    f"{np.percentile(am, 97.5)}], mode {pd.Series(am).mode().tolist()}"
)
p("")
# split-half check
half = np.arange(len(nd)) % 2 == 0
a1 = ths[V[half].mean(0).argmax()]
a2 = ths[V[~half].mean(0).argmax()]
p(f"split-half argmax: {a1}, {a2}")
p("")

# ---------------- e
p("## e. Dealer stuck")
tr = ds[[f"trumps_{s}" for s in SUITS]].to_numpy()
st = ds[[f"strength_{s}" for s in SUITS]].to_numpy()
ds["mt_suit"] = np.array(SUITS)[(tr * 100 + st).argmax(axis=1)]
ds["mt_ev"] = pick(ds, "mt_suit", "ev")
for lab, col in [("best_strength_suit", "bs_ev"), ("most trumps (tie: strength)", "mt_ev")]:
    lost = ds.best_call_ev - ds[col]
    sc = ds.best_call == (ds.best_strength_suit if col == "bs_ev" else ds.mt_suit)
    p(
        f"- {lab}: agree with best_call {sc.mean():.3f}; mean value {ds[col].mean():.3f} ± {se(ds[col]):.3f}; "
        f"mean EV lost {lost.mean():.3f} ± {se(lost):.3f}"
    )
d = ds.bs_ev - ds.mt_ev
p(
    f"- paired diff (strength - mosttrumps): {d.mean():.4f} ± {se(d):.4f}; suits differ on "
    f"{(ds.best_strength_suit != ds.mt_suit).mean():.3f} of rows"
)
p(
    f"- mean best_call_ev {ds.best_call_ev.mean():.3f} ± {se(ds.best_call_ev):.3f}; p_make "
    f"{ds.bc_p_make.mean():.3f}, p_march {ds.bc_p_march.mean():.3f}, p_euchred {ds.bc_p_euchred.mean():.3f}"
)
p("### dealer_stuck by best_call trumps")
g = ds.groupby("bc_trumps")
md(
    pd.DataFrame(
        {
            "n": g.size(),
            "mean best_call_ev": g.best_call_ev.mean(),
            "p_make": g.bc_p_make.mean(),
            "p_euchred": g.bc_p_euchred.mean(),
        }
    )
)
# compare stuck-dealer actual value vs heuristic-pass-model in non-dealer rows: same deals?
p("")

# ---------------- f
p("## f. Sanity checks")
na = df.isna().sum()
na = na[na > 0]
p("NaN counts by column (all rows):")
md(
    na.to_frame("n_nan").assign(
        nd=[nd[c].isna().sum() if c in nd else 0 for c in na.index],
        ds=[ds[c].isna().sum() if c in ds else 0 for c in na.index],
    ),
    floatfmt=".0f",
)
p("best_ev distribution by role:")
md(df.groupby("decision_role").best_ev.describe())
p("best_ev value counts (rounded .25) non_dealer:")
md(nd.best_ev.round(2).describe().to_frame())
se_cols = [c for c in df.columns if c.startswith("ev_se_")]
p("ev standard errors (per option):")
md(df.groupby("decision_role")[se_cols].median().T.rename(columns=lambda c: f"median {c}"))
md(df.groupby("decision_role")[se_cols].quantile(0.9).T.rename(columns=lambda c: f"p90 {c}"))
# separation: best_call vs pass gap relative to SEs
z = (nd.bc_ev - nd.ev_pass) / np.sqrt(nd.bc_ev_se**2 + nd.ev_se_pass**2)
p(
    f"non_dealer |ev_best_call - ev_pass| / sqrt(se^2+se^2): median {z.abs().median():.2f};"
    f" fraction < 1: {(z.abs() < 1).mean():.3f}; < 2: {(z.abs() < 2).mean():.3f}"
)
p(f"median |gap| {(nd.bc_ev - nd.ev_pass).abs().median():.3f}")
# 2nd best call vs best call
E = nd[[f"ev_{s}" for s in SUITS]].to_numpy()
Es = np.sort(E, axis=1)
p(f"non_dealer gap best_call - 2nd-best suit: median {np.median(Es[:, -1] - Es[:, -2]):.3f}")
# consistency checks
chk = (df.best_call_ev - df.bc_ev).abs().max()
p(f"max |best_call_ev - ev_<best_call>|: {chk}")
chk2 = (df.best_ev - np.maximum(df.best_call_ev, df.ev_pass.fillna(-np.inf))).abs().max()
p(f"max |best_ev - max(best_call_ev, ev_pass)|: {chk2}")
p(
    f"heuristic_action counts by role: {df.groupby('decision_role').heuristic_action.value_counts().to_dict()}"
)
# check heuristic_action recomputation
h = np.where(nd.best_strength >= 6.0, nd.best_strength_suit, "pass")
p(f"heuristic_action matches recompute (nd): {(h == nd.heuristic_action).mean():.3f}")
pm = [c for c in df.columns if c.startswith("p_make_")]
for s in [*SUITS, "pass"]:
    tot = df[f"p_make_{s}"] + df[f"p_euchred_{s}"]
    p(
        f"- p_make+p_euchred range {s}: {tot.min():.3f}..{tot.max():.3f}; p_march<=p_make: "
        f"{(df[f'p_march_{s}'] <= df[f'p_make_{s}'] + 1e-9).mean():.3f}"
    )

print("\n".join(out))
