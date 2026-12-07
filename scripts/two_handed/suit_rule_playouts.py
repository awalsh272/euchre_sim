"""Does the fitted linear suit rule beat ``suit_strength`` when the hand is really played?

Usage::

    uv run python scripts/two_handed/suit_rule_playouts.py run --base playouts_6k_w100 \\
        --run-id suit_playouts_6k_w100 [--start 0] [--n 6000] [--workers 10]
    uv run --with tabulate python scripts/two_handed/suit_rule_playouts.py analyse suit_playouts_6k_w100

Extends ``scripts/two_handed/playout_rules.py`` (run ``playouts_6k_w100``) from call/pass to suit
choice. That run played each true deal out twice with :class:`PIMCAgent` on both seats,
each seeing only its own cards: the non-dealer calling its ``suit_strength`` suit, and
the non-dealer passing with the stuck dealer calling its ``suit_strength`` suit. Here the
same deals are played out with the **linear suit rule's** suit instead, in two roles:

- **non-dealer's call**: the non-dealer calls the linear rule's suit;
- **stuck dealer's pick**: after a non-dealer pass the dealer calls the linear rule's suit.

Only deals where the two rules pick a different suit are played; elsewhere the base
run's playout is the linear rule's playout too. Each new playout uses the same seeds and
random streams as the base run (``[seed, 1]`` for the call, ``[seed, 2]`` for the pass),
the same worlds per decision and the same config, so the comparison is paired deal by
deal. The changed contracts are also solved double-dummy on the true deal.

**The linear rule** is ``suit_choice.py``'s: per role, the study's EV of each candidate
suit is regressed on the suit's visible features (``study_common.FEATURES``), and the
rule picks the suit with the highest prediction. It is fitted separately for the
non-dealer and the stuck dealer, as in the study, on **the source study's deals that are
not played out** (seeds 6000-9999 of ``pilot_2k_w200+ext_8k_w200`` for the base run). So
it is never scored on a deal it was fitted to, and it is one fixed rule, as an agent
would use, rather than five fold models. The coefficients go in ``manifest.json`` and
every deal's picks in ``picks.csv``.

``run`` writes ``results/<run-id>/picks.csv``, ``playouts.csv`` (one row per deal whose
picks differ in either role, appended as deals finish, so an interrupted run resumes)
and ``manifest.json``.

``analyse`` reports, per role, how many deals differ and the paired gain of the linear
rule over ``suit_strength`` (to the player choosing the suit) in playouts, in the study's
double-dummy EVs and on the true deal solved double-dummy, with the biases between them;
then the non-dealer's whole bid (count >= 11 then call, else pass to the stuck dealer)
with ``suit_strength`` against linear suits.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cardsim.analysis.query import load_pooled
from cardsim.games.euchre.two_handed.agents import PIMCAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS, TwoHandedEuchre

sys.path.insert(0, str(Path(__file__).parent))
from playout_rules import _dd_net, _git, _play_out, _table
from study_common import FEATURES, SUITS, fit_linear, fmt, mean_se, predict_linear, suit_features

ROLES = {"non_dealer": "nd", "dealer_stuck": "dealer"}
COLUMNS = [
    "seed", "nd_suit", "call_net", "call_tricks", "dd_call",
    "dealer_suit", "pass_net", "pass_tricks", "dd_pass", "playouts", "seconds",
]  # fmt: skip
COUNT_THRESHOLD = 11


# ----------------------------------------------------------------------- picks
def count_of(long: pd.DataFrame) -> np.ndarray:
    """The point count (3 per trump, +2 right bower, +2 per void, -2 per opp. trump)."""
    return (3 * long["trumps"] + 2 * long["right"] + 2 * long["voids"]
            - 2 * long["opp_trumps"]).to_numpy()  # fmt: skip


def fit_role(train: pd.DataFrame, cols: list[str] = FEATURES) -> np.ndarray:
    """Linear model of a suit's EV on its features, fitted on one role's study rows."""
    return fit_linear(suit_features(train), cols)


def pick_role(rows: pd.DataFrame, coef: np.ndarray, cols: list[str] = FEATURES) -> pd.DataFrame:
    """Linear pick per row, with the count of both picks.

    Parameters
    ----------
    rows : pandas.DataFrame
        One role's study rows (``seed``, ``hand``, ``up``, ``opp_up``, ``strength_*``,
        ``ev_*``, ``best_strength_suit``).
    coef : numpy.ndarray
        :func:`fit_role` coefficients.
    cols : list of str
        Features of the model.

    Returns
    -------
    pandas.DataFrame
        Indexed by seed: ``ss`` (the ``suit_strength`` suit), ``lin`` (the linear
        rule's suit, ties to the first suit in :data:`SUITS` order), ``count_ss`` and
        ``count_lin`` (the point count in each), ``ev_ss`` and ``ev_lin`` (the study's EVs).
    """
    long = suit_features(rows)
    long["pred"] = predict_linear(long, cols, coef)
    long["count"] = count_of(long)
    best = long.loc[long.groupby("row", sort=False)["pred"].idxmax()].set_index("row")
    by = long.set_index(["row", "suit"])
    ss = rows["best_strength_suit"]
    out = pd.DataFrame({
        "seed": rows["seed"].to_numpy(),
        "ss": ss.to_numpy(),
        "lin": best.loc[rows.index, "suit"].to_numpy(),
        "count_ss": by.loc[list(zip(rows.index, ss, strict=True)), "count"].to_numpy(),
        "count_lin": best.loc[rows.index, "count"].to_numpy(),
        "ev_ss": by.loc[list(zip(rows.index, ss, strict=True)), "ev"].to_numpy(),
        "ev_lin": best.loc[rows.index, "ev"].to_numpy(),
    })  # fmt: skip
    return out.set_index("seed")


def make_picks(study: pd.DataFrame, seeds: list[int]) -> tuple[pd.DataFrame, dict]:
    """Fit each role on the study deals not in ``seeds`` and pick suits for ``seeds``.

    Returns
    -------
    tuple of (pandas.DataFrame, dict)
        One row per seed with ``<role>_<column>`` from :func:`pick_role` (``nd_``,
        ``dealer_``), and per role the fit's deal count and coefficients.
    """
    played = study["seed"].isin(seeds)
    parts, fits = [], {}
    for role, short in ROLES.items():
        sub = study[study["decision_role"] == role]
        train = sub[~played.loc[sub.index]]
        if train.empty:
            raise ValueError(f"no {role} deals left to fit on")
        coef = fit_role(train)
        fits[short] = {"n_deals": len(train),
                       "coef": dict(zip(["intercept", *FEATURES], coef.round(4).tolist(),
                                        strict=True))}  # fmt: skip
        picks = pick_role(sub[played.loc[sub.index]], coef)
        parts.append(picks.add_prefix(f"{short}_"))
    return pd.concat(parts, axis=1).loc[seeds], fits


# ------------------------------------------------------------------------- run
def playout_deal(args: tuple[dict, int, int, str | None, str | None]) -> dict:
    """Worker: the linear rule's playouts of one deal, for the roles whose pick differs.

    ``nd_suit`` / ``dealer_suit`` are the linear suits, or None where the base run's
    ``suit_strength`` playout already covers that role.
    """
    config, seed, worlds, nd_suit, dealer_suit = args
    t0 = time.perf_counter()
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = game.new_state(np.random.default_rng(seed))
    p, d = 1 - state.dealer, state.dealer
    agents = [PIMCAgent(n_worlds=worlds), PIMCAgent(n_worlds=worlds)]
    row = {c: None for c in COLUMNS} | {"seed": seed, "playouts": 0}
    if nd_suit is not None:
        s = SUITS.index(nd_suit)
        net, tricks = _play_out(game, game.apply(state, CALL_BASE + s), agents,
                                np.random.default_rng([seed, 1]))  # fmt: skip
        row |= {"nd_suit": nd_suit, "call_net": net, "call_tricks": tricks,
                "dd_call": _dd_net(game, state, s, p, p)}  # fmt: skip
        row["playouts"] += 1
    if dealer_suit is not None:
        s = SUITS.index(dealer_suit)
        stuck = game.apply(state, PASS)
        net, tricks = _play_out(game, game.apply(stuck, CALL_BASE + s), agents,
                                np.random.default_rng([seed, 2]))  # fmt: skip
        row |= {"dealer_suit": dealer_suit, "pass_net": net, "pass_tricks": tricks,
                "dd_pass": _dd_net(game, state, s, d, p)}  # fmt: skip
        row["playouts"] += 1
    row["seconds"] = time.perf_counter() - t0
    return row


def jobs_for(picks: pd.DataFrame) -> list[tuple[int, str | None, str | None]]:
    """(seed, nd linear suit or None, dealer linear suit or None) for deals that differ."""
    out = []
    for seed, r in picks.iterrows():
        nd = r["nd_lin"] if r["nd_lin"] != r["nd_ss"] else None
        dl = r["dealer_lin"] if r["dealer_lin"] != r["dealer_ss"] else None
        if nd is not None or dl is not None:
            out.append((int(seed), nd, dl))
    return out


def cmd_run(a: argparse.Namespace) -> None:
    """Play out the base run's deals ``start .. start+n-1`` whose picks differ."""
    base_dir = Path(a.results) / a.base
    base_man = json.loads((base_dir / "manifest.json").read_text())
    base = pd.read_csv(base_dir / "playouts.csv").set_index("seed").sort_index()
    study = load_pooled(base_man["source"], a.results)
    all_seeds = base.index.tolist()
    picks, fits = make_picks(study, all_seeds)
    # The suit_strength picks must be the ones the base run played.
    assert (picks["nd_ss"] == base["suit"]).all()
    assert (picks["dealer_ss"] == base["pass_trump"]).all()

    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    picks.to_csv(out / "picks.csv")
    seeds = set(all_seeds[a.start : a.start + a.n])
    path = out / "playouts.csv"
    done = set(pd.read_csv(path)["seed"]) if path.exists() else set()
    todo = [j for j in jobs_for(picks) if j[0] in seeds and j[0] not in done]
    todo = todo[: a.max_deals]
    n_diff = {r: int((picks[f"{r}_lin"] != picks[f"{r}_ss"]).sum()) for r in ROLES.values()}
    manifest = {
        "kind": "suit_rule_playouts",
        "base": a.base,
        "source": base_man["source"],
        "config": base_man["config"],
        "worlds": base_man["worlds"],
        "workers": a.workers,
        "deals_requested": [a.start, a.start + a.n - 1],
        "differing_deals": n_diff | {"either": len(jobs_for(picks))},
        "linear_fit": fits,
        **_git(),
        "notes": [
            "linear suit rule fitted per role on the source study's deals not in the base "
            "run (never on a played-out deal)",
            "only deals where linear and suit_strength differ are played; same seeds, "
            "random streams, worlds and config as the base run",
            "both seats play with PIMCAgent from their own view",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"differing deals of {len(all_seeds)}: {manifest['differing_deals']}")
    print(f"{len(done)} deals done, {len(todo)} to play "
          f"({sum((nd is not None) + (dl is not None) for _, nd, dl in todo)} playouts)",
          flush=True)  # fmt: skip
    t0 = time.perf_counter()
    new = not path.exists()
    with open(path, "a", newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        w = csv.DictWriter(f, COLUMNS)
        if new:
            w.writeheader()
        jobs = [(base_man["config"], s, base_man["worlds"], nd, dl) for s, nd, dl in todo]
        for i, row in enumerate(pool.map(playout_deal, jobs, chunksize=1), 1):
            w.writerow(row)
            f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.perf_counter() - t0
                print(f"{i}/{len(todo)} deals, {el:.0f} s, {el / i:.2f} s/deal wall",
                      flush=True)  # fmt: skip
    manifest["elapsed_seconds"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------- analyse
def combine(base: pd.DataFrame, new: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Per deal, both rules' playout and true-deal double-dummy values.

    Parameters
    ----------
    base : pandas.DataFrame
        The base run's ``playouts.csv``, indexed by seed.
    new : pandas.DataFrame
        This run's ``playouts.csv``, indexed by seed.
    picks : pandas.DataFrame
        ``picks.csv``, indexed by seed.

    Returns
    -------
    pandas.DataFrame
        For the seeds in ``picks`` whose differing roles are all played: ``call_ss``,
        ``call_lin``, ``pass_ss``, ``pass_lin`` (non-dealer net points in playouts) and
        ``dd_call_ss`` ... ``dd_pass_lin`` (the same contracts solved double-dummy), plus
        ``nd_differs`` and ``dealer_differs``.
    """
    nd_diff = picks["nd_lin"] != picks["nd_ss"]
    dl_diff = picks["dealer_lin"] != picks["dealer_ss"]
    played = new.index
    keep = ~(nd_diff | dl_diff) | picks.index.isin(played)
    picks, nd_diff, dl_diff = picks[keep], nd_diff[keep], dl_diff[keep]
    b = base.loc[picks.index]
    n = new.reindex(picks.index)
    df = pd.DataFrame(index=picks.index)
    df["nd_differs"], df["dealer_differs"] = nd_diff, dl_diff
    for branch, src in [("call", "call_net"), ("pass", "pass_net"),
                        ("dd_call", "dd_call"), ("dd_pass", "dd_pass")]:  # fmt: skip
        differs = nd_diff if "call" in branch else dl_diff
        df[f"{branch}_ss"] = b[src]
        df[f"{branch}_lin"] = np.where(differs, n[src], b[src])
    if df.isna().any().any():
        raise ValueError("a differing role has no playout")
    return df


def role_rows(gain_play, gain_study, gain_dd) -> list[list[str]]:
    """Rows of the per-role gain table (all gains to the player choosing the suit)."""
    rows = [
        ["playouts (own view)", fmt(*mean_se(gain_play)[:2])],
        ["study (PIMC, double-dummy)", fmt(*mean_se(gain_study)[:2])],
        ["true deal, double-dummy", fmt(*mean_se(gain_dd)[:2])],
    ]
    for x, y, lab in [
        (gain_play, gain_study, "playouts - study (paired)"),
        (gain_play, gain_dd, "playouts - true-deal double-dummy"),
        (gain_dd, gain_study, "true-deal double-dummy - study (≈ 0)"),
    ]:
        rows.append([lab, fmt(*mean_se(np.asarray(x) - np.asarray(y))[:2])])
    return rows


def bid_values(df: pd.DataFrame, picks: pd.DataFrame, nd_suit: str, dealer_suit: str,
               study_pass: np.ndarray, dealer_ev: dict[str, np.ndarray]):  # fmt: skip
    """Playout and study value of "count >= 11 then call, else pass" for one suit pair.

    ``nd_suit`` / ``dealer_suit`` are ``"ss"`` or ``"lin"``. The non-dealer's count is
    taken in its own chosen suit. The study's pass value with the dealer's linear pick
    is ``ev_pass`` shifted by the dealer's study gain (an approximation: the non-dealer's
    and the dealer's sampled worlds differ).
    """
    calls = (picks[f"nd_count_{nd_suit}"] >= COUNT_THRESHOLD).to_numpy()
    play = np.where(calls, df[f"call_{nd_suit}"], df[f"pass_{dealer_suit}"])
    pass_study = study_pass - (dealer_ev[dealer_suit] - dealer_ev["ss"])
    study = np.where(calls, picks[f"nd_ev_{nd_suit}"], pass_study)
    return play, study, calls


def cmd_analyse(a: argparse.Namespace) -> None:
    """Score the linear suit rule against ``suit_strength`` on the playouts."""
    out = Path(a.results) / a.run_id
    man = json.loads((out / "manifest.json").read_text())
    base = pd.read_csv(Path(a.results) / man["base"] / "playouts.csv").set_index("seed")
    new = pd.read_csv(out / "playouts.csv").set_index("seed")
    picks = pd.read_csv(out / "picks.csv").set_index("seed").sort_index()
    df = combine(base, new, picks)
    picks = picks.loc[df.index]
    n = len(df)
    print(f"{n} deals of {man['base']} ({man['source']}), {man['worlds']} worlds per play "
          f"decision; linear rule fitted on {man['linear_fit']['nd']['n_deals']} other "
          "study deals per role\n")  # fmt: skip

    print("## Gain of the linear suit rule over suit_strength, per role\n")
    print("Gains are to the player choosing the suit (the stuck dealer's are the negative "
          "of the non-dealer's net points). 'Differing' rows are the mean over deals where "
          "the picks differ; 'per deal' rows spread it over all deals.\n")  # fmt: skip
    roles = [
        ("Non-dealer's call", "nd_differs", "call", 1),
        ("Stuck dealer's pick", "dealer_differs", "pass", -1),
    ]
    short = {"nd_differs": "nd", "dealer_differs": "dealer"}
    for title, col, branch, sign in roles:
        m = df[col].to_numpy()
        r = short[col]
        gp = sign * (df[f"{branch}_lin"] - df[f"{branch}_ss"]).to_numpy()
        gd = sign * (df[f"dd_{branch}_lin"] - df[f"dd_{branch}_ss"]).to_numpy()
        gs = (picks[f"{r}_ev_lin"] - picks[f"{r}_ev_ss"]).to_numpy()
        print(f"### {title}: picks differ on {m.sum()} of {n} deals ({m.mean():.1%})\n")
        rows = role_rows(gp[m], gs[m], gd[m])
        rows += [["per deal, playouts", fmt(*mean_se(gp)[:2])],
                 ["per deal, study", fmt(*mean_se(gs)[:2])]]  # fmt: skip
        print(_table(rows, ["Gain (differing deals)", "Mean ± SE"]))
        if r == "nd":
            c = m & (picks["nd_count_lin"] >= COUNT_THRESHOLD).to_numpy()
            print(f"\nOf these, {c.sum()} have a count >= {COUNT_THRESHOLD} in the linear "
                  f"suit (the suit would be called): playouts {fmt(*mean_se(gp[c])[:2])}, "
                  f"study {fmt(*mean_se(gs[c])[:2])}, true-deal DD "
                  f"{fmt(*mean_se(gd[c])[:2])}.")  # fmt: skip
        print()

    print(f"## The non-dealer's bid: count >= {COUNT_THRESHOLD}, then call, else pass\n")
    print("Non-dealer net points per deal (n = all deals), paired against both seats on "
          "suit_strength. The count is taken in the non-dealer's chosen suit.\n")  # fmt: skip
    dealer_ev = {"ss": picks["dealer_ev_ss"].to_numpy(),
                 "lin": picks["dealer_ev_lin"].to_numpy()}  # fmt: skip
    study = load_pooled(man["source"], a.results)
    nd_rows = study[study["decision_role"] == "non_dealer"].set_index("seed")
    study_pass = nd_rows.loc[df.index, "ev_pass"].to_numpy()
    base_play, base_study, _ = bid_values(df, picks, "ss", "ss", study_pass, dealer_ev)
    rows = []
    for lab, nd_s, dl_s in [
        ("both suit_strength", "ss", "ss"),
        ("non-dealer linear, dealer suit_strength", "lin", "ss"),
        ("non-dealer suit_strength, dealer linear", "ss", "lin"),
        ("both linear", "lin", "lin"),
    ]:
        vp, vs, calls = bid_values(df, picks, nd_s, dl_s, study_pass, dealer_ev)
        rows.append([lab, f"{calls.mean():.1%}", fmt(*mean_se(vp)[:2]),
                     fmt(*mean_se(vp - base_play)[:2]),
                     fmt(*mean_se(vs - base_study)[:2])])  # fmt: skip
    print(_table(rows, ["Suits", "Call rate", "Playout EV", "vs both suit_strength, playouts",
                        "vs both suit_strength, study"]))  # fmt: skip
    print("\nThe study column's pass value with the dealer's linear pick is approximate "
          "(ev_pass shifted by the dealer's study gain).")  # fmt: skip
    if len(new):
        secs = new["seconds"].sum() / new["playouts"].sum()
        print(f"\nSeconds per playout (one core): {secs:.1f}; "
              f"{len(new)} deals, {int(new['playouts'].sum())} playouts")  # fmt: skip


def main() -> None:
    """Parse arguments and run a subcommand."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", default="playouts_6k_w100")
    r.add_argument("--n", type=int, default=6000, help="deals of the base run to cover")
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--workers", type=int, default=os.cpu_count())
    r.add_argument("--max-deals", type=int, help="play at most this many differing deals")
    r.add_argument("--run-id", required=True)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("analyse")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_analyse)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
