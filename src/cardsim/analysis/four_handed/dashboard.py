"""Dashboard data for four-handed bidding studies.

:func:`dashboard_data` summarizes every four-handed study run (``game =
"four_handed_euchre"``) for the page at ``/dashboard?variant=four_handed``, drawn by
the shared renderer :func:`cardsim.analysis.dashboard.render_html`. Two-handed runs are
never read here, and runs are pooled only with runs of the same game and settings.

Sections, per run and decision role (:data:`~cardsim.analysis.four_handed.study.ROLES`):

* call rates by seat and round: how often the solver's best bid is a call (or a lone
  call), and how often the heuristic bot calls;
* the order-up (round 1) or call (round 2) threshold curve against the point count
  ``bid_count`` (:func:`cardsim.games.euchre.four_handed.agents.bid_count`): the value
  of "bid the count's suit when ``bid_count >= t``, else pass", and the gain of bidding
  at each count;
* alone thresholds: the gain of going alone over a partnered bid in the same suit, by
  count and right-bower holding, and the curve of "go alone at count >= t" for hands
  that bid and hold the right bower;
* sampling: every role on all positions (earlier seats forced to pass) against only
  the positions a table of heuristic bots reaches (``reached``), and the world model
  (``worlds`` in the manifest: ``uniform`` today; inference-weighted runs will be
  listed beside it).

The Methods section (PR5 of the four-handed plan) reads two other run kinds
(:data:`METHOD_KINDS`): duplicate tournaments of the methods M0-M3
(:func:`tournament_summary`: points per deal against the heuristic and the
unfamiliar-partner cross-play matrix) and CFR bidding runs (:func:`cfr_summary`:
training and exploitability-probe curves, call rates against the point count).

Means carry their standard error across decisions, rates the binomial one.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardsim.analysis import query
from cardsim.analysis.dashboard import _MANIFEST_KEYS, _f, _mean_se, _rate, pooled_groups
from cardsim.analysis.four_handed.study import OPTIONS, ROLES
from cardsim.games.euchre.four_handed.agents import HeuristicAgent
from cardsim.games.euchre.rules import SUIT_NAMES

__all__ = [
    "GAME",
    "alone_summary",
    "cfr_summary",
    "count_curve",
    "dashboard_data",
    "role_summary",
    "run_summary",
    "tournament_summary",
]

GAME = "four_handed_euchre"
"""str: Registry name of the game this page reads."""

MIN_CELL = 30
"""int: Fewest decisions for a per-count row to get a verdict."""

_H = HeuristicAgent()


def _plain(name: str) -> str:
    return name.removesuffix("_alone")


def _option_table(df: pd.DataFrame, prefix: str, names: pd.Series) -> np.ndarray:
    """Per row, column ``f"{prefix}_{name}"`` for that row's option name."""
    table = df[[f"{prefix}_{o}" for o in OPTIONS]].to_numpy(dtype=float)
    idx = names.map({o: i for i, o in enumerate(OPTIONS)}).to_numpy()
    return table[np.arange(len(df)), idx]


def _bid_columns(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """EV of the plain bid and the lone bid in each row's ``bid_suit``."""
    r1 = (df["round"] == 1).to_numpy()
    plain = pd.Series(np.where(r1, "order_up", df["bid_suit"]), index=df.index)
    ev_bid = _option_table(df, "ev", plain)
    ev_alone = _option_table(df, "ev", plain + "_alone")
    return ev_bid, ev_alone


def _kind(best: pd.Series) -> np.ndarray:
    """``pass``, ``alone`` or ``call`` for each best action."""
    b = best.astype(str)
    return np.where(b == "pass", "pass", np.where(b.str.endswith("_alone"), "alone", "call"))


def count_curve(df: pd.DataFrame, thresholds: Sequence[int] | None = None) -> dict[str, Any]:
    """Value of "bid ``bid_suit`` when ``bid_count >= t``, else pass" for one role.

    Parameters
    ----------
    df : pandas.DataFrame
        Records of one role that may pass (``ev_pass`` present).
    thresholds : Sequence of int, optional
        Values of ``t``; by default every count seen, plus one past the largest.

    Returns
    -------
    dict
        ``curve`` (per ``t``: ``ev``, ``se``, ``n``, ``call_frac``, ``regret`` and
        ``regret_se``, with ``vs_heuristic`` the paired gain over the heuristic's
        threshold), ``best`` (the row with the highest ``ev``), ``heuristic_t`` and
        ``by_count`` (per count: ``n``, ``gain`` of bidding over passing with its SE,
        ``p_bid_best`` and a ``verdict``: bid, pass, close, or too few).
    """
    df = df[df["ev_pass"].notna()]
    if not len(df):
        return {"curve": [], "best": None, "heuristic_t": None, "by_count": []}
    ev_bid, _ = _bid_columns(df)
    ev_pass = df["ev_pass"].to_numpy(dtype=float)
    count = df["bid_count"].to_numpy(dtype=int)
    best = df["best_ev"].to_numpy(dtype=float)
    h_t = _H.order_threshold if int(df["round"].iloc[0]) == 1 else _H.call_threshold
    if thresholds is None:
        thresholds = range(int(count.min()), int(count.max()) + 2)
    h_value = np.where(count >= h_t, ev_bid, ev_pass)
    curve = []
    for t in thresholds:
        calls = count >= t
        value = np.where(calls, ev_bid, ev_pass)
        v, r, g = _mean_se(value), _mean_se(best - value), _mean_se(value - h_value)
        curve.append({"t": int(t), "ev": v["mean"], "se": v["se"], "n": v["n"],
                      "call_frac": _f(calls.mean()), "regret": r["mean"],
                      "regret_se": r["se"], "vs_heuristic": g["mean"],
                      "vs_heuristic_se": g["se"]})  # fmt: skip
    best_row = max(curve, key=lambda c: c["ev"] if c["ev"] is not None else -np.inf)
    by_count = []
    gain = ev_bid - ev_pass
    for c in sorted(set(count.tolist())):
        m = count == c
        g, p = _mean_se(gain[m]), _rate(gain[m] > 0)
        n = int(m.sum())
        if n < MIN_CELL:
            verdict = "too few"
        elif p["rate"] >= 2 / 3:
            verdict = "bid"
        elif p["rate"] <= 1 / 3:
            verdict = "pass"
        else:
            verdict = "close"
        by_count.append({"count": int(c), "n": n, "gain": g["mean"], "gain_se": g["se"],
                         "p_bid_best": p["rate"], "verdict": verdict})  # fmt: skip
    return {"curve": curve, "best": best_row, "heuristic_t": h_t, "by_count": by_count}


def alone_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Gain of going alone over a partnered bid in ``bid_suit``, for one role.

    Parameters
    ----------
    df : pandas.DataFrame
        Records of one role.

    Returns
    -------
    dict
        ``by_count`` (per count and right-bower holding: ``n``, ``gain`` of alone over
        the partnered bid with its SE, ``p_alone_better``), ``curve`` (for rows that bid
        under the heuristic's threshold, or must, and hold the right bower: the value of
        "alone when ``bid_count >= t``" per ``t``, with ``vs_heuristic``), ``best`` and
        ``heuristic_t``.
    """
    ev_bid, ev_alone = _bid_columns(df)
    ok = np.isfinite(ev_alone) & np.isfinite(ev_bid)
    count = df["bid_count"].to_numpy(dtype=int)
    right = df["bid_right"].to_numpy(dtype=int)
    gain = ev_alone - ev_bid
    by_count = []
    for c in sorted(set(count[ok].tolist())):
        for r in (1, 0):
            m = ok & (count == c) & (right == r)
            if not m.any():
                continue
            g, p = _mean_se(gain[m]), _rate(gain[m] > 0)
            by_count.append({"count": int(c), "right": r, "n": int(m.sum()), "gain": g["mean"],
                             "gain_se": g["se"], "p_alone_better": p["rate"]})  # fmt: skip
    rnd = int(df["round"].iloc[0]) if len(df) else 1
    bid_t = _H.order_threshold if rnd == 1 else _H.call_threshold
    must = df["ev_pass"].isna().to_numpy()
    sel = ok & (right == 1) & ((count >= bid_t) | must)
    h_t = _H.alone_threshold
    curve = []
    if sel.any():
        c, b, a = count[sel], ev_bid[sel], ev_alone[sel]
        h_value = np.where(c >= h_t, a, b)
        for t in range(int(c.min()), int(c.max()) + 2):
            value = np.where(c >= t, a, b)
            v, g = _mean_se(value), _mean_se(value - h_value)
            curve.append({"t": t, "ev": v["mean"], "se": v["se"], "n": v["n"],
                          "call_frac": _f((c >= t).mean()), "vs_heuristic": g["mean"],
                          "vs_heuristic_se": g["se"]})  # fmt: skip
    best = max(curve, key=lambda x: x["ev"] if x["ev"] is not None else -np.inf) if curve else None
    return {"by_count": by_count, "curve": curve, "best": best, "heuristic_t": h_t}


def _rates(df: pd.DataFrame) -> dict[str, Any]:
    kind = _kind(df["best_action"])
    h_kind = _kind(df["heuristic_action"])
    h_ev = _option_table(df, "ev", df["heuristic_action"].astype(str))
    lost = _mean_se(df["best_ev"].to_numpy(dtype=float) - h_ev)
    return {
        "n": len(df),
        "call_rate": _rate(kind != "pass"),
        "alone_rate": _rate(kind == "alone"),
        "heuristic_call_rate": _rate(h_kind != "pass"),
        "heuristic_alone_rate": _rate(h_kind == "alone"),
        "heuristic_agree": _rate((df["heuristic_action"] == df["best_action"]).to_numpy()),
        "heuristic_ev_lost": lost,
        "best_ev": _mean_se(df["best_ev"]),
        "pass_ev": _mean_se(df["ev_pass"]) if df["ev_pass"].notna().any() else None,
    }


def role_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize the decisions of one role in one run.

    Parameters
    ----------
    df : pandas.DataFrame
        Records of a single ``decision_role``.

    Returns
    -------
    dict
        ``n``, ``n_reached``; ``best_kind`` (share of best bids that are a call, a lone
        call or a pass); ``all`` and ``reached`` (call, alone and heuristic rates, the
        heuristic's agreement and EV lost, mean best and pass EV; ``reached`` on the
        rows a table of heuristic bots reaches); ``bid_suit_best`` (how often the
        solver's best call is in ``bid_suit``); ``threshold`` and ``threshold_reached``
        (:func:`count_curve`); ``alone`` (:func:`alone_summary`).
    """
    df = df.reset_index(drop=True)
    reached = df[df["reached"] == 1].reset_index(drop=True)
    kind = _kind(df["best_action"])
    best_kind = []
    for k in ("call", "alone", "pass"):
        r = _rate(kind == k)
        if k == "pass" and df["ev_pass"].isna().all():
            continue
        best_kind.append({"option": k, "count": int((kind == k).sum()), "frac": r["rate"],
                          "se": r["se"]})  # fmt: skip
    r1 = (df["round"] == 1).to_numpy()
    plain_best = df["best_call"].astype(str).map(_plain)
    same = np.where(r1, True, (plain_best == df["bid_suit"]).to_numpy())
    return {
        "n": len(df),
        "n_reached": len(reached),
        "best_kind": best_kind,
        "all": _rates(df),
        "reached": _rates(reached) if len(reached) else None,
        "bid_suit_best": _rate(same),
        "threshold": count_curve(df),
        "threshold_reached": count_curve(reached) if len(reached) else None,
        "alone": alone_summary(df),
    }


def run_summary(run_id: str, results_dir: str | Path = query.DEFAULT_RESULTS) -> dict[str, Any]:
    """Summarize one four-handed run (or a ``+``-joined pool) per decision role.

    Parameters
    ----------
    run_id : str
        Run folder name, or several joined with ``+``.
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    dict
        ``run_id``, ``manifest`` (reproducibility fields plus ``worlds``) and ``roles``
        mapping each role to :func:`role_summary`.

    Raises
    ------
    ValueError
        If a run is not a four-handed study.
    """
    ids = run_id.split("+")
    mans = [query.load_manifest(r, results_dir) for r in ids]
    if any(query.run_game(m) != GAME for m in mans):
        raise ValueError(f"{run_id} is not a {GAME} study")
    df = query.load_pooled(run_id, results_dir)
    man = {k: mans[0].get(k) for k in _MANIFEST_KEYS}
    man["worlds"] = mans[0].get("worlds", "uniform")
    if len(ids) > 1:
        man.update(run_id=run_id, n_deals=int(df["seed"].nunique()), n_records=len(df),
                   seed=min(m.get("seed", 0) for m in mans), pooled_from=ids,
                   elapsed_seconds=round(sum(m.get("elapsed_seconds") or 0 for m in mans), 2),
                   git_sha=", ".join(str(m.get("git_sha") or "?")[:7] for m in mans),
                   git_dirty=any(m.get("git_dirty") for m in mans))  # fmt: skip
    roles = {}
    for role in ROLES:
        sub = df[df["decision_role"] == role]
        if len(sub):
            roles[role] = role_summary(sub)
    return {"run_id": run_id, "manifest": man, "roles": roles}


def _comparison(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        m = run["manifest"]
        for role, r in run["roles"].items():
            best = r["threshold"]["best"] or {}
            rows.append({"run_id": run["run_id"], "n_deals": m.get("n_deals"),
                         "n_samples": m.get("n_samples"), "worlds": m.get("worlds"),
                         "role": role, "n": r["n"],
                         "call_rate": r["all"]["call_rate"]["rate"],
                         "call_rate_se": r["all"]["call_rate"]["se"],
                         "best_t": best.get("t"), "best_t_ev": best.get("ev"),
                         "best_t_se": best.get("se")})  # fmt: skip
    return rows


METHOD_KINDS = ("tournament", "cfr_bidding")
"""tuple of str: Run kinds shown in the Methods section."""

_TOURNAMENT_KEYS = ("run_id", "created_at", "n_pairs", "seed", "n_worlds", "strategy",
                    "reference", "methods", "control", "workers", "elapsed_seconds",
                    "git_sha", "git_dirty", "cardsim_version", "notes")  # fmt: skip
_CFR_KEYS = ("run_id", "created_at", "n_deals", "seed", "abstraction", "weighting",
             "probe_deals", "infosets", "workers", "elapsed_seconds", "git_sha",
             "git_dirty", "cardsim_version", "notes")  # fmt: skip


def tournament_summary(
    run_id: str, results_dir: str | Path = query.DEFAULT_RESULTS
) -> dict[str, Any]:
    """Summarize a method tournament (``kind = "tournament"``) for the Methods section.

    Parameters
    ----------
    run_id : str
        Run folder name.
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    dict
        ``run_id``, ``manifest`` (main fields), ``matches`` (``summary.json``: points
        per deal with paired SE per match) and ``crossplay``: the ``methods`` in the
        matrix, its ``reference`` and ``cells`` (partners ``x`` and ``y``, team
        ``(x, y)``'s points per deal against the reference, and ``partner_effect``:
        the cell minus the mean of ``x`` and ``y`` each partnered with itself).
    """
    run_dir = Path(results_dir) / run_id
    man = json.loads((run_dir / "manifest.json").read_text())
    matches = json.loads((run_dir / "summary.json").read_text())
    cross = [m for m in matches if m["group"] == "crossplay"]
    diag = {m["a_first"]: m["ppd"]["mean"] for m in cross if m["a_first"] == m["a_second"]}
    cells = []
    for m in cross:
        x, y = m["a_first"], m["a_second"]
        effect = None
        if x != y and x in diag and y in diag:
            effect = m["ppd"]["mean"] - (diag[x] + diag[y]) / 2
        cells.append({"x": x, "y": y, "mean": m["ppd"]["mean"], "se": m["ppd"]["se"],
                      "partner_effect": effect, "match_win": m.get("match_win")})  # fmt: skip
    order = [x for x in (man.get("methods") or []) if x in diag] or sorted(diag)
    return {
        "run_id": run_id,
        "manifest": {k: man.get(k) for k in _TOURNAMENT_KEYS},
        "matches": matches,
        "crossplay": {"methods": order, "reference": man.get("reference"), "cells": cells},
    }


def cfr_summary(run_id: str, results_dir: str | Path = query.DEFAULT_RESULTS) -> dict[str, Any]:
    """Summarize a CFR bidding run (``kind = "cfr_bidding"``) for the Methods section.

    Parameters
    ----------
    run_id : str
        Run folder name.
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    dict
        ``run_id``, ``manifest``, ``curve`` (training checkpoints: deals, infosets,
        probe gains) and ``calls`` (per role: the CFR policy's call and alone rates,
        the heuristic's call rate, and call rate per point count; see
        :func:`cardsim.games.euchre.four_handed.cfr_bidding.call_curves`).
    """
    run_dir = Path(results_dir) / run_id
    man = json.loads((run_dir / "manifest.json").read_text())
    curve = pd.read_csv(run_dir / "curve.csv")
    calls = json.loads((run_dir / "calls.json").read_text())
    return {
        "run_id": run_id,
        "manifest": {k: man.get(k) for k in _CFR_KEYS},
        "curve": [{k: _f(v) for k, v in r.items()} for r in curve.to_dict("records")],
        "calls": calls,
    }


def dashboard_data(results_dir: str | Path = query.DEFAULT_RESULTS) -> dict[str, Any]:
    """Summarize every four-handed bidding study under ``results_dir``.

    Parameters
    ----------
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    dict
        ``variant`` (``"four_handed"``), ``generated_at``, ``results_dir``, ``roles``,
        ``suits``, ``heuristic`` (the bot's thresholds), ``runs`` (pools first, then
        single runs newest first; each a :func:`run_summary`), ``comparison`` and
        ``skipped``. Only JSON types; missing values are None.
    """
    listing = query.list_runs(results_dir, game=GAME)
    runs, skipped = [], []
    methods: dict[str, list[dict[str, Any]]] = {"tournaments": [], "cfr": []}
    for _, row in listing.iterrows():
        rid = row["run_id"]
        if row.get("kind") in METHOD_KINDS:
            try:
                if row["kind"] == "tournament":
                    methods["tournaments"].append(tournament_summary(rid, results_dir))
                else:
                    methods["cfr"].append(cfr_summary(rid, results_dir))
            except (OSError, KeyError, ValueError) as exc:
                skipped.append({"run_id": rid, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if row.get("kind") != "bid_study":
            skipped.append({"run_id": rid, "reason": f"kind is {row.get('kind')!r}"})
            continue
        try:
            runs.append(run_summary(rid, results_dir))
        except (OSError, KeyError, ValueError, pd.errors.ParserError) as exc:
            skipped.append({"run_id": rid, "reason": f"{type(exc).__name__}: {exc}"})
    # tournaments with a cross-play matrix first (newest first within each group)
    methods["tournaments"].sort(key=lambda t: not t["crossplay"]["cells"])
    loaded = {r["run_id"] for r in runs}
    pools = [run_summary(spec, results_dir)
             for spec in (pooled_groups(listing, results_dir) if len(listing) else [])
             if set(spec.split("+")) <= loaded]  # fmt: skip
    runs = pools + runs
    return {
        "variant": "four_handed",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "results_dir": str(Path(results_dir).resolve()),
        "roles": list(ROLES),
        "suits": list(SUIT_NAMES),
        "heuristic": {
            "order": _H.order_threshold,
            "call": _H.call_threshold,
            "alone": _H.alone_threshold,
        },
        "runs": runs,
        "comparison": _comparison(runs),
        "methods": methods,
        "skipped": skipped,
    }
