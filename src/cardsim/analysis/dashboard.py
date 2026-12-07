"""Static HTML dashboard of stored bidding studies.

:func:`dashboard_data` summarizes every study run under a results directory (read
through :mod:`cardsim.analysis.query`) into a JSON-ready dict, and
:func:`write_dashboard` embeds that dict in a single self-contained HTML file: no
server, no network, no third-party scripts. Regenerate it after each new study::

    uv run cardsim dashboard --results-dir results --out results/dashboard.html

Statistics
----------
Every mean is over decisions (rows) and is reported with its standard error
``std(ddof=1) / sqrt(n)`` across decisions, which already includes the Monte Carlo
noise inside each row's estimates. Rates use the binomial ``sqrt(p (1 - p) / n)``.

Feature breakdowns group decisions by visible-card features (trump count, bower
holding, off-suit aces) of a reference suit: either the strongest visible suit
(``best_strength_suit``, what a player can compute at the table) or the EV-best
suit (``best_call``, known only after simulation).

Variants
--------
This page is two-handed euchre's. Other variants supply their own summary through the
``dashboard_data`` part of their :class:`~cardsim.variants.Variant`
(``dashboard_data(results_dir, variant="four_handed")``); :func:`render_html` draws it
with the same template, styles and chart helpers and the variant's own sections
(``cardsim dashboard --variant four_handed``, ``/dashboard?variant=four_handed``).
Runs are listed per game and never pooled across variants.
"""

from __future__ import annotations

import html
import itertools
import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardsim.analysis import query
from cardsim.analysis.two_handed import guides
from cardsim.analysis.two_handed.features import OPTION_NAMES
from cardsim.variants import DEFAULT_VARIANT, get_variant

__all__ = [
    "DEFAULT_THRESHOLDS",
    "GUIDE_MIN_DEALS",
    "dashboard_data",
    "pooled_groups",
    "render_html",
    "role_summary",
    "run_summary",
    "threshold_curve",
    "write_dashboard",
]

DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(float(t) for t in np.arange(3.0, 10.01, 0.5))
"""tuple of float: ``call_threshold`` values scanned by :func:`threshold_curve`."""

GUIDE_MIN_DEALS = 1000
"""int: fewest deals for which a run gets player guides (fitted rules need data)."""

ROLES = ("non_dealer", "dealer_stuck")
_SUITS = OPTION_NAMES[:4]
_MANIFEST_KEYS = (
    "run_id",
    "kind",
    "created_at",
    "game",
    "n_deals",
    "n_samples",
    "mode",
    "pass_mode",
    "nested_samples",
    "seed",
    "n_records",
    "workers",
    "elapsed_seconds",
    "git_sha",
    "git_dirty",
    "cardsim_version",
    "schema_version",
    "config_path",
    "heuristic_rule",
    "notes",
)
LEGACY_HEURISTIC = "suit_strength>=6"
"""str: ``heuristic_rule`` of runs from before the manifest recorded it (schema 1.0)."""
_BOWERS = ("none", "right only", "left only", "both")


# ------------------------------------------------------------------- helpers
def _f(x: Any) -> float | None:
    """Convert to a JSON-safe float (NaN and inf become None)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _mean_se(values: Any) -> dict[str, Any]:
    """Mean, standard error and count of the finite entries of ``values``."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"mean": None, "se": None, "n": 0}
    se = float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"mean": _f(v.mean()), "se": _f(se), "n": n}


def _rate(mask: Any) -> dict[str, Any]:
    """Proportion of true entries with its binomial standard error."""
    m = np.asarray(mask, dtype=bool)
    n = len(m)
    if n == 0:
        return {"rate": None, "se": None, "n": 0}
    p = float(m.mean())
    return {"rate": p, "se": _f(np.sqrt(p * (1 - p) / n)), "n": n}


def _pick(df: pd.DataFrame, prefix: str, choices: pd.Series) -> np.ndarray:
    """Per row, the value of column ``f"{prefix}_{choice}"`` for that row's choice."""
    table = df[[f"{prefix}_{o}" for o in OPTION_NAMES]].to_numpy(dtype=float)
    idx = choices.map({o: i for i, o in enumerate(OPTION_NAMES)}).to_numpy()
    return table[np.arange(len(df)), idx]


def _suit_feature(df: pd.DataFrame, feature: str, suits: pd.Series) -> np.ndarray:
    """Per row, feature column ``f"{feature}_{suit}"`` for that row's suit."""
    table = df[[f"{feature}_{s}" for s in _SUITS]].to_numpy()
    idx = suits.map({s: i for i, s in enumerate(_SUITS)}).to_numpy()
    return table[np.arange(len(df)), idx]


# ---------------------------------------------------------------- summaries
def threshold_curve(
    df: pd.DataFrame, thresholds: Sequence[float] = DEFAULT_THRESHOLDS
) -> list[dict[str, Any]]:
    """Value of the rule "call the strongest visible suit if strength >= t, else pass".

    Parameters
    ----------
    df : pandas.DataFrame
        Non-dealer decision records (rows with NaN ``ev_pass`` are dropped).
    thresholds : Sequence of float, default DEFAULT_THRESHOLDS
        Values of ``t`` to score.

    Returns
    -------
    list of dict
        Per threshold: ``t``, ``ev`` (mean value of the rule) with ``se`` and ``n``,
        ``call_frac`` (fraction of decisions where the rule calls) and ``regret``
        (mean ``best_ev`` minus the rule's value) with ``regret_se``.
    """
    df = df[df["ev_pass"].notna()]
    ev_call = _pick(df, "ev", df["best_strength_suit"])
    ev_pass = df["ev_pass"].to_numpy(dtype=float)
    strength = df["best_strength"].to_numpy(dtype=float)
    best = df["best_ev"].to_numpy(dtype=float)
    out = []
    for t in thresholds:
        calls = strength >= t
        value = np.where(calls, ev_call, ev_pass)
        v, r = _mean_se(value), _mean_se(best - value)
        out.append(
            {
                "t": float(t),
                "ev": v["mean"],
                "se": v["se"],
                "n": v["n"],
                "call_frac": _f(calls.mean()) if len(calls) else None,
                "regret": r["mean"],
                "regret_se": r["se"],
            }
        )
    return out


def _breakdown(df: pd.DataFrame, suits: pd.Series) -> dict[str, list[dict[str, Any]]]:
    """Group decisions by trump count, bowers and off-aces of each row's suit."""
    trumps = _suit_feature(df, "trumps", suits).astype(int)
    right = _suit_feature(df, "right", suits).astype(int)
    left = _suit_feature(df, "left", suits).astype(int)
    aces = _suit_feature(df, "off_aces", suits).astype(int)
    bowers = np.array(_BOWERS)[right + 2 * left]
    calls = (df["best_action"] != "pass").to_numpy()
    gain = (df["best_call_ev"] - df["ev_pass"]).to_numpy(dtype=float)
    best_call_ev = df["best_call_ev"].to_numpy(dtype=float)

    def groups(keys: np.ndarray, order: Sequence[Any]) -> list[dict[str, Any]]:
        rows = []
        for k in order:
            m = keys == k
            if not m.any():
                continue
            c, g, b = _rate(calls[m]), _mean_se(gain[m]), _mean_se(best_call_ev[m])
            rows.append(
                {
                    "value": k if isinstance(k, str) else int(k),
                    "n": int(m.sum()),
                    "call_rate": c["rate"],
                    "call_rate_se": c["se"],
                    "gain": g["mean"],
                    "gain_se": g["se"],
                    "best_call_ev": b["mean"],
                    "best_call_ev_se": b["se"],
                }
            )
        return rows

    return {
        "trumps": groups(trumps, sorted(set(trumps.tolist()))),
        "bowers": groups(bowers, _BOWERS),
        "off_aces": groups(aces, sorted(set(aces.tolist()))),
    }


def role_summary(
    df: pd.DataFrame, thresholds: Sequence[float] = DEFAULT_THRESHOLDS
) -> dict[str, Any]:
    """Summarize the decisions of one role in one run.

    Parameters
    ----------
    df : pandas.DataFrame
        Records of a single ``decision_role``.
    thresholds : Sequence of float, default DEFAULT_THRESHOLDS
        Thresholds for the calibration curve (non-dealer rows only).

    Returns
    -------
    dict
        ``n``; ``best_action`` (count, fraction and SE per option); ``call_rate``;
        ``best_ev`` (mean value of the best option); ``best_call`` (EV, P(make),
        P(march), P(euchred) of each row's best suit, with SEs); ``strength_match``
        (how often ``best_call == best_strength_suit`` and the EV lost when not);
        ``heuristic`` (agreement of ``heuristic_action`` with ``best_action`` and
        EV lost); ``breakdown`` keyed by reference suit (``best_strength`` or
        ``best_call``) then feature; ``threshold`` (see :func:`threshold_curve`,
        empty for the stuck dealer, who cannot pass) and ``best_threshold``.
    """
    df = df.reset_index(drop=True)
    n = len(df)
    role = str(df["decision_role"].iloc[0]) if n else None
    counts = df["best_action"].value_counts()
    options = [o for o in OPTION_NAMES if role != "dealer_stuck" or o != "pass"]
    best_action = []
    for o in options:
        r = _rate((df["best_action"] == o).to_numpy())
        best_action.append({"option": o, "count": int(counts.get(o, 0)), "frac": r["rate"],
                            "se": r["se"]})  # fmt: skip

    bc = query.call_success_rate(df, "best_call")
    best_call: dict[str, Any] = {"ev": _f(bc.get("ev")),
                                 "ev_se": _mean_se(df["best_call_ev"])["se"]}  # fmt: skip
    for p in ("p_make", "p_march", "p_euchred"):
        s = _mean_se(_pick(df, p, df["best_call"]))
        best_call[p], best_call[f"{p}_se"] = s["mean"], s["se"]

    match = (df["best_call"] == df["best_strength_suit"]).to_numpy()
    lost = df["best_call_ev"].to_numpy(dtype=float) - _pick(df, "ev", df["best_strength_suit"])
    m = _rate(match)
    strength_match = {
        "rate": m["rate"],
        "se": m["se"],
        "n_differ": int((~match).sum()),
        "ev_lost": _mean_se(lost),
        "ev_lost_when_differ": _mean_se(lost[~match]),
    }

    h_agree = _rate((df["heuristic_action"] == df["best_action"]).to_numpy())
    h_lost = df["best_ev"].to_numpy(dtype=float) - _pick(df, "ev", df["heuristic_action"])
    heuristic = {
        "agree_rate": h_agree["rate"],
        "agree_se": h_agree["se"],
        "ev_lost": _mean_se(h_lost),
        "call_rate": _rate((df["heuristic_action"] != "pass").to_numpy())["rate"],
    }

    curve = threshold_curve(df, thresholds) if role == "non_dealer" else []
    scored = [c for c in curve if c["ev"] is not None]
    best_t = max(scored, key=lambda c: c["ev"]) if scored else None
    has_pass = df["ev_pass"].notna().any()
    return {
        "n": n,
        "best_action": best_action,
        "call_rate": _rate((df["best_action"] != "pass").to_numpy()),
        "best_ev": _mean_se(df["best_ev"]),
        "best_call": best_call,
        "pass_ev": _mean_se(df["ev_pass"]) if has_pass else None,
        "strength_match": strength_match,
        "heuristic": heuristic,
        "breakdown": {
            "best_strength": _breakdown(df, df["best_strength_suit"]),
            "best_call": _breakdown(df, df["best_call"]),
        },
        "threshold": curve,
        "best_threshold": best_t,
    }


def run_summary(
    run_id: str,
    results_dir: str | Path = query.DEFAULT_RESULTS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    with_guides: bool = True,
) -> dict[str, Any]:
    """Summarize one stored study run (or a pool of runs) per decision role.

    Parameters
    ----------
    run_id : str
        Run folder name, or several joined with ``+`` to pool them (see
        :func:`pooled_groups`).
    results_dir : str or Path, default "results"
        Directory holding run folders.
    thresholds : Sequence of float, default DEFAULT_THRESHOLDS
        Thresholds for the calibration curve.
    with_guides : bool, default True
        Add player guides (see :mod:`cardsim.analysis.two_handed.guides`) when the run has at
        least :data:`GUIDE_MIN_DEALS` deals and its pass values are not omniscient.

    Returns
    -------
    dict
        ``run_id``, ``manifest`` (the reproducibility fields of the manifest; for a
        pool, summed counts and ``pooled_from``), ``roles`` mapping each decision role
        to :func:`role_summary`, and ``guides`` (``None`` or a dict with ``suit``
        per role and ``call`` for the non-dealer).
    """
    ids = run_id.split("+")
    mans = [query.load_manifest(r, results_dir) for r in ids]
    df = query.load_pooled(run_id, results_dir)
    man = {k: mans[0].get(k) for k in _MANIFEST_KEYS}
    man["heuristic_rule"] = man.get("heuristic_rule") or LEGACY_HEURISTIC
    if len(ids) > 1:
        man.update(
            run_id=run_id,
            created_at=max(m.get("created_at") or "" for m in mans),
            n_deals=int(df["seed"].nunique()),
            n_records=len(df),
            seed=min(m.get("seed", 0) for m in mans),
            elapsed_seconds=round(sum(m.get("elapsed_seconds") or 0 for m in mans), 2),
            git_sha=", ".join(str(m.get("git_sha") or "?")[:7] for m in mans),
            git_dirty=any(m.get("git_dirty") for m in mans),
            pooled_from=ids,
        )
    roles = {}
    for role in ROLES:
        sub = query.apply_filters(df, decision_role=role)
        if len(sub):
            roles[role] = role_summary(sub, thresholds)
    out = {"run_id": run_id, "manifest": man, "roles": roles, "guides": None}
    if with_guides and man.get("pass_mode") != "omniscient":
        n = int(df["seed"].nunique())
        if n >= GUIDE_MIN_DEALS:
            out["guides"] = _guides(df)
    return out


def _guides(df: pd.DataFrame) -> dict[str, Any]:
    g: dict[str, Any] = {"suit": {}, "call": None}
    for role in ROLES:
        sub = df[df["decision_role"] == role].reset_index(drop=True)
        if not len(sub):
            continue
        long = guides.suit_features(sub)
        g["suit"][role] = guides.suit_guide(sub, long=long)
        if role == "non_dealer" and sub["ev_pass"].notna().any():
            g["call"] = guides.call_guide(sub, long=long)
    return g


def pooled_groups(listing: pd.DataFrame, results_dir: str | Path) -> list[str]:
    """Bid-study runs that can be pooled: same rules and settings, disjoint deals.

    Parameters
    ----------
    listing : pandas.DataFrame
        :func:`~cardsim.analysis.query.list_runs` output.
    results_dir : str or Path
        Directory holding run folders.

    Returns
    -------
    list of str
        One ``"a+b[+...]"`` spec per group of two or more runs (ordered by seed) whose
        game, rules config, worlds, world mode, pass mode and recorded heuristic rule
        (what ``heuristic_action`` means) match and whose seed ranges
        ``[seed, seed + n_deals)`` do not overlap.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for rid in listing.loc[listing["kind"] == "bid_study", "run_id"]:
        m = query.load_manifest(rid, results_dir)
        key = json.dumps([m.get("game"), m.get("config"), m.get("n_samples"), m.get("mode"),
                          m.get("pass_mode"),
                          m.get("nested_samples") if m.get("pass_mode") == "nested" else None,
                          m.get("heuristic_rule") or LEGACY_HEURISTIC],
                         sort_keys=True, default=str)  # fmt: skip
        groups.setdefault(key, []).append(m)
    specs = []
    for ms in groups.values():
        if len(ms) < 2:
            continue
        ms = sorted(ms, key=lambda m: m.get("seed", 0))
        spans = [(m.get("seed", 0), m.get("seed", 0) + m.get("n_deals", 0)) for m in ms]
        if all(a[1] <= b[0] for a, b in itertools.pairwise(spans)):
            specs.append("+".join(m["run_id"] for m in ms))
    return specs


def _comparison(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        m = run["manifest"]
        for role, r in run["roles"].items():
            bt = r["best_threshold"] or {}
            rows.append(
                {
                    "run_id": run["run_id"],
                    "created_at": m.get("created_at"),
                    "n_deals": m.get("n_deals"),
                    "n_samples": m.get("n_samples"),
                    "pass_mode": m.get("pass_mode"),
                    "role": role,
                    "n": r["n"],
                    "call_rate": r["call_rate"]["rate"],
                    "call_rate_se": r["call_rate"]["se"],
                    "best_ev": r["best_ev"]["mean"],
                    "best_ev_se": r["best_ev"]["se"],
                    "best_call_ev": r["best_call"]["ev"],
                    "best_call_ev_se": r["best_call"]["ev_se"],
                    "strength_match": r["strength_match"]["rate"],
                    "heuristic_agree": r["heuristic"]["agree_rate"],
                    "heuristic_ev_lost": r["heuristic"]["ev_lost"]["mean"],
                    "heuristic_ev_lost_se": r["heuristic"]["ev_lost"]["se"],
                    "best_t": bt.get("t"),
                    "best_t_ev": bt.get("ev"),
                    "best_t_se": bt.get("se"),
                }
            )
    return rows


def dashboard_data(
    results_dir: str | Path = query.DEFAULT_RESULTS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    variant: str = DEFAULT_VARIANT,
) -> dict[str, Any]:
    """Summarize every bidding study of one variant under ``results_dir``.

    Runs without a ``manifest.json`` (still running) or whose ``kind`` is not
    ``"bid_study"`` are skipped; runs that fail to load are listed in ``skipped``.

    Parameters
    ----------
    results_dir : str or Path, default "results"
        Directory holding run folders.
    thresholds : Sequence of float, default DEFAULT_THRESHOLDS
        Thresholds for the calibration curve (two-handed only).
    variant : str, default DEFAULT_VARIANT
        Variant name; anything but ``"two_handed"`` is summarized by that variant's
        ``dashboard_data`` part, whose output also carries ``variant``.

    Returns
    -------
    dict
        ``generated_at``, ``results_dir``, ``thresholds``, ``runs`` (pools of runs
        from :func:`pooled_groups` first, then single runs newest first, each a
        :func:`run_summary`), ``comparison`` (one row per run and role) and
        ``skipped`` (``run_id`` and ``reason`` for runs left out). Contains only
        JSON types; missing values are None.

    Raises
    ------
    KeyError
        If ``variant`` is unknown or has no dashboard.
    """
    if variant != "two_handed":
        return get_variant(variant).load("dashboard_data")(results_dir)
    listing = query.list_runs(results_dir, game=get_variant(variant).game)
    runs, skipped = [], []
    for _, row in listing.iterrows():
        rid = row["run_id"]
        if row.get("kind") != "bid_study":
            skipped.append({"run_id": rid, "reason": f"kind is {row.get('kind')!r}"})
            continue
        try:
            runs.append(run_summary(rid, results_dir, thresholds))
        except (OSError, KeyError, ValueError, pd.errors.ParserError) as exc:
            skipped.append({"run_id": rid, "reason": f"{type(exc).__name__}: {exc}"})
    loaded = {r["run_id"] for r in runs}
    pools = []
    for spec in pooled_groups(listing, results_dir) if len(listing) else []:
        if set(spec.split("+")) <= loaded:
            pools.append(run_summary(spec, results_dir, thresholds))
    runs = pools + runs  # pooled first: the largest sample is the default view
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "results_dir": str(Path(results_dir).resolve()),
        "thresholds": list(thresholds),
        "runs": runs,
        "comparison": _comparison(runs),
        "skipped": skipped,
    }


# --------------------------------------------------------------------- HTML
def render_html(data: dict[str, Any], nav: str = "") -> str:
    """Render dashboard data as one self-contained HTML document.

    Parameters
    ----------
    data : dict
        Output of :func:`dashboard_data`.
    nav : str, default ""
        HTML inserted at the top of the body (the web app's navigation bar).

    Returns
    -------
    str
        HTML with the data embedded as JSON and inline CSS/JS only.
    """
    payload = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    four = data.get("variant") == "four_handed"
    title = (f"cardsim {'four-handed ' if four else ''}bidding dashboard "
             f"({len(data['runs'])} runs)")  # fmt: skip
    return (
        _TEMPLATE.replace("__TITLE__", html.escape(title))
        .replace("__HEADING__", "Four-handed bidding studies" if four else "Bidding studies")
        .replace("__CSS__", _CSS)
        .replace("__JS__", _JS_HEAD + (_JS_FOUR if four else _JS_TWO))
        .replace("__DATA__", payload)
        .replace("__NAV__", nav)
    )


def write_dashboard(
    results_dir: str | Path = query.DEFAULT_RESULTS,
    out: str | Path | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    variant: str = DEFAULT_VARIANT,
) -> tuple[Path, dict[str, Any]]:
    """Summarize ``results_dir`` and write the dashboard HTML.

    Parameters
    ----------
    results_dir : str or Path, default "results"
        Directory holding run folders.
    out : str or Path, optional
        Output file; defaults to ``<results_dir>/dashboard.html`` for two-handed
        euchre and ``<results_dir>/dashboard_<variant>.html`` for other variants.
    thresholds : Sequence of float, default DEFAULT_THRESHOLDS
        Thresholds for the calibration curve.
    variant : str, default DEFAULT_VARIANT
        Variant whose studies to show.

    Returns
    -------
    tuple of (Path, dict)
        The file written and the data embedded in it.
    """
    data = dashboard_data(results_dir, thresholds, variant)
    name = "dashboard.html" if variant == "two_handed" else f"dashboard_{variant}.html"
    path = Path(out) if out else Path(results_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(data), encoding="utf-8")
    return path, data


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>__CSS__</style>
</head>
<body>
__NAV__
<header>
  <h1>__HEADING__</h1>
  <p class="sub" id="generated"></p>
</header>
<main id="app"></main>
<div id="tip" role="tooltip" hidden></div>
<script type="application/json" id="data">__DATA__</script>
<script>__JS__</script>
</body>
</html>
"""

_CSS = """
:root {
  color-scheme: light;
  --bg: #f7f7f5; --surface: #ffffff; --border: #e3e3e0;
  --text: #191919; --text-2: #666666; --grid: #ececea;
  --series-1: #257de0; --band: rgba(37,125,224,0.16); --ref: #8a8a8a;
  --accent-bg: #e8f1fc;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #111111; --surface: #191919; --border: #2e2e2e;
    --text: #efefef; --text-2: #9c9c9c; --grid: #262626;
    --series-1: #338ced; --band: rgba(51,140,237,0.22); --ref: #8a8a8a;
    --accent-bg: #1a2a3d;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #111111; --surface: #191919; --border: #2e2e2e;
  --text: #efefef; --text-2: #9c9c9c; --grid: #262626;
  --series-1: #338ced; --band: rgba(51,140,237,0.22); --ref: #8a8a8a;
  --accent-bg: #1a2a3d;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
header, main { max-width: 1180px; margin: 0 auto; padding: 0 16px; }
header { padding-top: 24px; }
h1 { font-size: 22px; margin: 0 0 2px; }
h2 { font-size: 17px; margin: 28px 0 10px; }
h3 { font-size: 14px; margin: 0 0 8px; color: var(--text); }
.sub, .note { color: var(--text-2); font-size: 12.5px; }
.note { margin: 6px 0 0; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; margin-bottom: 14px; }
.grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); }
.grid.wide { grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); }
@media (max-width: 640px) { .grid.wide { grid-template-columns: 1fr; } }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 14px 0; }
select { font: inherit; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--surface); color: var(--text); max-width: 100%; }
.tabs { display: inline-flex; border: 1px solid var(--border); border-radius: 8px;
  overflow: hidden; }
.tabs button { font: inherit; border: 0; background: var(--surface); color: var(--text-2);
  padding: 6px 12px; cursor: pointer; }
.tabs button[aria-pressed="true"] { background: var(--accent-bg); color: var(--text);
  font-weight: 600; }
.tiles { display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 10px 12px; }
.tile .k { color: var(--text-2); font-size: 12px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .s { color: var(--text-2); font-size: 12px; font-variant-numeric: tabular-nums; }
.scroll { overflow-x: auto; }
.chartbox { max-width: 760px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid);
  white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--text-2); font-weight: 500; font-size: 12.5px; }
td .se { color: var(--text-2); font-size: 12px; }
tr.hl td { background: var(--accent-bg); }
.guide-rule { font-size: 15px; line-height: 1.5; padding: 10px 12px;
  border-left: 3px solid var(--series-1); background: var(--accent-bg);
  border-radius: 6px; margin: 6px 0 10px; }
td.v-call { background: rgba(47,133,90,0.18); }
td.v-pass { background: rgba(197,48,48,0.14); }
td.v-close { background: rgba(214,158,46,0.16); }
.chart td { text-align: center; }
.chart td small { display: block; color: var(--text-2); font-size: 11px; }
.barcell { display: inline-block; height: 8px; border-radius: 0 4px 4px 0;
  background: var(--series-1); vertical-align: middle; margin-right: 6px; }
dl.meta { display: grid; grid-template-columns: max-content 1fr; gap: 3px 14px; margin: 0; }
dl.meta dt { color: var(--text-2); }
dl.meta dd { margin: 0; overflow-wrap: anywhere; }
ul.notes { margin: 6px 0 0; padding-left: 18px; color: var(--text-2); font-size: 12.5px; }
svg text { fill: var(--text-2); font-size: 11px; }
svg .axis { stroke: var(--border); }
svg .gridl { stroke: var(--grid); }
#tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface);
  color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px;
  font-size: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.15); white-space: nowrap; }
.empty { padding: 40px 0; color: var(--text-2); }
"""

_JS_HEAD = r"""
(function () {
  const D = JSON.parse(document.getElementById("data").textContent);
  const app = document.getElementById("app");
  const tip = document.getElementById("tip");
  const state = { run: 0, role: "non_dealer", ref: "best_strength" };
  const ROLE_LABEL = { non_dealer: "Non-dealer (call or pass)",
                       dealer_stuck: "Stuck dealer (forced call)" };
  const esc = s => String(s ?? "").replace(/[&<>"]/g,
    c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const num = (x, d = 3) => x == null ? "&ndash;" : Number(x).toFixed(d);
  const pct = (x, d = 1) => x == null ? "&ndash;" : (100 * x).toFixed(d) + "%";
  const pm = (x, se, d = 3) => x == null ? "&ndash;" :
    num(x, d) + (se == null ? "" : ` <span class="se">± ${num(se, d)}</span>`);
  const pmPct = (x, se) => x == null ? "&ndash;" :
    pct(x) + (se == null ? "" : ` <span class="se">± ${pct(se)}</span>`);
  const h = (tag, attrs, inner) => `<${tag}${attrs ? " " + attrs : ""}>${inner ?? ""}</${tag}>`;

  document.getElementById("generated").textContent =
    `Generated ${D.generated_at} from ${D.results_dir} · ${D.runs.length} run(s)`;

  function showTip(evt, text) {
    tip.innerHTML = text; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let x = evt.clientX + 12, y = evt.clientY + 12;
    if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - 12;
    if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - 12;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.hidden = true; }

  function tile(k, v, s) {
    return `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div>` +
      `<div class="s">${s ?? ""}</div></div>`;
  }

  function table(cols, rows, opts = {}) {
    const head = h("tr", "", cols.map(c => h("th", c.title ? `title="${esc(c.title)}"` : "",
      c.label)).join(""));
    const body = rows.map((r, i) => h("tr", opts.hl && opts.hl(r, i) ? 'class="hl"' : "",
      cols.map(c => h("td", "", c.fmt(r))).join(""))).join("");
    return `<div class="scroll"><table>${h("thead", "", head)}${h("tbody", "", body)}` +
      `</table></div>`;
  }

  // Horizontal bars, one series, with SE whiskers and a direct value label.
  function barChart(items) {
    const W = 520, rowH = 30, L = 90, R = 120, H = items.length * rowH + 8;
    const max = Math.max(...items.map(d => (d.frac || 0) + (d.se || 0)), 0.01);
    const x = v => L + (W - L - R) * v / max;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" ` +
      `aria-label="Best action frequencies">`;
    items.forEach((d, i) => {
      const y = 4 + i * rowH, bh = 16, cy = y + rowH / 2;
      const w = Math.max(x(d.frac || 0) - L, 0);
      s += `<text x="${L - 8}" y="${cy + 4}" text-anchor="end">${esc(d.option)}</text>`;
      if (w > 0) s += `<path d="M${L},${cy - bh / 2} h${Math.max(w - 4, 0)} ` +
        `a4,4 0 0 1 4,4 v${bh - 8} a4,4 0 0 1 -4,4 h${-Math.max(w - 4, 0)} z" ` +
        `fill="var(--series-1)"/>`;
      if (d.se) {
        const a = x(Math.max(d.frac - d.se, 0)), b = x(d.frac + d.se);
        s += `<line x1="${a}" x2="${b}" y1="${cy}" y2="${cy}" stroke="var(--text)" ` +
          `stroke-width="1.5"/>`;
      }
      s += `<text x="${x(d.frac + (d.se || 0)) + 6}" y="${cy + 4}">${pct(d.frac)} ` +
        `(${d.count})</text>`;
      s += `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent" ` +
        `data-tip="${esc(`<b>${d.option}</b><br>${d.count} decisions<br>` +
        `${pct(d.frac)} ± ${pct(d.se)}`)}"/>`;
    });
    return s + "</svg>";
  }

  // Line with SE band plus labelled dashed reference lines.
  function thresholdChart(curve, refs, xlabel) {
    const W = 620, H = 300, L = 52, R = 130, T = 14, B = 38;
    const pts = curve.filter(c => c.ev != null);
    if (!pts.length) return '<p class="note">No non-dealer rows.</p>';
    const vals = pts.flatMap(c => [c.ev - (c.se || 0), c.ev + (c.se || 0)])
      .concat(refs.map(r => r.value).filter(v => v != null));
    let lo = Math.min(...vals), hi = Math.max(...vals);
    const pad = (hi - lo) * 0.08 || 0.05; lo -= pad; hi += pad;
    const t0 = pts[0].t, t1 = pts[pts.length - 1].t;
    const x = t => L + (W - L - R) * (t - t0) / ((t1 - t0) || 1);
    const y = v => T + (H - T - B) * (hi - v) / (hi - lo);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" ` +
      `aria-label="Threshold calibration curve">`;
    const step = niceStep((hi - lo) / 5);
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      s += `<line class="gridl" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>` +
        `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${num(v, 2)}</text>`;
    }
    pts.forEach(c => { if (Number.isInteger(c.t)) s +=
      `<text x="${x(c.t)}" y="${H - B + 16}" text-anchor="middle">${c.t}</text>`; });
    s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>`;
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">` +
      `${xlabel || "call_threshold t (call strongest visible suit if strength ≥ t)"}</text>`;
    s += `<text x="12" y="${(T + H - B) / 2}" text-anchor="middle" ` +
      `transform="rotate(-90 12 ${(T + H - B) / 2})">mean EV per decision</text>`;
    const used = [];
    refs.forEach(r => {
      if (r.value == null) return;
      let ly = y(r.value) + 4;
      while (used.some(u => Math.abs(u - ly) < 13)) ly += 13;
      used.push(ly);
      s += `<line x1="${L}" x2="${W - R}" y1="${y(r.value)}" y2="${y(r.value)}" ` +
        `stroke="var(--ref)" stroke-width="1" stroke-dasharray="4 4"/>` +
        `<text x="${W - R + 6}" y="${ly}">${esc(r.label)} ${num(r.value, 3)}</text>`;
    });
    const up = pts.map(c => `${x(c.t)},${y(c.ev + (c.se || 0))}`);
    const dn = pts.slice().reverse().map(c => `${x(c.t)},${y(c.ev - (c.se || 0))}`);
    s += `<polygon points="${up.concat(dn).join(" ")}" fill="var(--band)"/>`;
    s += `<polyline points="${pts.map(c => `${x(c.t)},${y(c.ev)}`).join(" ")}" ` +
      `fill="none" stroke="var(--series-1)" stroke-width="2"/>`;
    const bestT = pts.reduce((a, b) => b.ev > a.ev ? b : a);
    s += `<circle cx="${x(bestT.t)}" cy="${y(bestT.ev)}" r="4.5" fill="var(--series-1)" ` +
      `stroke="var(--surface)" stroke-width="2"/>`;
    pts.forEach((c, i) => {
      const xa = i ? (x(pts[i - 1].t) + x(c.t)) / 2 : L;
      const xb = i < pts.length - 1 ? (x(c.t) + x(pts[i + 1].t)) / 2 : W - R;
      s += `<rect x="${xa}" y="${T}" width="${xb - xa}" height="${H - T - B}" ` +
        `fill="transparent" data-tip="${esc(`<b>t = ${c.t}</b><br>` +
        `mean EV ${num(c.ev)} ± ${num(c.se)}<br>calls ${pct(c.call_frac)} of ${c.n}<br>` +
        `regret vs best ${num(c.regret)} ± ${num(c.regret_se)}`)}"/>`;
    });
    return s + "</svg>";
  }
  function niceStep(x) {
    const p = Math.pow(10, Math.floor(Math.log10(x))), m = x / p;
    return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
  }
"""
"""str: Chart and table helpers shared by every variant's page."""

_JS_TWO = r"""
  function comparison() {
    if (D.runs.length < 2) return "";
    const cols = [
      { label: "run", fmt: r => esc(r.run_id) },
      { label: "role", fmt: r => esc(r.role) },
      { label: "deals", fmt: r => r.n_deals },
      { label: "worlds", fmt: r => r.n_samples },
      { label: "pass_mode", fmt: r => esc(r.pass_mode) },
      { label: "call rate", fmt: r => pmPct(r.call_rate, r.call_rate_se) },
      { label: "best EV", fmt: r => pm(r.best_ev, r.best_ev_se) },
      { label: "best call EV", fmt: r => pm(r.best_call_ev, r.best_call_ev_se) },
      { label: "call = strongest", fmt: r => pct(r.strength_match) },
      { label: "heuristic = best", fmt: r => pct(r.heuristic_agree) },
      { label: "heuristic EV lost", fmt: r => pm(r.heuristic_ev_lost, r.heuristic_ev_lost_se) },
      { label: "best t", title: "call_threshold maximizing mean EV (non-dealer)",
        fmt: r => r.best_t == null ? "&ndash;" : `${r.best_t} (${pm(r.best_t_ev, r.best_t_se)})` },
    ];
    return h("h2", "", "Compare runs") + `<div class="card">` + table(cols, D.comparison,
      { hl: r => r.run_id === D.runs[state.run].run_id }) +
      `<p class="note">Highlighted rows: the run selected below. ` +
      `± values are standard errors across decisions.</p></div>`;
  }

  function metadata(run) {
    const m = run.manifest;
    const rows = [
      ["run_id", m.run_id], ...(m.pooled_from ? [["pooled from", m.pooled_from.join(", ")]] : []),
      ["created_at", m.created_at], ["deals", m.n_deals],
      ["worlds per decision", `${m.n_samples} (mode ${m.mode})`],
      ["pass_mode", m.pass_mode + (m.pass_mode === "nested" ?
        ` (${m.nested_samples} inner)` : "")],
      ["seed", m.seed], ["records", m.n_records],
      ["git", (m.git_sha || "unknown") + (m.git_dirty ? " (dirty)" : "")],
      ["cardsim / schema", `${m.cardsim_version} / ${m.schema_version}`],
      ["elapsed", m.elapsed_seconds == null ? "&ndash;" :
        `${m.elapsed_seconds}s on ${m.workers} worker(s)`],
      ["config", m.config_path || "standard rules"],
    ];
    return `<div class="card"><h3>Run metadata</h3><dl class="meta">` +
      rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("") + `</dl>` +
      `<h3 style="margin-top:12px">Bias notes</h3><ul class="notes">` +
      (m.notes || []).map(n => `<li>${esc(n)}</li>`).join("") + `</ul></div>`;
  }

  function breakdownTable(rows, label, isNd) {
    const cols = [
      { label, fmt: r => esc(r.value) },
      { label: "n", fmt: r => r.n },
    ];
    if (isNd) {
      cols.push({ label: "call rate", fmt: r =>
        `<span class="barcell" style="width:${Math.round(60 * (r.call_rate || 0))}px">` +
        `</span>${pmPct(r.call_rate, r.call_rate_se)}` });
      cols.push({ label: "EV(best call) &minus; EV(pass)",
        title: "mean of best_call_ev &minus; ev_pass", fmt: r => pm(r.gain, r.gain_se) });
    }
    cols.push({ label: "EV(best call)", fmt: r => pm(r.best_call_ev, r.best_call_ev_se) });
    return table(cols, rows);
  }

  function roleView(r, role, run) {
    const isNd = role === "non_dealer";
    const bc = r.best_call, sm = r.strength_match, he = r.heuristic;
    let s = `<div class="tiles">` +
      tile("decisions", r.n, "") +
      (isNd ? tile("call rate", pct(r.call_rate.rate), `± ${pct(r.call_rate.se)}`) : "") +
      tile("mean EV of best option", num(r.best_ev.mean), `± ${num(r.best_ev.se)}`) +
      tile("best call EV", num(bc.ev), `± ${num(bc.ev_se)}`) +
      tile("best call P(make)", pct(bc.p_make), `± ${pct(bc.p_make_se)}`) +
      tile("best call P(march)", pct(bc.p_march), `± ${pct(bc.p_march_se)}`) +
      tile("best call P(euchred)", pct(bc.p_euchred), `± ${pct(bc.p_euchred_se)}`) +
      (isNd && r.pass_ev ? tile("pass EV", num(r.pass_ev.mean), `± ${num(r.pass_ev.se)}`) : "") +
      `</div>`;

    s += `<div class="grid" style="margin-top:14px">`;
    s += `<div class="card"><h3>Best action frequency</h3>${barChart(r.best_action)}` +
      `<p class="note">Option with the highest mean EV per decision; bars show ± 1 SE.</p>` +
      `</div>`;
    s += `<div class="card"><h3>Best call vs strongest visible suit</h3>` +
      `<div class="tiles">` +
      tile("best_call = best_strength_suit", pct(sm.rate), `± ${pct(sm.se)}`) +
      tile("EV lost when they differ", num(sm.ev_lost_when_differ.mean),
           `± ${num(sm.ev_lost_when_differ.se)} · n ${sm.ev_lost_when_differ.n}`) +
      tile("EV lost, all decisions", num(sm.ev_lost.mean), `± ${num(sm.ev_lost.se)}`) +
      `</div><p class="note">EV lost = best_call_ev &minus; ev of the strongest visible suit.</p>` +
      `<h3 style="margin-top:14px">Heuristic agent</h3><div class="tiles">` +
      tile("heuristic = best_action", pct(he.agree_rate), `± ${pct(he.agree_se)}`) +
      tile("mean EV lost", num(he.ev_lost.mean), `± ${num(he.ev_lost.se)}`) +
      (isNd ? tile("heuristic call rate", pct(he.call_rate), "") : "") +
      `</div><p class="note">EV lost = best_ev &minus; ev of heuristic_action ` +
      `(HeuristicAgent as of this run: ${esc(run.manifest.heuristic_rule)}).</p></div>`;
    s += `</div>`;

    if (isNd) {
      const bt = r.best_threshold;
      const refs = [
        { label: "always pass", value: r.pass_ev && r.pass_ev.mean },
        { label: "best option", value: r.best_ev.mean },
        { label: "heuristic", value: r.best_ev.mean - he.ev_lost.mean },
      ];
      s += `<div class="card"><h3>call_threshold calibration</h3>` +
        `<div class="chartbox">${thresholdChart(r.threshold, refs)}</div>` +
        `<p class="note">Mean value of &ldquo;call best_strength_suit if best_strength ≥ t, ` +
        `else pass&rdquo;, scored with each row&rsquo;s ev_&lt;suit&gt; / ev_pass; ` +
        `band = ± 1 SE. ` +
        (bt ? `Best t = ${bt.t}: ${num(bt.ev)} ± ${num(bt.se)} (calls ${pct(bt.call_frac)}).`
            : "") + ` Neighbouring thresholds share most decisions, so differences ` +
        `between them are much less noisy than the band suggests.</p>` +
        table([
          { label: "t", fmt: c => c.t },
          { label: "mean EV", fmt: c => pm(c.ev, c.se) },
          { label: "calls", fmt: c => pct(c.call_frac) },
          { label: "regret vs best", fmt: c => pm(c.regret, c.regret_se) },
          { label: "n", fmt: c => c.n },
        ], r.threshold, { hl: c => bt && c.t === bt.t }) + `</div>`;
    }

    const bd = r.breakdown[state.ref];
    const refName = state.ref === "best_strength" ? "strongest visible suit" : "best call suit";
    s += `<h2>${isNd ? "Call vs pass" : "Best call value"} by holding</h2>` +
      `<div class="controls"><span class="sub">Features of:</span>` +
      `<div class="tabs" id="reftabs">` +
      [["best_strength", "strongest visible suit"], ["best_call", "best call suit"]]
        .map(([k, l]) => `<button data-ref="${k}" aria-pressed="${state.ref === k}">` +
          `${l}</button>`).join("") + `</div></div>`;
    s += `<div class="grid wide">` +
      `<div class="card"><h3>Visible trumps in ${refName}</h3>` +
      breakdownTable(bd.trumps, "trumps", isNd) + `</div>` +
      `<div class="card"><h3>Bowers in ${refName}</h3>` +
      breakdownTable(bd.bowers, "bowers", isNd) + `</div>` +
      `<div class="card"><h3>Off-suit aces (${refName} as trump)</h3>` +
      breakdownTable(bd.off_aces, "off aces", isNd) + `</div></div>`;
    s += `<p class="note">${isNd ? "Call rate = share of decisions whose best option is a " +
      "call. " : ""}Features count only cards the bidder can see (hand + own face-up). ` +
      `&ldquo;Best call suit&rdquo; is chosen after simulation, so grouping by it is ` +
      `not a rule a player could follow.</p>`;
    return s;
  }

  // Player guides: rules a person can use at the table, fitted on this run's deals.
  function pts(v) { return (v > 0 ? "+" : "") + v; }
  function guideView(g, role, rule) {
    if (!g) return "";
    const sg = g.suit[role];
    let s = `<h2>Player guides</h2><p class="note">&ldquo;Heuristic&rdquo; below is the ` +
      `agent recorded in this run: ${esc(rule)}.</p>`;
    if (role === "non_dealer" && g.call) {
      const c = g.call;
      const terms = c.weights.map(w => `${pts(w.points)} ${esc(w.label)}`).join(", ");
      s += `<div class="card"><h3>Call or pass: point count</h3>` +
        `<div class="guide-rule">In the suit you would call (the strongest visible suit), ` +
        `count ${terms}. <b>Call at ${c.threshold} or more.</b></div>` +
        `<div class="tiles">` +
        tile("gain over the run's heuristic", pm(c.oof_vs_heuristic.mean, c.oof_vs_heuristic.se),
             `points per deal, out of fold, n ${c.oof_vs_heuristic.n}`) +
        tile("call rate", pct(c.oof_call_rate), `heuristic ${pct(c.heuristic_call_rate)}`) +
        `</div>` +
        `<div class="grid" style="margin-top:12px"><div>` +
        table([
          { label: "points", fmt: r => r.points },
          { label: "n", fmt: r => r.n },
          { label: "P(call best)", fmt: r => pct(r.p_call_best) },
          { label: "gain of calling", fmt: r => r.n > 1 ? pm(r.gain.mean, r.gain.se) : "&ndash;" },
          { label: "verdict", fmt: r => esc(r.verdict) },
        ], c.by_total, { hl: r => r.points === c.threshold }) +
        `<p class="note">Verdict: call when calling is best at least 2 times in 3, pass at ` +
        `most 1 in 3, otherwise close; &ldquo;too few&rdquo; below n = 30. Highlighted: the ` +
        `threshold.</p></div><div>` +
        `<h3>Cautious and aggressive</h3>` +
        table([
          { label: "call at", fmt: r => r.t + (r.t < c.threshold ? " (aggressive)" :
              r.t > c.threshold ? " (cautious)" : "") },
          { label: "call rate", fmt: r => pct(r.call_rate) },
          { label: "vs heuristic", fmt: r => pm(r.vs_heuristic.mean, r.vs_heuristic.se) },
        ], c.thresholds, { hl: r => r.t === c.threshold }) +
        `<p class="note">Same weights, threshold moved by one; fitted and scored on all ` +
        `deals (in sample). The out-of-fold gain above is the honest estimate.</p>` +
        `<h3 style="margin-top:12px">Chart: visible trumps &times; bowers</h3>` +
        `<div class="scroll"><table class="chart"><thead><tr><th>trumps</th>` +
        ["none", "left", "right", "both"].map(b => `<th>${b === "none" ? "no bower" :
          b === "both" ? "both" : b + " only"}</th>`).join("") + `</tr></thead><tbody>` +
        c.chart.map(row => `<tr><td>${esc(row.trumps)}</td>` +
          ["none", "left", "right", "both"].map(b => {
            const x = row.cells[b];
            if (!x) return "<td></td>";
            return `<td class="v-${x.verdict === "too few" ? "" : x.verdict}">` +
              `${esc(x.verdict)}<small>${pct(x.p_call_best)} · ${num(x.gain)} · ` +
              `n ${x.n}</small></td>`;
          }).join("") + `</tr>`).join("") +
        `</tbody></table></div>` +
        `<p class="note">Each cell: verdict, P(calling is best), mean gain of calling, n.</p>` +
        `</div></div></div>`;
    }
    if (sg) {
      s += `<div class="card"><h3>Which suit: value of each suit as trump</h3>` +
        `<div class="guide-rule">Add up each suit's points below and pick the highest.</div>` +
        `<div class="grid"><div>` +
        table([
          { label: "in that suit as trump", fmt: w => esc(w.label) },
          { label: "points of EV", fmt: w => (w.points > 0 ? "+" : "") + num(w.points) },
        ], sg.weights) + `</div><div class="tiles">` +
        tile("gain over suit_strength", pm(sg.vs_strength.mean, sg.vs_strength.se),
             `points per deal, out of fold, n ${sg.vs_strength.n}`) +
        tile("picks the solver's best suit", pct(sg.picks_best),
             `suit_strength: ${pct(sg.strength_picks_best)}`) +
        `</div></div>` +
        `<p class="note">Linear model of each suit's EV on its visible features, fitted on ` +
        `all deals. Weights for a Q, 10 or 9 of trump are on top of the trump count. The gain ` +
        `is scored out of fold (5 folds by seed).</p></div>`;
    }
    return s + `<p class="note">Values assume double-dummy play after the bid, and pass ` +
      `values depend on pass_mode; see the bias notes above.</p>`;
  }

  function render() {
    if (!D.runs.length) {
      app.innerHTML = `<p class="empty">No finished bidding studies under ` +
        `${esc(D.results_dir)}. Run <code>uv run cardsim study ...</code>, then ` +
        `<code>uv run cardsim dashboard</code>.</p>` + skippedNote();
      return;
    }
    const run = D.runs[state.run];
    const roles = Object.keys(run.roles);
    if (!roles.includes(state.role)) state.role = roles[0];
    let s = comparison();
    s += `<div class="controls"><label class="sub" for="runsel">Run</label>` +
      `<select id="runsel">` + D.runs.map((r, i) =>
        `<option value="${i}"${i === state.run ? " selected" : ""}>${esc(r.run_id)} · ` +
        `${r.manifest.n_deals} deals &times; ${r.manifest.n_samples} worlds · ` +
        `${esc(r.manifest.pass_mode)}</option>`).join("") + `</select>` +
      `<div class="tabs" id="roletabs">` + roles.map(k =>
        `<button data-role="${k}" aria-pressed="${state.role === k}">` +
        `${ROLE_LABEL[k] || k}</button>`).join("") + `</div></div>`;
    s += metadata(run);
    s += guideView(run.guides, state.role, run.manifest.heuristic_rule);
    s += roleView(run.roles[state.role], state.role, run);
    s += skippedNote();
    app.innerHTML = s;
    document.getElementById("runsel").onchange = e => { state.run = +e.target.value; render(); };
    app.querySelectorAll("#roletabs button").forEach(b =>
      b.onclick = () => { state.role = b.dataset.role; render(); });
    app.querySelectorAll("#reftabs button").forEach(b =>
      b.onclick = () => { state.ref = b.dataset.ref; render(); });
  }
  function skippedNote() {
    if (!D.skipped.length) return "";
    return `<p class="note">Skipped: ` + D.skipped.map(k =>
      `${esc(k.run_id)} (${esc(k.reason)})`).join("; ") + `</p>`;
  }

  app.addEventListener("mousemove", e => {
    const t = e.target.closest("[data-tip]");
    if (t) showTip(e, t.getAttribute("data-tip")); else hideTip();
  });
  app.addEventListener("mouseleave", hideTip);
  addEventListener("scroll", hideTip, { passive: true });
  render();
})();
"""

_JS_FOUR = r"""
  // Four-handed page: sections per seat and round (see analysis/four_handed/dashboard.py).
  const ROLE4 = {
    r1_seat1: ["R1 seat 1", "Round 1, seat 1 (left of the dealer)"],
    r1_seat2: ["R1 seat 2", "Round 1, seat 2 (dealer's partner)"],
    r1_seat3: ["R1 seat 3", "Round 1, seat 3 (right of the dealer)"],
    r1_dealer: ["R1 dealer", "Round 1, dealer"],
    r2_seat1: ["R2 seat 1", "Round 2, seat 1"],
    r2_seat2: ["R2 seat 2", "Round 2, seat 2"],
    r2_seat3: ["R2 seat 3", "Round 2, seat 3"],
    r2_dealer_stuck: ["R2 stuck", "Round 2, stuck dealer (must call)"],
  };
  const rl = (k, i = 0) => (ROLE4[k] || [k, k])[i];
  const H = D.heuristic || {};
  state.role = (D.roles || [])[0];

  function comparison4() {
    if (D.runs.length < 2) return "";
    return h("h2", "", "Compare runs") + `<div class="card">` + table([
      { label: "run", fmt: r => esc(r.run_id) },
      { label: "role", fmt: r => esc(rl(r.role)) },
      { label: "deals", fmt: r => r.n_deals },
      { label: "worlds", fmt: r => `${r.n_samples} ${esc(r.worlds)}` },
      { label: "call rate", fmt: r => pmPct(r.call_rate, r.call_rate_se) },
      { label: "best count t", fmt: r => r.best_t == null ? "&ndash;" :
          `${r.best_t} (${pm(r.best_t_ev, r.best_t_se)})` },
    ], D.comparison, { hl: r => r.run_id === D.runs[state.run].run_id }) + `</div>`;
  }

  function metadata4(run) {
    const m = run.manifest;
    const rows = [
      ["run_id", m.run_id], ...(m.pooled_from ? [["pooled from", m.pooled_from.join(", ")]] : []),
      ["created_at", m.created_at], ["deals", m.n_deals],
      ["worlds per decision", `${m.n_samples} (${m.worlds})`],
      ["pass_mode", m.pass_mode], ["seed", m.seed], ["records", m.n_records],
      ["heuristic", m.heuristic_rule],
      ["git", (m.git_sha || "unknown") + (m.git_dirty ? " (dirty)" : "")],
      ["cardsim / schema", `${m.cardsim_version} / ${m.schema_version}`],
      ["elapsed", m.elapsed_seconds == null ? "&ndash;" :
        `${m.elapsed_seconds}s on ${m.workers} worker(s)`],
      ["config", m.config_path || "standard rules"],
    ];
    return `<div class="card"><h3>Run metadata</h3><dl class="meta">` +
      rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("") + `</dl>` +
      `<h3 style="margin-top:12px">Bias notes</h3><ul class="notes">` +
      (m.notes || []).map(n => `<li>${esc(n)}</li>`).join("") + `</ul></div>`;
  }

  function seatTable(run) {
    const rows = D.roles.filter(k => run.roles[k]).map(k => ({ role: k, ...run.roles[k] }));
    const bars = rows.map(r => ({ option: rl(r.role), frac: r.all.call_rate.rate,
      se: r.all.call_rate.se, count: r.n }));
    return h("h2", "", "Call rates by seat and round") +
      `<div class="grid wide"><div class="card"><h3>Solver's best bid is a call</h3>` +
      barChart(bars) + `<p class="note">Share of decisions whose highest-EV bid is not a ` +
      `pass (alone included); bars show ± 1 SE. Every role is evaluated on every deal ` +
      `(earlier seats forced to pass).</p></div><div class="card">` + table([
        { label: "role", fmt: r => esc(rl(r.role)) },
        { label: "n", fmt: r => r.n },
        { label: "call rate", fmt: r => pmPct(r.all.call_rate.rate, r.all.call_rate.se) },
        { label: "alone", fmt: r => pct(r.all.alone_rate.rate) },
        { label: "heuristic calls", fmt: r => pct(r.all.heuristic_call_rate.rate) },
        { label: "heuristic = best", fmt: r => pct(r.all.heuristic_agree.rate) },
        { label: "heuristic EV lost", fmt: r => pm(r.all.heuristic_ev_lost.mean,
            r.all.heuristic_ev_lost.se) },
        { label: "reached", title: "rows a table of heuristic bots reaches",
          fmt: r => r.n_reached },
        { label: "call rate (reached)", fmt: r => r.reached ?
            pmPct(r.reached.call_rate.rate, r.reached.call_rate.se) : "&ndash;" },
      ], rows, { hl: r => r.role === state.role }) +
      `<p class="note">EV is the bidder's side's net points per hand. Heuristic: ` +
      `${esc(run.manifest.heuristic_rule)}.</p></div></div>`;
  }

  function verdictCell(v) {
    const cls = v === "bid" ? "v-call" : v === "pass" ? "v-pass" : v === "close" ? "v-close" : "";
    return `<span class="${cls}" style="padding:1px 6px;border-radius:4px">${esc(v)}</span>`;
  }

  function thresholdView(r, role) {
    const th = r.threshold;
    if (!th.curve.length) return `<div class="card"><h3>Bid threshold</h3><p class="note">` +
      `The stuck dealer must call, so there is no threshold.</p></div>`;
    const r1 = role.startsWith("r1");
    const verb = r1 ? "order up" : "call the count's best suit";
    const hv = th.curve.find(c => c.t === th.heuristic_t);
    const refs = [
      { label: "always pass", value: r.all.pass_ev && r.all.pass_ev.mean },
      { label: "best option", value: r.all.best_ev.mean },
      { label: `heuristic (${th.heuristic_t})`, value: hv && hv.ev },
    ];
    const b = th.best;
    return `<div class="card"><h3>${r1 ? "Order-up" : "Call"} threshold against the ` +
      `point count</h3>` +
      `<div class="chartbox">${thresholdChart(th.curve, refs,
        `count t (${verb} if bid_count ≥ t, else pass)`)}</div>` +
      `<p class="note">Mean value of &ldquo;${verb} when bid_count ≥ t, else pass&rdquo; ` +
      `(no lone bids), scored with each row's EVs; band = ± 1 SE. ` +
      (b ? `Best t = ${b.t}: ${num(b.ev)} ± ${num(b.se)}, ${pm(b.vs_heuristic,
        b.vs_heuristic_se)} per decision over the heuristic's ${th.heuristic_t} (paired). ` : "") +
      `Neighbouring thresholds share most rows, so their differences are less noisy than ` +
      `the band.</p><div class="grid" style="margin-top:10px"><div>` + table([
        { label: "count", fmt: c => c.count },
        { label: "n", fmt: c => c.n },
        { label: "gain of bidding", fmt: c => c.n > 1 ? pm(c.gain, c.gain_se) : "&ndash;" },
        { label: "P(bid best)", fmt: c => pct(c.p_bid_best) },
        { label: "verdict", fmt: c => verdictCell(c.verdict) },
      ], th.by_count, { hl: c => c.count === th.heuristic_t }) +
      `<p class="note">Gain = EV(${verb}) &minus; EV(pass). Verdict: bid when bidding beats ` +
      `passing at least 2 times in 3, pass at most 1 in 3, else close; too few below ` +
      `n = 30. Highlighted: the heuristic's threshold.</p></div><div>` + table([
        { label: "t", fmt: c => c.t },
        { label: "mean EV", fmt: c => pm(c.ev, c.se) },
        { label: "bids", fmt: c => pct(c.call_frac) },
        { label: "vs heuristic", fmt: c => pm(c.vs_heuristic, c.vs_heuristic_se) },
      ], th.curve, { hl: c => b && c.t === b.t }) + `</div></div></div>`;
  }

  function aloneView(r) {
    const a = r.alone;
    if (!a.by_count.length) return "";
    let s = `<div class="card"><h3>Going alone</h3>`;
    if (a.curve.length) {
      const hv = a.curve.find(c => c.t === a.heuristic_t);
      s += `<div class="chartbox">${thresholdChart(a.curve, [
          { label: `heuristic (${a.heuristic_t})`, value: hv && hv.ev }],
          "count t (go alone if bid_count ≥ t, holding the right bower)")}</div>` +
        `<p class="note">Hands that bid (count at the heuristic's bid threshold, or the ` +
        `stuck dealer) and hold the right bower: mean value of going alone at count ≥ t, ` +
        `else bidding with the partner. ` + (a.best ? `Best t = ${a.best.t}: ` +
        `${pm(a.best.vs_heuristic, a.best.vs_heuristic_se)} over the heuristic's ` +
        `${a.heuristic_t} (paired, n ${a.best.n}).` : "") + `</p>`;
    }
    const rows = a.by_count.filter(c => c.n >= 5 && c.count >= 11);
    s += table([
      { label: "count", fmt: c => c.count },
      { label: "right bower", fmt: c => c.right ? "yes" : "no" },
      { label: "n", fmt: c => c.n },
      { label: "gain of alone", fmt: c => c.n > 1 ? pm(c.gain, c.gain_se) : "&ndash;" },
      { label: "P(alone better)", fmt: c => pct(c.p_alone_better) },
    ], rows, { hl: c => c.count >= a.heuristic_t && c.right }) +
      `<p class="note">Gain = EV(alone) &minus; EV(the same bid with the partner), over ` +
      `every row of the role with count 11 or more (cells under n = 5 hidden). ` +
      `Highlighted: where the heuristic goes alone.</p></div>`;
    return s;
  }

  function samplingView(r, run) {
    const A = r.all, R = r.reached, tr = r.threshold_reached;
    const worlds = {};
    D.runs.forEach(x => { const w = x.manifest.worlds || "uniform";
      (worlds[w] = worlds[w] || []).push(x.run_id); });
    const pair = (label, f) => ({ label, a: f(A), b: R ? f(R) : "&ndash;" });
    const rows = [
      pair("decisions", x => x.n),
      pair("solver call rate", x => pmPct(x.call_rate.rate, x.call_rate.se)),
      pair("heuristic call rate", x => pct(x.heuristic_call_rate.rate)),
      pair("mean best EV", x => pm(x.best_ev.mean, x.best_ev.se)),
      pair("pass EV", x => x.pass_ev ? pm(x.pass_ev.mean, x.pass_ev.se) : "&ndash;"),
      pair("heuristic EV lost", x => pm(x.heuristic_ev_lost.mean, x.heuristic_ev_lost.se)),
      { label: "best count t", a: r.threshold.best ? r.threshold.best.t : "&ndash;",
        b: tr && tr.best ? tr.best.t : "&ndash;" },
    ];
    return h("h2", "", "Sampling: all positions vs positions reached") +
      `<div class="grid wide"><div class="card">` + table([
        { label: "", fmt: x => x.label },
        { label: "all positions", fmt: x => x.a },
        { label: "reached by heuristic bots", fmt: x => x.b },
      ], rows) + `<p class="note">All positions: earlier seats are forced to pass, so ` +
      `the bidder's hand is random. Reached: only deals where every earlier seat's ` +
      `heuristic bid is a pass, as at a table of bots. Worlds are uniform in both: the ` +
      `other hands are not conditioned on the passes.</p></div>` +
      `<div class="card"><h3>World sampling</h3>` + table([
        { label: "worlds", fmt: x => esc(x[0]) },
        { label: "runs", fmt: x => esc(x[1].join(", ")) },
      ], Object.entries(worlds)) +
      `<p class="note">Uniform worlds ignore what the other seats' passes and bids say ` +
      `about their hands. Card play with worlds weighted by the CFR bidding policy ` +
      `(method M3) is compared in the <a href="#methods">Methods</a> section; bid studies ` +
      `with weighted worlds would be listed here once runs with <code>worlds</code> other ` +
      `than uniform exist.</p></div></div>`;
  }


  // ---- Methods (PR5): tournaments of M0-M3 and CFR bidding runs.
  const MT = (D.methods || {}).tournaments || [], MC = (D.methods || {}).cfr || [];
  state.trun = 0; state.crun = 0; state.crole = "r1_dealer";
  const METHOD_NOTE = {
    "M0": "heuristic: point-count bids, rule play", "M1": "heuristic bids, PIMC play",
    "M1-pilot": "the bidding pilot's thresholds, PIMC play",
    "M2": "CFR bids, PIMC play", "M3": "CFR bids, PIMC play with bid-weighted worlds",
  };
  const POS = "rgba(47,133,90,", NEG = "rgba(197,48,48,";

  function diffBars(items) {
    const W = 560, rowH = 30, L = 92, R = 150, H = items.length * rowH + 26;
    const ext = Math.max(...items.map(d => Math.abs(d.mean) + (d.se || 0)), 0.02);
    const x = v => L + (W - L - R) * (v + ext) / (2 * ext);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Points per deal">`;
    s += `<line class="axis" x1="${x(0)}" x2="${x(0)}" y1="2" y2="${H - 22}"/>` +
      `<text x="${x(0)}" y="${H - 6}" text-anchor="middle">0</text>` +
      `<text x="${x(-ext)}" y="${H - 6}">${num(-ext, 2)}</text>` +
      `<text x="${x(ext)}" y="${H - 6}" text-anchor="end">+${num(ext, 2)}</text>`;
    items.forEach((d, i) => {
      const y = 4 + i * rowH, cy = y + rowH / 2, a = x(Math.min(d.mean, 0)),
        b = x(Math.max(d.mean, 0));
      s += `<text x="${L - 8}" y="${cy + 4}" text-anchor="end">${esc(d.label)}</text>` +
        `<rect x="${a}" y="${cy - 8}" width="${Math.max(b - a, 1)}" height="16" rx="3" ` +
        `fill="var(--series-1)"/>`;
      if (d.se) s += `<line x1="${x(d.mean - d.se)}" x2="${x(d.mean + d.se)}" y1="${cy}" ` +
        `y2="${cy}" stroke="var(--text)" stroke-width="1.5"/>`;
      s += `<text x="${W - R + 8}" y="${cy + 4}">${d.mean >= 0 ? "+" : ""}${num(d.mean)} ` +
        `± ${num(d.se)}</text>` +
        `<rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent" data-tip="` +
        esc(`<b>${d.label}</b><br>${d.tip || ""}`) + `"/>`;
    });
    return s + "</svg>";
  }

  function lineChart(series, o) {
    const W = 620, H = 280, L = 52, R = 120, T = 12, B = 38;
    const pts = series.flatMap(sr => sr.points).filter(p => p.y != null && p.x != null);
    if (!pts.length) return '<p class="note">No data.</p>';
    const fx = o.logx ? (v => Math.log10(Math.max(v, 1))) : (v => v);
    const xs = pts.map(p => fx(p.x)), x0 = Math.min(...xs), x1 = Math.max(...xs);
    let lo = o.ylo ?? Math.min(...pts.map(p => p.y)), hi = o.yhi ?? Math.max(...pts.map(p => p.y));
    if (o.ylo == null) { const pad = (hi - lo) * 0.08 || 0.05; lo -= pad; hi += pad; }
    const x = v => L + (W - L - R) * (fx(v) - x0) / ((x1 - x0) || 1);
    const y = v => T + (H - T - B) * (hi - v) / ((hi - lo) || 1);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(o.ylabel)}">`;
    const step = niceStep((hi - lo) / 5);
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
      s += `<line class="gridl" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>` +
        `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${(o.yfmt || num)(v)}</text>`;
    }
    if (lo < 0 && hi > 0) s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${y(0)}" ` +
      `y2="${y(0)}"/>`;
    const ticks = o.logx ? Array.from({ length: Math.floor(x1) - Math.ceil(x0) + 1 },
      (_, i) => Math.pow(10, Math.ceil(x0) + i)) : [...new Set(pts.map(p => p.x))];
    ticks.forEach(t => s += `<text x="${x(t)}" y="${H - B + 16}" text-anchor="middle">` +
      `${o.logx ? (t >= 1e6 ? t / 1e6 + "M" : t >= 1e3 ? t / 1e3 + "k" : t) : t}</text>`);
    s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>` +
      `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${esc(o.xlabel)}</text>` +
      `<text x="12" y="${(T + H - B) / 2}" text-anchor="middle" ` +
      `transform="rotate(-90 12 ${(T + H - B) / 2})">${esc(o.ylabel)}</text>`;
    const used = [];
    series.forEach(sr => {
      const p = sr.points.filter(q => q.y != null && q.x != null);
      if (!p.length) return;
      s += `<polyline points="${p.map(q => `${x(q.x)},${y(q.y)}`).join(" ")}" fill="none" ` +
        `stroke="${sr.color}" stroke-width="2"${sr.dash ? ' stroke-dasharray="5 4"' : ""}/>`;
      p.forEach(q => s += `<circle cx="${x(q.x)}" cy="${y(q.y)}" r="3" fill="${sr.color}" ` +
        `data-tip="${esc(`<b>${sr.label}</b><br>${o.xlabel}: ${q.x}<br>` +
        `${(o.yfmt || num)(q.y)}${q.n != null ? ` (n ${q.n})` : ""}`)}"/>`);
      let ly = y(p[p.length - 1].y) + 4;
      while (used.some(u => Math.abs(u - ly) < 13)) ly += 13;
      used.push(ly);
      s += `<text x="${W - R + 6}" y="${ly}" fill="${sr.color}">${esc(sr.label)}</text>`;
    });
    return s + "</svg>";
  }

  function heatmap(cp) {
    const ms = cp.methods, n = ms.length, C = 92, L = 92, T = 26;
    const W = L + n * C + 4, H = T + n * 44 + 4;
    const cell = (a, b) => cp.cells.find(c => (c.x === a && c.y === b) || (c.x === b && c.y === a));
    const ext = Math.max(...cp.cells.map(c => Math.abs(c.mean)), 0.02);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W * 1.3}px" ` +
      `role="img" aria-label="Cross-play matrix">`;
    ms.forEach((m, j) => s += `<text x="${L + j * C + C / 2}" y="16" text-anchor="middle">` +
      `${esc(m)}</text>`);
    ms.forEach((a, i) => {
      s += `<text x="${L - 8}" y="${T + i * 44 + 26}" text-anchor="end">${esc(a)}</text>`;
      ms.forEach((b, j) => {
        const c = cell(a, b); if (!c) return;
        const al = Math.min(Math.abs(c.mean) / ext, 1) * 0.55 + 0.05;
        const fill = (c.mean >= 0 ? POS : NEG) + al.toFixed(2) + ")";
        const tipText = `<b>${a} + ${b}</b> vs ${cp.reference} ${cp.reference}<br>` +
          `${num(c.mean)} ± ${num(c.se)} points per deal` +
          (c.partner_effect != null ? `<br>partner effect ${num(c.partner_effect)}` : "") +
          (c.match_win != null ? `<br>match win ${pct(c.match_win)}` : "");
        s += `<rect x="${L + j * C + 2}" y="${T + i * 44 + 2}" width="${C - 4}" height="40" ` +
          `rx="4" fill="${fill}" ${a === b ? 'stroke="var(--text-2)" stroke-width="1"' : ""} ` +
          `data-tip="${esc(tipText)}"/>` +
          `<text x="${L + j * C + C / 2}" y="${T + i * 44 + 20}" text-anchor="middle">` +
          `${c.mean >= 0 ? "+" : ""}${num(c.mean)}</text>` +
          `<text x="${L + j * C + C / 2}" y="${T + i * 44 + 35}" text-anchor="middle" ` +
          `class="se" style="font-size:11px">± ${num(c.se)}</text>`;
      });
    });
    return s + "</svg>";
  }

  function tournamentView() {
    if (!MT.length) return `<div class="card"><p class="note">No tournament runs yet: ` +
      `<code>uv run python scripts/four_handed/methods.py tournament ...</code></p></div>`;
    if (state.trun >= MT.length) state.trun = 0;
    const t = MT[state.trun], m = t.manifest, cp = t.crossplay;
    const diag = cp.methods.map(x => cp.cells.find(c => c.x === x && c.y === x)).filter(Boolean)
      .sort((a, b) => b.mean - a.mean);
    const heads = t.matches.filter(x => x.group !== "crossplay");
    let s = `<div class="controls"><label class="sub" for="trunsel">Tournament</label>` +
      `<select id="trunsel">` + MT.map((x, i) => `<option value="${i}"` +
      `${i === state.trun ? " selected" : ""}>${esc(x.run_id)} · ${x.manifest.n_pairs} pairs` +
      `</option>`).join("") + `</select></div>`;
    s += `<div class="tiles">` + tile("deal pairs per match", m.n_pairs, `seeds from ${m.seed}`) +
      tile("PIMC worlds", m.n_worlds ?? "&ndash;", "per card decision") +
      tile("matches", t.matches.length, `${cp.cells.length} cross-play cells`) +
      tile("elapsed", m.elapsed_seconds == null ? "&ndash;" : `${Math.round(m.elapsed_seconds)}s`,
        `${m.workers} workers · ${esc((m.git_sha || "?").slice(0, 7))}` +
        `${m.git_dirty ? " (dirty)" : ""}`) + `</div>`;
    if (cp.cells.length) s += `<div class="grid wide" style="margin-top:14px"><div class="card">` +
      `<h3>Points per deal against ${esc(cp.reference)}</h3>` +
      diffBars(diag.map(c => ({ label: c.x, mean: c.mean, se: c.se,
        tip: `${esc(METHOD_NOTE[c.x] || "")}<br>match win ${pct(c.match_win)}` }))) +
      `<p class="note">Each method partnered with itself against two ${esc(cp.reference)} ` +
      `bots, on the same duplicate deals (each deal played twice with the teams swapped). ` +
      `Bars show ± 1 paired SE. ${esc(cp.reference)} against itself is exactly 0.</p></div>` +
      `<div class="card"><h3>Cross-play: unfamiliar partners</h3>` + heatmap(cp) +
      `<p class="note">Row method partnered with column method, against two ` +
      `${esc(cp.reference)} bots (points per deal ± paired SE). The diagonal is the ` +
      `ranking on the left; off the diagonal, a partner effect (hover) well below 0 means ` +
      `the two methods' bids or play do not mix.</p></div></div>`;
    if (heads.length) s += `<div class="card" style="margin-top:14px"><h3>Head to head</h3>` +
      table([
        { label: "match", fmt: r => esc(r.label) },
        { label: "pairs", fmt: r => r.n_pairs },
        { label: "points per deal", fmt: r => pm(r.ppd.mean, r.ppd.se) },
        { label: "with control variate", fmt: r => r.ppd_cv.mean == null ? "&ndash;" :
            pm(r.ppd_cv.mean, r.ppd_cv.se) },
        { label: "single game (no duplicate)", title: "game 1 of each pair only",
          fmt: r => pm(r.single.mean, r.single.se) },
        { label: "single + control variate", fmt: r => r.single.cv.mean == null ?
            "&ndash;" : pm(r.single.cv.mean, r.single.cv.se) },
        { label: "match win", fmt: r => pct(r.match_win) },
        { label: "A makes trump", fmt: r => pct(r.make_rate) },
        { label: "A alone", fmt: r => pct(r.alone_rate) },
      ], heads) + `<p class="note">Team A's net points per deal over team B. A bot ` +
      `against itself should give 0 within its SE. The single-game columns use only the ` +
      `first game of each pair, to show what duplicate deals save; the control variate is ` +
      `the deal's double-dummy value under heuristic bids. Match win: the chance to win a ` +
      `match to 10 implied by the hand results, assuming independent hands.</p></div>`;
    s += `<div class="card" style="margin-top:14px"><h3>All matches</h3>` + table([
      { label: "match", fmt: r => esc(r.label) },
      { label: "pairs", fmt: r => r.n_pairs },
      { label: "points per deal", fmt: r => pm(r.ppd.mean, r.ppd.se) },
      { label: "match win", fmt: r => pct(r.match_win) },
      { label: "A makes trump", fmt: r => pct(r.make_rate) },
      { label: "A alone", fmt: r => pct(r.alone_rate) },
    ], t.matches) + `<ul class="notes">` + (m.notes || []).map(n => `<li>${esc(n)}</li>`)
      .join("") + `</ul></div>`;
    return s;
  }

  function cfrView() {
    if (!MC.length) return `<div class="card"><p class="note">No CFR bidding runs yet: ` +
      `<code>uv run python scripts/four_handed/methods.py train ...</code></p></div>`;
    if (state.crun >= MC.length) state.crun = 0;
    const c = MC[state.crun], m = c.manifest, last = c.curve[c.curve.length - 1] || {};
    const roles = Object.keys(c.calls);
    if (!roles.includes(state.crole)) state.crole = roles[0];
    const r = c.calls[state.crole];
    let s = `<div class="controls"><label class="sub" for="crunsel">CFR run</label>` +
      `<select id="crunsel">` + MC.map((x, i) => `<option value="${i}"` +
      `${i === state.crun ? " selected" : ""}>${esc(x.run_id)} · ${x.manifest.n_deals} deals` +
      `</option>`).join("") + `</select></div>`;
    s += `<div class="tiles">` + tile("training deals", m.n_deals, `${esc(m.weighting)} CFR`) +
      tile("infosets", m.infosets, esc(m.abstraction)) +
      tile("probe gain (fit)", num(last.gain_fit, 4), "upper bound, points per deal") +
      tile("probe gain (held out)", num(last.gain_held_out, 4), "lower bound") +
      tile("elapsed", m.elapsed_seconds == null ? "&ndash;" : `${Math.round(m.elapsed_seconds)}s`,
        `${m.workers} workers`) + `</div>`;
    const pts = k => c.curve.filter(p => p.iterations > 0).map(p => ({ x: p.iterations, y: p[k] }));
    s += `<div class="grid wide" style="margin-top:14px"><div class="card">` +
      `<h3>Exploitability probe during training</h3>` + lineChart([
        { label: "fit deals", color: "var(--series-1)", points: pts("gain_fit") },
        { label: "held-out deals", color: "var(--ref)", dash: true, points: pts("gain_held_out") },
      ], { logx: true, xlabel: "training deals", ylabel: "best-response gain per deal" }) +
      `<p class="note">Gain of a single-seat best response over the abstraction (the other ` +
      `three seats fixed to the average strategy), averaged over the four positions. On ` +
      `the deals it is fitted to it is biased up; on held-out deals it is a lower bound. ` +
      `Before training (uniform bids) the gain is ${num((c.curve[0] || {}).gain_fit, 2)}.` +
      `</p></div><div class="card"><h3>Call rates: CFR against the point count</h3>` + table([
        { label: "role", fmt: x => esc(rl(x.role)) },
        { label: "CFR calls", fmt: x => pct(x.call) },
        { label: "CFR alone", fmt: x => pct(x.alone) },
        { label: "heuristic calls", fmt: x => pct(x.heuristic_call) },
      ], roles.map(k => ({ role: k, ...c.calls[k] })), { hl: x => x.role === state.crole }) +
      `<p class="note">Every role on ${r.n} held-out deals, earlier seats forced to pass ` +
      `(as in the bidding study). Heuristic: order up at ${H.order}, call at ${H.call}.` +
      `</p></div></div>`;
    const by = r.by_count.filter(b => b.n >= 30);
    const t = r.heuristic_t;
    s += `<div class="card" style="margin-top:14px"><h3>Call probability by point count</h3>` +
      `<div class="controls"><div class="tabs" id="croletabs">` + roles.map(k =>
        `<button data-crole="${k}" aria-pressed="${state.crole === k}">${esc(rl(k))}</button>`)
        .join("") + `</div></div>` + lineChart([
        { label: "CFR call", color: "var(--series-1)",
          points: by.map(b => ({ x: b.count, y: b.call, n: b.n })) },
        { label: "CFR alone", color: "var(--text-2)",
          points: by.map(b => ({ x: b.count, y: b.alone, n: b.n })) },
        ...(t == null ? [] : [{ label: `heuristic (${t})`, color: "var(--ref)", dash: true,
          points: by.map(b => ({ x: b.count, y: b.count >= t ? 1 : 0 })) }]),
      ], { xlabel: "bid_count", ylabel: "probability", ylo: 0, yhi: 1, yfmt: v => pct(v, 0) }) +
      `<p class="note">${esc(rl(state.crole, 1))}: the CFR policy's probability of bidding ` +
      `(alone included) at each point count, counts with n ≥ 30. A threshold rule is a step ` +
      `from 0 to 1; the bidding pilot's best thresholds are in the threshold section above.` +
      `</p></div>`;
    return s;
  }

  function methodsView() {
    return h("h2", 'id="methods"', "Methods: M0&ndash;M3") +
      `<p class="sub">` + ["M0", "M1", "M2", "M3"].map(k => `<b>${k}</b> ${METHOD_NOTE[k]}`)
        .join(" · ") + `</p>` + tournamentView() + h("h2", "", "CFR bidding (M2)") + cfrView();
  }

  function bindMethods() {
    const ts = document.getElementById("trunsel");
    if (ts) ts.onchange = e => { state.trun = +e.target.value; render(); };
    const cs = document.getElementById("crunsel");
    if (cs) cs.onchange = e => { state.crun = +e.target.value; render(); };
    app.querySelectorAll("#croletabs button").forEach(b =>
      b.onclick = () => { state.crole = b.dataset.crole; render(); });
  }
  function render() {
    if (!D.runs.length) {
      app.innerHTML = `<p class="empty">No finished four-handed bidding studies under ` +
        `${esc(D.results_dir)}. Run <code>uv run cardsim study --config ` +
        `configs/four_handed_euchre.toml ...</code>, then <code>uv run cardsim dashboard ` +
        `--variant four_handed</code>.</p>` + methodsView() + skipped4();
      bindMethods();
      return;
    }
    const run = D.runs[state.run];
    const roles = D.roles.filter(k => run.roles[k]);
    if (!roles.includes(state.role)) state.role = roles[0];
    const r = run.roles[state.role];
    let s = comparison4();
    s += `<div class="controls"><label class="sub" for="runsel">Run</label>` +
      `<select id="runsel">` + D.runs.map((x, i) =>
        `<option value="${i}"${i === state.run ? " selected" : ""}>${esc(x.run_id)} · ` +
        `${x.manifest.n_deals} deals &times; ${x.manifest.n_samples} worlds</option>`).join("") +
      `</select></div>`;
    s += metadata4(run);
    s += seatTable(run);
    s += `<h2>By seat and round</h2><div class="controls"><div class="tabs" id="roletabs">` +
      roles.map(k => `<button data-role="${k}" aria-pressed="${state.role === k}" ` +
        `title="${esc(rl(k, 1))}">${esc(rl(k))}</button>`).join("") + `</div></div>`;
    s += `<p class="sub">${esc(rl(state.role, 1))}</p><div class="tiles">` +
      tile("decisions", r.n, `${r.n_reached} reached`) +
      tile("best bid is a call", pct(r.all.call_rate.rate), `± ${pct(r.all.call_rate.se)}`) +
      tile("best bid is alone", pct(r.all.alone_rate.rate), `± ${pct(r.all.alone_rate.se)}`) +
      tile("mean EV of best bid", num(r.all.best_ev.mean), `± ${num(r.all.best_ev.se)}`) +
      (r.all.pass_ev ? tile("pass EV", num(r.all.pass_ev.mean), `± ${num(r.all.pass_ev.se)}`)
        : "") +
      tile("heuristic EV lost", num(r.all.heuristic_ev_lost.mean),
           `± ${num(r.all.heuristic_ev_lost.se)}`) +
      (state.role.startsWith("r2") ? tile("best call in the count's suit",
        pct(r.bid_suit_best.rate), `± ${pct(r.bid_suit_best.se)}`) : "") + `</div>`;
    s += `<div class="grid" style="margin-top:14px"><div class="card"><h3>Best bid</h3>` +
      barChart(r.best_kind) + `<p class="note">Call = a partnered bid (order up or a ` +
      `named suit).</p></div></div>`;
    s += thresholdView(r, state.role);
    s += aloneView(r);
    s += samplingView(r, run);
    s += methodsView();
    s += skipped4();
    app.innerHTML = s;
    bindMethods();
    document.getElementById("runsel").onchange = e => { state.run = +e.target.value; render(); };
    app.querySelectorAll("#roletabs button").forEach(b =>
      b.onclick = () => { state.role = b.dataset.role; render(); });
  }
  function skipped4() {
    if (!D.skipped.length) return "";
    return `<p class="note">Skipped: ` + D.skipped.map(k =>
      `${esc(k.run_id)} (${esc(k.reason)})`).join("; ") + `</p>`;
  }

  app.addEventListener("mousemove", e => {
    const t = e.target.closest("[data-tip]");
    if (t) showTip(e, t.getAttribute("data-tip")); else hideTip();
  });
  app.addEventListener("mouseleave", hideTip);
  addEventListener("scroll", hideTip, { passive: true });
  render();
})();
"""
"""str: The four-handed page's sections (after :data:`_JS_HEAD`)."""

_JS = _JS_HEAD + _JS_TWO
"""str: The two-handed page's script."""
