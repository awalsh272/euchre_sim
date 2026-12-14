"""Statistical profile of a dataset version, and drift checks between two versions.

``data check`` checks rows one at a time. :func:`profile_dataset` summarises a whole
version (``profile.json``, beside ``card.json``), and :func:`compare_profiles` fails a
version whose summary drifts from another's by more than :data:`TOLERANCES`.

What a profile holds (``docs/datasets.md`` has the field list):

* ``deals``: deals per split and their shares (the split rule gives 90/5/5);
* ``groups``: decisions grouped by ``play``, and bids by ``bid/<pass_mode>`` (bid
  labels are new in v2 and depend on the dealer model, so each ``pass_mode`` is its
  own group). Per group: rows, unforced and labelled counts, labels per deal, the
  ``value`` and ``ev_lost`` distributions (min, max, mean, quantiles), the grade mix,
  ``ev_lost`` per policy, and the exhaustive share;
* ``gate``: per group, how often the label's best move is the reference's best
  (``agreement``), and the reference regret of the label's best move.

Everything is streamed a batch at a time; quantiles come from fixed histograms (bins
of :data:`BIN` points), so memory does not grow with the rows. Only the gate's
decisions (at most a few thousand) are kept.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from cardsim.data import schemas as S

__all__ = [
    "MIN_N",
    "PROFILE_VERSION",
    "TOLERANCES",
    "compare_profiles",
    "load_profile",
    "profile_dataset",
    "summary",
]

PROFILE_VERSION = "1"
"""str: Layout of ``profile.json``; profiles of another version are not compared."""

BIN = 1e-3
"""float: Histogram bin width (points); quantiles are exact to half of it."""

_LO, _HI = -4.0, 4.0  # covers value and ev_lost for both variants (EV bound 2 or 4)
_EDGES = round((_HI - _LO) / BIN)
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
"""tuple of float: Quantiles reported for ``value`` and ``ev_lost``."""

TOLERANCES: dict[str, float] = {
    "split_share": 0.01,
    "labels_per_deal_rel": 0.10,
    "value_mean": 0.05,
    "value_quantile": 0.10,
    "ev_lost_mean": 0.01,
    "ev_lost_policy_mean": 0.02,
    "grade_share": 0.03,
    "exhaustive_share": 0.05,
    "gate_agreement": 0.05,
    "gate_regret_mean": 0.005,
}
"""dict: Largest allowed difference between two versions' profiles (absolute, in
points or shares; ``labels_per_deal_rel`` is relative). Chosen against the pilot's
numbers: at v1's size (about 55k deals, 1M plays, a 2,000-decision gate) each
statistic's sampling error is several times smaller, so a breach means the labels or
the play changed, not noise. ``value_quantile`` applies to
p05, p50 and p95."""

MIN_N = 200
"""int: A statistic is compared only when both versions have at least this many rows
behind it (fewer is noted, not failed)."""

_COLUMNS = ("split", "kind", "forced", "value", "ev_lost", "grade", "policy", "world_mode",
            "pass_mode", "decision_id", "pimc_action", "legal")  # fmt: skip


class _Dist:
    """Streaming distribution: count, sum, min, max and a fixed histogram."""

    def __init__(self) -> None:
        self.n, self.sum = 0, 0.0
        self.min, self.max = math.inf, -math.inf
        self.hist = np.zeros(_EDGES, dtype=np.int64)

    def add(self, xs: np.ndarray) -> None:
        if not len(xs):
            return
        self.n += len(xs)
        self.sum += float(xs.sum())
        self.min, self.max = min(self.min, float(xs.min())), max(self.max, float(xs.max()))
        idx = np.clip(((xs - _LO) / BIN).astype(np.int64), 0, _EDGES - 1)
        self.hist += np.bincount(idx, minlength=_EDGES)

    def quantile(self, q: float) -> float:
        k = int(np.searchsorted(np.cumsum(self.hist), q * self.n, side="left"))
        return _LO + (min(k, _EDGES - 1) + 0.5) * BIN

    def summary(self) -> dict[str, Any]:
        if not self.n:
            return {"n": 0}
        return {"n": self.n, "min": _r(self.min), "max": _r(self.max),
                "mean": _r(self.sum / self.n),
                **{f"p{round(q * 100):02d}": _r(self.quantile(q)) for q in QUANTILES}}  # fmt: skip


def _r(x: float) -> float:
    return round(float(x), 6)


def _group(kind: str, pass_mode: str | None) -> str:
    return kind if kind != "bid" else f"bid/{pass_mode or 'none'}"


def _files(folder: Path, table: str) -> list[Path]:
    return sorted((folder / table).rglob("*.parquet")) if (folder / table).is_dir() else []


def profile_dataset(folder: str | Path, gate: list[str] | None = None) -> dict[str, Any]:
    """Profile a dataset version's tables, streaming.

    Parameters
    ----------
    folder : str or Path
        The version folder (its ``deals``, ``decisions`` and ``reference`` folders).
    gate : list of str, optional
        The gate's decision ids; read from ``card.json`` when not given.

    Returns
    -------
    dict
        The profile (module docstring), JSON-ready and deterministic for the same files.
    """
    folder = Path(folder)
    if gate is None:
        card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        gate = card.get("gate") or []
    gate_ids = set(gate)
    deals: Counter[str] = Counter()
    for path in _files(folder, "deals"):
        for batch in pq.ParquetFile(path).iter_batches(columns=["split"], batch_size=65536):
            deals.update(str(s) for s in batch.column("split").to_pylist())
    rows: Counter[str] = Counter()
    unforced: Counter[str] = Counter()
    labelled: Counter[str] = Counter()
    exhaustive: Counter[str] = Counter()
    grades: dict[str, Counter[str]] = defaultdict(Counter)
    value: dict[str, _Dist] = defaultdict(_Dist)
    lost: dict[str, _Dist] = defaultdict(_Dist)
    by_policy: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0.0])
    )
    in_gate: dict[str, tuple[str, list[int], int]] = {}  # id -> (group, legal, pimc_action)
    for path in _files(folder, "decisions"):
        pf = pq.ParquetFile(path)
        cols = [c for c in _COLUMNS if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(columns=cols, batch_size=65536):
            b = batch.to_pydict()
            modes = b.get("pass_mode") or [None] * batch.num_rows
            vals: dict[str, list[float]] = defaultdict(list)
            losts: dict[str, list[float]] = defaultdict(list)
            for i in range(batch.num_rows):
                g = _group(b["kind"][i], modes[i])
                rows[g] += 1
                if b["forced"][i]:
                    continue
                unforced[g] += 1
                v = b["value"][i]
                if v is None:
                    continue
                labelled[g] += 1
                vals[g].append(v)
                losts[g].append(b["ev_lost"][i])
                exhaustive[g] += b["world_mode"][i] == "exhaustive"
                grades[g][str(b["grade"][i])] += 1
                pol = by_policy[g][str(b["policy"][i])]
                pol[0] += 1
                pol[1] += b["ev_lost"][i]
                if b["decision_id"][i] in gate_ids:
                    in_gate[b["decision_id"][i]] = (g, b["legal"][i], b["pimc_action"][i])
            for g, xs in vals.items():
                value[g].add(np.asarray(xs, dtype=float))
                lost[g].add(np.asarray(losts[g], dtype=float))
    agree: dict[str, int] = Counter()
    regret: dict[str, _Dist] = defaultdict(_Dist)
    for path in _files(folder, "reference"):
        for batch in pq.ParquetFile(path).iter_batches(columns=["decision_id", "ref_ev"],
                                                       batch_size=65536):  # fmt: skip
            for did, ref in zip(batch.column("decision_id").to_pylist(),
                                batch.column("ref_ev").to_pylist(), strict=True):  # fmt: skip
                hit = in_gate.get(did)
                if hit is None:
                    continue
                g, legal, best = hit
                r = max(ref) - ref[legal.index(best)]
                agree[g] += r <= 1e-12
                regret[g].add(np.array([r]))
    n_deals = sum(deals.values())
    groups = {}
    for g in sorted(rows):
        groups[g] = {
            "rows": rows[g], "unforced": unforced[g], "labelled": labelled[g],
            "labels_per_deal": _r(labelled[g] / n_deals) if n_deals else None,
            "value": value[g].summary(), "ev_lost": lost[g].summary(),
            "grade": {k: {"n": c, "share": _r(c / labelled[g])}
                      for k, c in sorted(grades[g].items())},
            "ev_lost_by_policy": {p: {"n": int(c), "mean": _r(s / c)}
                                  for p, (c, s) in sorted(by_policy[g].items())},
            "exhaustive_share": _r(exhaustive[g] / labelled[g]) if labelled[g] else None,
        }  # fmt: skip
    gate_out = {}
    for g in sorted(regret):
        d = regret[g]
        gate_out[g] = {"n": d.n, "agreement": _r(agree[g] / d.n),
                       "regret": {"mean": _r(d.sum / d.n), "p95": _r(d.quantile(0.95)),
                                  "max": _r(d.max)}}  # fmt: skip
    return {
        "profile_version": PROFILE_VERSION,
        "deals": {"n": n_deals, "by_split": {s: deals[s] for s in S.SPLITS if deals[s]},
                  "split_shares": {s: _r(deals[s] / n_deals) for s in S.SPLITS if deals[s]}},
        "labels_per_deal": _r(sum(labelled.values()) / n_deals) if n_deals else None,
        "groups": groups,
        "gate": {"n": len(gate_ids), "with_reference": sum(d.n for d in regret.values()),
                 "by_group": gate_out},
    }  # fmt: skip


def load_profile(path: str | Path) -> dict[str, Any]:
    """Return a version's profile: its ``profile.json`` if it has one, else computed.

    Parameters
    ----------
    path : str or Path
        A version folder, or a ``profile.json`` file.

    Returns
    -------
    dict
        The profile.
    """
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if (path / "profile.json").is_file():
        return json.loads((path / "profile.json").read_text(encoding="utf-8"))
    return profile_dataset(path)


def compare_profiles(
    new: dict[str, Any], old: dict[str, Any], tolerances: dict[str, float] | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:  # fmt: skip
    """Compare two profiles within tolerances.

    Groups only one version has (v1 has no bid labels) and statistics with fewer than
    :data:`MIN_N` rows behind them in either version are noted, not failed.

    Parameters
    ----------
    new, old : dict
        Profiles (:func:`profile_dataset`); ``new`` is checked against ``old``.
    tolerances : dict, optional
        Overrides of :data:`TOLERANCES`.

    Returns
    -------
    tuple
        ``(breaches, notes)``: breaches as ``(where, message)``, notes as text.
    """
    tol = {**TOLERANCES, **(tolerances or {})}
    breaches: list[tuple[str, str]] = []
    notes: list[str] = []
    if new.get("profile_version") != old.get("profile_version"):
        notes.append(f"profile versions differ ({new.get('profile_version')} vs "
                     f"{old.get('profile_version')}): not compared")  # fmt: skip
        return breaches, notes

    def diff(where: str, a: float | None, b: float | None, key: str, n: tuple[int, int],
             rel: bool = False) -> None:  # fmt: skip
        if a is None or b is None:
            return
        if min(n) < MIN_N:
            notes.append(f"{where}: too few rows to compare ({n[0]} vs {n[1]})")
            return
        d = abs(a - b) / abs(b) if rel and b else abs(a - b)
        if d > tol[key]:
            what = f"{d:.1%}" if rel else f"{d:.4f}"
            breaches.append((where, f"{a:.4f} vs {b:.4f}: differs by {what}, more than "
                                    f"{key}={tol[key]}"))  # fmt: skip

    nd = (new["deals"]["n"], old["deals"]["n"])
    for s in S.SPLITS:
        diff(f"deals.split_shares.{s}", new["deals"]["split_shares"].get(s, 0.0),
             old["deals"]["split_shares"].get(s, 0.0), "split_share", nd)  # fmt: skip
    for g in sorted(set(new["groups"]) | set(old["groups"])):
        a, b = new["groups"].get(g), old["groups"].get(g)
        if a is None or b is None:
            notes.append(f"groups.{g}: only in the {'new' if b is None else 'other'} version")
            continue
        n = (a["labelled"], b["labelled"])
        if not min(n):
            continue
        p = f"groups.{g}"
        diff(f"{p}.labels_per_deal", a["labels_per_deal"], b["labels_per_deal"],
             "labels_per_deal_rel", n, rel=True)  # fmt: skip
        diff(f"{p}.value.mean", a["value"].get("mean"), b["value"].get("mean"), "value_mean", n)
        for q in ("p05", "p50", "p95"):
            diff(f"{p}.value.{q}", a["value"].get(q), b["value"].get(q), "value_quantile", n)
        diff(f"{p}.ev_lost.mean", a["ev_lost"].get("mean"), b["ev_lost"].get("mean"),
             "ev_lost_mean", n)  # fmt: skip
        for grade in sorted(set(a["grade"]) | set(b["grade"])):
            diff(f"{p}.grade.{grade}", a["grade"].get(grade, {}).get("share", 0.0),
                 b["grade"].get(grade, {}).get("share", 0.0), "grade_share", n)  # fmt: skip
        for pol in sorted(set(a["ev_lost_by_policy"]) & set(b["ev_lost_by_policy"])):
            x, y = a["ev_lost_by_policy"][pol], b["ev_lost_by_policy"][pol]
            diff(f"{p}.ev_lost_by_policy.{pol}", x["mean"], y["mean"], "ev_lost_policy_mean",
                 (x["n"], y["n"]))  # fmt: skip
        diff(f"{p}.exhaustive_share", a["exhaustive_share"], b["exhaustive_share"],
             "exhaustive_share", n)  # fmt: skip
    for g in sorted(set(new["gate"]["by_group"]) & set(old["gate"]["by_group"])):
        a, b = new["gate"]["by_group"][g], old["gate"]["by_group"][g]
        n = (a["n"], b["n"])
        diff(f"gate.{g}.agreement", a["agreement"], b["agreement"], "gate_agreement", n)
        diff(f"gate.{g}.regret.mean", a["regret"]["mean"], b["regret"]["mean"],
             "gate_regret_mean", n)  # fmt: skip
    return breaches, notes


def summary(profile: dict[str, Any]) -> str:
    """Return a few lines of text summarising a profile.

    Parameters
    ----------
    profile : dict
        A profile.

    Returns
    -------
    str
        Deals and split shares, then a line per group and per gate group.
    """
    d = profile["deals"]
    shares = ", ".join(f"{s} {x:.3f}" for s, x in d["split_shares"].items())
    out = [f"{d['n']:,} deals ({shares}); {profile['labels_per_deal']} labels a deal"]
    for g, x in profile["groups"].items():
        v, lo = x["value"], x["ev_lost"]
        pol = ", ".join(f"{p} {y['mean']:.3f}" for p, y in x["ev_lost_by_policy"].items())
        out.append(f"{g}: {x['labelled']:,} labelled of {x['rows']:,}; value mean "
                   f"{v.get('mean', 0):+.3f} (p05 {v.get('p05', 0):+.3f}, p95 "
                   f"{v.get('p95', 0):+.3f}); ev_lost mean {lo.get('mean', 0):.4f} by "
                   f"policy: {pol or '-'}; exhaustive "
                   f"{x['exhaustive_share'] or 0:.3f}")  # fmt: skip
    for g, x in profile["gate"]["by_group"].items():
        out.append(
            f"gate {g}: {x['n']:,} decisions, agreement {x['agreement']:.3f}, "
            f"regret mean {x['regret']['mean']:.4f} (p95 {x['regret']['p95']:.4f})"
        )
    return "\n".join(out)
