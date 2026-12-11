"""Agent-facing queries over stored study results.

Typical use::

    from cardsim.analysis import query

    query.list_runs()                                   # what has been run
    df = query.load_run("20261203T...")                 # one row per decision
    query.call_success_rate(df, decision_role="non_dealer", trumps_hearts=(3, None))
    query.best_call_for({"hand": "JH JD AH 9C", "up": "KH TS QD 9S",
                         "opp_up": "AS KC 9H TD", "role": "non_dealer"})

Filters
-------
Functions taking ``**filters`` match record columns:

* a scalar keeps rows equal to it (``decision_role="non_dealer"``);
* a ``(low, high)`` tuple keeps an inclusive range, ``None`` meaning unbounded
  (``trumps_hearts=(3, None)``);
* a list or set keeps rows whose value is in it (``best_action=["hearts", "pass"]``);
* a callable receives the column and returns a boolean mask.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardsim.analysis.two_handed.bidding import evaluate_bid
from cardsim.analysis.two_handed.features import OPTION_NAMES
from cardsim.core.config import config_to_dict
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES
from cardsim.games.euchre.two_handed.game import PASS, TwoHandedEuchre, TwoHandedState

__all__ = [
    "DEFAULT_GAME",
    "apply_filters",
    "best_call_for",
    "call_success_rate",
    "hand_state",
    "list_runs",
    "load_manifest",
    "load_pooled",
    "load_run",
    "run_game",
]

DEFAULT_RESULTS = "results"


DEFAULT_GAME = "two_handed_euchre"
"""str: The game of a manifest that does not name one (every run before four-handed)."""


def run_game(manifest: dict[str, Any]) -> str:
    """Return the registry game of a run's manifest.

    Parameters
    ----------
    manifest : dict
        A run's manifest.

    Returns
    -------
    str
        Its ``game``, or :data:`DEFAULT_GAME` when it has none.
    """
    return manifest.get("game") or DEFAULT_GAME


def list_runs(results_dir: str | Path = DEFAULT_RESULTS, game: str | None = None) -> pd.DataFrame:
    """List stored runs, newest first.

    Parameters
    ----------
    results_dir : str or Path, default "results"
        Directory holding run folders.
    game : str, optional
        Only runs of this registry game (e.g. ``"four_handed_euchre"``); a manifest
        without ``game`` counts as :data:`DEFAULT_GAME`. By default, every run.

    Returns
    -------
    pandas.DataFrame
        One row per run with its main manifest fields. A manifest without a
        ``run_id`` (e.g. a scripted analysis run) takes its folder name.
    """
    rows = []
    for path in sorted(Path(results_dir).glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if game is not None and run_game(m) != game:
            continue
        m["run_id"] = m.get("run_id") or path.parent.name
        rows.append(
            {
                k: m.get(k)
                for k in (
                    "run_id",
                    "kind",
                    "created_at",
                    "game",
                    "n_deals",
                    "n_samples",
                    "pass_mode",
                    "seed",
                    "n_records",
                    "elapsed_seconds",
                    "git_sha",
                    "schema_version",
                )
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("created_at", ascending=False, ignore_index=True) if rows else df


def load_pooled(spec: str, results_dir: str | Path = DEFAULT_RESULTS) -> pd.DataFrame:
    """Load runs joined with ``+`` as one table, dropping repeated (seed, role) rows.

    Parameters
    ----------
    spec : str
        A run id, or several joined with ``+`` (e.g. ``"pilot_2k_w200+ext_8k_w200"``).
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    pandas.DataFrame
        The concatenated records.

    Raises
    ------
    ValueError
        If the runs are of different games (variants are never pooled).
    """
    ids = spec.split("+")
    if len(ids) > 1:
        games = {run_game(load_manifest(r, results_dir)) for r in ids}
        if len(games) > 1:
            raise ValueError(f"cannot pool runs of different games: {sorted(games)}")
    df = pd.concat([load_run(r, results_dir) for r in spec.split("+")], ignore_index=True)
    return df.drop_duplicates(subset=["seed", "decision_role"]).reset_index(drop=True)


def load_manifest(run_id: str, results_dir: str | Path = DEFAULT_RESULTS) -> dict[str, Any]:
    """Read a run's manifest.

    Parameters
    ----------
    run_id : str
        Run folder name.
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    dict
        The manifest.
    """
    return json.loads((Path(results_dir) / run_id / "manifest.json").read_text())


def load_run(run_id: str, results_dir: str | Path = DEFAULT_RESULTS) -> pd.DataFrame:
    """Load a run's decision records.

    Parameters
    ----------
    run_id : str
        Run folder name.
    results_dir : str or Path, default "results"
        Directory holding run folders.

    Returns
    -------
    pandas.DataFrame
        One row per decision (see ``docs/results_schema.md``).
    """
    df = pd.read_csv(Path(results_dir) / run_id / "records.csv", keep_default_na=False,
                     na_values=[""])  # fmt: skip
    df.attrs["run_id"] = run_id
    return df


def apply_filters(df: pd.DataFrame, **filters: Any) -> pd.DataFrame:
    """Return the rows of ``df`` matching every filter (see the module docstring).

    Parameters
    ----------
    df : pandas.DataFrame
        Records.
    **filters
        Column name to scalar, ``(low, high)`` range, list/set, or callable.

    Returns
    -------
    pandas.DataFrame
        Matching rows.

    Raises
    ------
    KeyError
        If a filter names a column that does not exist.
    """
    mask = pd.Series(True, index=df.index)
    for col, cond in filters.items():
        if col not in df.columns:
            raise KeyError(f"unknown column {col!r}")
        s = df[col]
        if callable(cond):
            mask &= cond(s)
        elif isinstance(cond, tuple):
            lo, hi = cond
            if lo is not None:
                mask &= s >= lo
            if hi is not None:
                mask &= s <= hi
        elif isinstance(cond, list | set | frozenset):
            mask &= s.isin(cond)
        else:
            mask &= s == cond
    return df[mask]


def call_success_rate(
    data: pd.DataFrame | str,
    option: str = "best_call",
    *,
    results_dir: str | Path = DEFAULT_RESULTS,
    **filters: Any,
) -> dict[str, Any]:
    """Summarize how a call fares over the matching decisions.

    Parameters
    ----------
    data : pandas.DataFrame or str
        Records, or a run id to load.
    option : str, default "best_call"
        Which call to score in each row: a suit name, ``"pass"``, ``"best_call"``
        (each row's best suit), ``"best_action"`` (each row's best option, pass
        included) or ``"best_strength"`` (each row's strongest suit by the
        visible-card heuristic).
    results_dir : str or Path, default "results"
        Used when ``data`` is a run id.
    **filters
        Row filters (see the module docstring).

    Returns
    -------
    dict
        ``n`` matching rows; mean ``p_make``, ``p_march``, ``p_euchred`` and ``ev``
        of the scored option with ``ev_se`` (standard error across rows);
        ``call_rate``, the fraction of rows whose best option is a call; and
        ``chosen`` counts of the option scored.
    """
    df = load_run(data, results_dir) if isinstance(data, str) else data
    df = apply_filters(df, **filters)
    n = len(df)
    if n == 0:
        return {"n": 0, "option": option}
    if option in OPTION_NAMES:
        chosen = pd.Series(option, index=df.index)
    elif option in ("best_call", "best_action"):
        chosen = df[option]
    elif option == "best_strength":
        chosen = df["best_strength_suit"]
    else:
        raise ValueError(f"unknown option {option!r}")

    def pick(prefix: str) -> np.ndarray:
        return np.array([df.at[i, f"{prefix}_{c}"] for i, c in chosen.items()], dtype=float)

    ev = pick("ev")
    return {
        "n": n,
        "option": option,
        "p_make": float(np.nanmean(pick("p_make"))),
        "p_march": float(np.nanmean(pick("p_march"))),
        "p_euchred": float(np.nanmean(pick("p_euchred"))),
        "ev": float(np.nanmean(ev)),
        "ev_se": float(np.nanstd(ev) / np.sqrt(n - 1)) if n > 1 else float("nan"),
        "call_rate": float((df["best_action"] != "pass").mean()),
        "chosen": chosen.value_counts().to_dict(),
    }


def _cards(spec: str | Sequence[str]) -> list[int]:
    names = spec.split() if isinstance(spec, str) else list(spec)
    return [EUCHRE_SPEC.parse(n) for n in names]


def hand_state(hand_spec: dict[str, Any], seed: int = 0) -> TwoHandedState:
    """Build a bidding state from what the bidder sees.

    Cards the bidder cannot see are dealt at random; they do not affect the bid
    evaluation, which samples them anyway.

    Parameters
    ----------
    hand_spec : dict
        ``hand`` (4 cards), ``up`` (the bidder's 4 face-up cards) and ``opp_up`` (the
        opponent's 4 face-up cards), each a space-separated string such as
        ``"JH JD AH 9C"`` or a list of names; ``role`` is ``"non_dealer"`` (default)
        or ``"dealer_stuck"``.
    seed : int, default 0
        Seed for dealing the unseen cards.

    Returns
    -------
    TwoHandedState
        State with the bidder to act (seat 1 as non-dealer, seat 0 as stuck dealer;
        the dealer is always seat 0).

    Raises
    ------
    ValueError
        If the cards are not 12 distinct cards or the role is unknown.
    """
    role = hand_spec.get("role", "non_dealer")
    if role not in ("non_dealer", "dealer_stuck"):
        raise ValueError("role must be 'non_dealer' or 'dealer_stuck'")
    hand, up, opp_up = (_cards(hand_spec[k]) for k in ("hand", "up", "opp_up"))
    seen = [*hand, *up, *opp_up]
    if len(hand) != 4 or len(up) != 4 or len(opp_up) != 4 or len(set(seen)) != 12:
        raise ValueError("hand, up and opp_up must be 12 distinct cards, 4 each")
    rest = [c for c in range(EUCHRE_SPEC.size) if c not in seen]
    rest = [int(c) for c in np.random.default_rng(seed).permutation(rest)]
    me = 1 if role == "non_dealer" else 0
    opp = 1 - me
    hands, ups, downs = [None, None], [None, None], [None, None]
    hands[me], ups[me], ups[opp] = hand, up, opp_up
    hands[opp], downs[me], downs[opp] = rest[:4], rest[4:8], rest[8:]
    game = TwoHandedEuchre()
    st = game.state_from_cards(0, tuple(hands), tuple(ups), tuple(downs))
    return game.apply(st, PASS) if role == "dealer_stuck" else st


def _canonical(spec: str | Sequence[str]) -> str:
    return " ".join(EUCHRE_SPEC.name(c) for c in sorted(_cards(spec)))


def best_call_for(
    hand_spec: dict[str, Any],
    *,
    run_id: str | None = None,
    results_dir: str | Path = DEFAULT_RESULTS,
    game: TwoHandedEuchre | None = None,
    n_samples: int = 400,
    pass_mode: str = "heuristic",
    seed: int = 0,
    suit_rule: str = "linear",
) -> dict[str, Any]:
    """Return the best bid for a holding, from stored runs or a fresh evaluation.

    Stored records are searched for the exact same visible cards and role (face-up
    order does not matter). If none match, the holding is evaluated now.

    Parameters
    ----------
    hand_spec : dict
        See :func:`hand_state`.
    run_id : str, optional
        Search only this run; by default every run in ``results_dir``.
    results_dir : str or Path, default "results"
        Directory holding run folders.
    game : TwoHandedEuchre, optional
        Game for a fresh evaluation; defaults to the standard rules. Stored records
        are used only when their run's config equals this game's config.
    n_samples : int, default 400
        Worlds for a fresh evaluation.
    pass_mode : str, default "heuristic"
        Dealer model for a fresh evaluation (and required of stored runs).
    suit_rule : {"linear", "strength"}, default "linear"
        The heuristic dealer's suit rule. A stored non-dealer record with
        ``pass_mode="heuristic"`` is used only if its run had this rule (runs from before
        schema 1.2 have no ``suit_rule`` and used ``"strength"``).
    seed : int, default 0
        Seed for a fresh evaluation.

    Returns
    -------
    dict
        ``source`` (``"stored"`` with ``run_id``, or ``"fresh"``), ``best``
        option, ``best_call`` suit, and ``options`` mapping each option to its
        ``ev``, ``p_make``, ``p_march``, ``p_euchred`` and ``ev_se``.
    """
    game = game or TwoHandedEuchre()
    role = hand_spec.get("role", "non_dealer")
    hand_state(hand_spec)  # validate
    key = {k: _canonical(hand_spec[k]) for k in ("hand", "up", "opp_up")}
    runs = [run_id] if run_id else list(list_runs(results_dir, game=game.name).get("run_id", []))
    for rid in runs:
        man = load_manifest(rid, results_dir)
        if man.get("config") != config_to_dict(game.config):
            continue
        if man.get("pass_mode") != pass_mode:
            continue
        if (role == "non_dealer" and pass_mode == "heuristic"
                and man.get("suit_rule", "strength") != suit_rule):  # fmt: skip
            continue
        df = load_run(rid, results_dir)
        match = apply_filters(df, decision_role=role, **key)
        if len(match):
            row = match.iloc[0]
            options = {}
            for name in OPTION_NAMES:
                if pd.isna(row.get(f"ev_{name}")):
                    continue
                options[name] = {
                    "ev": float(row[f"ev_{name}"]),
                    "ev_se": float(row[f"ev_se_{name}"]),
                    "p_make": float(row[f"p_make_{name}"]),
                    "p_march": float(row[f"p_march_{name}"]),
                    "p_euchred": float(row[f"p_euchred_{name}"]),
                }
            return {
                "source": "stored",
                "run_id": rid,
                "best": row["best_action"],
                "best_call": row["best_call"],
                "n_worlds": int(row["n_worlds"]),
                "options": options,
            }

    ev = evaluate_bid(game, hand_state(hand_spec, seed), pass_mode=pass_mode,
                      n_samples=n_samples, suit_rule=suit_rule, seed=seed)  # fmt: skip
    options = {
        name: {
            "ev": a.metrics["ev"].mean,
            "ev_se": a.metrics["ev"].std_err,
            "p_make": a.metrics["make"].mean,
            "p_march": a.metrics["march"].mean,
            "p_euchred": a.metrics["euchred"].mean,
        }
        for name, a in ev.options.items()
    }
    best_call = max(SUIT_NAMES, key=lambda n: options[n]["ev"])
    return {
        "source": "fresh",
        "best": ev.best(),
        "best_call": best_call,
        "n_worlds": ev.result.n_worlds,
        "options": options,
        "notes": list(ev.notes),
    }
