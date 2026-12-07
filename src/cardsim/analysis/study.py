"""Batch bidding studies over many random deals.

A study deals ``n_deals`` hands (deal ``i`` uses seed ``seed + i``) and evaluates the
bid decisions of each deal. :attr:`StudySpec.game` picks the variant. For two-handed
euchre (the default) there are two decisions per deal, evaluated with
:func:`cardsim.analysis.two_handed.bidding.evaluate_bid`:

* ``non_dealer``: the non-dealer's call-or-pass decision;
* ``dealer_stuck``: the dealer's forced call after the non-dealer passes.

Both are evaluated on every deal, whatever the non-dealer would really have done, so
each role gets an unbiased sample of hands. Other variants supply their own records
through their :class:`~cardsim.variants.Variant` parts ``study_records`` (a worker
taking ``(config, spec, deal index)``) and ``study_manifest`` (extra manifest fields);
four-handed euchre has eight roles, see :mod:`cardsim.analysis.four_handed.study`.

Output goes to ``<out_dir>/<run_id>/``:

* ``manifest.json``: everything needed to reproduce and interpret the run;
* ``records.csv``: one row per decision (see :data:`SCHEMA_VERSION` and
  ``docs/results_schema.md``).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd

import cardsim
from cardsim.analysis.two_handed.bidding import GENERAL_NOTES, PASS_MODE_NOTES, evaluate_bid
from cardsim.analysis.two_handed.features import OPTION_NAMES, hand_features
from cardsim.core.config import config_to_dict
from cardsim.games.euchre.two_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS, TwoHandedEuchre, TwoHandedState
from cardsim.variants import variant_for_game

__all__ = ["SCHEMA_VERSION", "StudySpec", "decision_record", "run_study"]

SCHEMA_VERSION = "1.3"
"""str: Version of the manifest and records layout. Bump on incompatible changes."""

_METRICS = (("ev", "ev"), ("make", "p_make"), ("march", "p_march"), ("euchred", "p_euchred"))


@dataclass(frozen=True)
class StudySpec:
    """Parameters of a bidding study.

    Parameters
    ----------
    n_deals : int
        Number of deals.
    seed : int, default 0
        Base seed; deal ``i`` uses ``seed + i``, and its evaluations use
        ``seed + i`` as well, so any record can be reproduced alone.
    n_samples : int, default 200
        Worlds per decision.
    mode : str, default "auto"
        World generation mode for PIMC.
    max_exhaustive : int, default 2000
        Largest world count enumerated in ``"auto"`` mode.
    pass_mode : str, default "heuristic"
        Dealer model for valuing a pass.
    suit_rule : {"linear", "strength"}, default "linear"
        Suit rule of ``HeuristicAgent`` (``heuristic_action``) and of the heuristic
        dealer; ``"strength"`` reproduces runs from before 2026-12-06 (schema < 1.2).
    nested_samples : int, default 30
        Inner worlds for ``pass_mode="nested"``.
    backend : str, default "numba"
        Double-dummy solver backend.
    game : str, default "two_handed_euchre"
        Registry name of the game; must match the game passed to :func:`run_study`.
        Four-handed studies (``"four_handed_euchre"``) use only ``n_deals``, ``seed``,
        ``n_samples``, ``pass_mode`` (``"heuristic"``) and ``backend``.
    """

    n_deals: int
    seed: int = 0
    n_samples: int = 200
    mode: str = "auto"
    max_exhaustive: int = 2000
    pass_mode: str = "heuristic"
    suit_rule: str = "linear"
    nested_samples: int = 30
    backend: str = "numba"
    game: str = "two_handed_euchre"


TWO_HANDED_GAME = "two_handed_euchre"


def decision_record(
    game: TwoHandedEuchre, state: TwoHandedState, spec: StudySpec, deal_index: int, seed: int
) -> dict[str, Any]:
    """Evaluate the bid decision in ``state`` and flatten it into one record.

    Parameters
    ----------
    game : TwoHandedEuchre
        Game.
    state : TwoHandedState
        Bidding-phase state.
    spec : StudySpec
        Study parameters.
    deal_index : int
        Index of the deal within the study.
    seed : int
        Seed of the deal (also seeds the evaluation).

    Returns
    -------
    dict
        One records.csv row.
    """
    player = state.to_act
    ev = evaluate_bid(
        game,
        state,
        pass_mode=spec.pass_mode,
        suit_rule=spec.suit_rule,
        mode=spec.mode,
        n_samples=spec.n_samples,
        max_exhaustive=spec.max_exhaustive,
        nested_samples=spec.nested_samples,
        backend=spec.backend,
        seed=seed,
    )
    rec: dict[str, Any] = {
        "deal_index": deal_index,
        "seed": seed,
        "decision_role": ev.role,
        "dealer": state.dealer,
        "player": player,
    }
    rec.update(hand_features(state, player))
    rec["heuristic_action"] = _heuristic_label(game, state, spec.suit_rule)
    options = ev.options
    for name in OPTION_NAMES:
        stats = options.get(name)
        for metric, col in _METRICS:
            m = stats.metrics[metric] if stats else None
            rec[f"{col}_{name}"] = m.mean if m else np.nan
            rec[f"{col}_se_{name}"] = m.std_err if m else np.nan
        rec[f"tricks_{name}"] = stats.metrics["caller_tricks"].mean if stats else np.nan
    best = ev.best()
    best_call = max(OPTION_NAMES[:4], key=lambda n: options[n].metrics["ev"].mean)
    rec["best_action"] = best
    rec["best_ev"] = options[best].metrics["ev"].mean
    rec["best_call"] = best_call
    rec["best_call_ev"] = options[best_call].metrics["ev"].mean
    rec["n_worlds"] = ev.result.n_worlds
    rec["world_mode"] = ev.result.mode
    return rec


def _heuristic_label(game: TwoHandedEuchre, state: TwoHandedState, suit_rule: str) -> str:
    action = HeuristicAgent(suit_rule=suit_rule).act(game, state, np.random.default_rng(0))
    return "pass" if action == PASS else OPTION_NAMES[action - CALL_BASE]


def _deal_records(args: tuple[dict[str, Any], StudySpec, int]) -> list[dict[str, Any]]:
    """Worker: evaluate both decisions of one deal."""
    config, spec, i = args
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    seed = spec.seed + i
    state = game.new_state(np.random.default_rng(seed))
    stuck = game.apply(state, PASS)
    return [
        decision_record(game, state, spec, i, seed),
        decision_record(game, stuck, spec, i, seed),
    ]


def _git_info() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": None, "git_dirty": None}
    return {"git_sha": sha, "git_dirty": dirty}


def _default_run_id(spec: StudySpec) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_bid_n{spec.n_deals}_w{spec.n_samples}_s{spec.seed}_{spec.pass_mode}"


def _iter_records(
    config: dict[str, Any], spec: StudySpec, workers: int
) -> Iterator[list[dict[str, Any]]]:
    jobs = [(config, spec, i) for i in range(spec.n_deals)]
    worker = (_deal_records if spec.game == TWO_HANDED_GAME
              else variant_for_game(spec.game).load("study_records"))  # fmt: skip
    if workers <= 1:
        yield from map(worker, jobs)
        return
    chunk = max(1, len(jobs) // (workers * 8))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(worker, jobs, chunksize=chunk)


def _manifest_extras(spec: StudySpec) -> dict[str, Any]:
    if spec.game != TWO_HANDED_GAME:
        return variant_for_game(spec.game).load("study_manifest")(spec)
    return {
        "heuristic_rule": HeuristicAgent(suit_rule=spec.suit_rule).rule_name,
        "notes": [
            PASS_MODE_NOTES[spec.pass_mode].format(
                rule="linear suit rule" if spec.suit_rule == "linear" else "suit_strength"
            ),
            *GENERAL_NOTES,
        ],
    }


def run_study(
    game: Any,
    spec: StudySpec,
    out_dir: str | Path = "results",
    *,
    run_id: str | None = None,
    workers: int | None = None,
    config_path: str | None = None,
    progress: bool = False,
) -> Path:
    """Run a bidding study and write its manifest and records.

    Parameters
    ----------
    game : TwoHandedEuchre or FourHandedEuchre
        Game (its config is recorded in the manifest); its ``name`` must equal
        ``spec.game``.
    spec : StudySpec
        Study parameters.
    out_dir : str or Path, default "results"
        Parent directory for run folders.
    run_id : str, optional
        Run folder name; defaults to a timestamped name.
    workers : int, optional
        Worker processes; defaults to the CPU count. ``1`` runs in-process.
    config_path : str, optional
        Config file the game came from, recorded for reference.
    progress : bool, default False
        Print progress to stderr.

    Returns
    -------
    Path
        The run directory.

    Raises
    ------
    FileExistsError
        If the run directory already exists.
    ValueError
        If ``game`` is not the game named by ``spec.game``.
    """
    if game.name != spec.game:
        raise ValueError(f"game {game.name!r} does not match StudySpec.game {spec.game!r}")
    extras = _manifest_extras(spec)
    run_id = run_id or _default_run_id(spec)
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    workers = workers or os.cpu_count() or 1
    config = config_to_dict(game.config)

    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for done, recs in enumerate(_iter_records(config, spec, workers), start=1):
        rows.extend(recs)
        if progress and (done % max(1, spec.n_deals // 20) == 0 or done == spec.n_deals):
            elapsed = time.perf_counter() - start
            print(f"  {done}/{spec.n_deals} deals, {elapsed:.0f}s", file=sys.stderr)
    elapsed = time.perf_counter() - start

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "records.csv", index=False)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "kind": "bid_study",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "game": game.name,
        "config": config,
        "config_path": config_path,
        **asdict(spec),
        "workers": workers,
        "n_records": len(df),
        "elapsed_seconds": round(elapsed, 2),
        "cardsim_version": cardsim.__version__,
        **_git_info(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "numba_version": numba.__version__,
        **extras,
        "columns": list(df.columns),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run_dir
