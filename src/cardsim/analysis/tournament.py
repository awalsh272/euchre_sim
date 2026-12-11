"""Duplicate-deal tournaments between agent lineups, for any :class:`Game`.

Each deal is played twice with the teams swapped: team A sits on side 0 and team B on
side 1, then the other way round, with the same seed (so the same cards and dealer, dealt
as :func:`~cardsim.core.simulate.play_hand` deals them). The agents' own randomness (PIMC
worlds, mixed bids) comes from a separate stream per game, so a stochastic bot against
itself scores about 0 with a real standard error, not exactly 0. A team is one agent per
seat of its side (two partners in four-handed euchre, one player in two-handed). Sides
come from the game's ``side(seat)`` if it has one, else each seat is its own side.

Per deal pair the score of team A is the mean of its net points (its side's points
minus the other side's) over the two games: the deal's luck cancels, and the
standard error is the paired one across deal pairs. Pair ``i`` uses seed ``seed + i``,
as in :func:`cardsim.core.simulate.run_many`, and every match of a run uses the same
seeds, so differences between matches are paired too.

Control variate: an optional ``control(game, seed)`` gives a deal value for side 0
with mean 0 by symmetry (four-handed: the double-dummy value of the deal under the
heuristic's bids, :func:`cardsim.analysis.four_handed.methods.dd_deal_value`). Team A's
covariate is ``+v`` in game 1 and ``-v`` in game 2, so the regression adjustment
``score - beta * c`` mostly helps single games (game 1 only, shown for comparison);
duplicate pairs already cancel most of it.

:func:`cross_play` builds the unfamiliar-partner matrix: every pair of methods as
partners against a fixed reference team. :func:`run_tournament` writes
``results/<run>/manifest.json`` (``kind = "tournament"``), ``pairs.csv`` and
``summary.json``.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cardsim.analysis.match_value import hand_distribution, match_win_prob
from cardsim.core.simulate import HandResult

__all__ = [
    "Match",
    "cross_play",
    "duplicate_pair",
    "run_tournament",
    "side_seats",
    "summarize",
]

Control = Callable[[Any, int], float]


@dataclass(frozen=True)
class Match:
    """Two teams to compare over duplicate deals.

    Parameters
    ----------
    team_a, team_b : tuple
        One agent per seat of a side, in seat order (partners in four-handed euchre).
    names_a, names_b : tuple of str
        Method names of those agents.
    group : str, default "head_to_head"
        ``"head_to_head"`` or ``"crossplay"`` (see :func:`cross_play`).
    """

    team_a: tuple[Any, ...]
    team_b: tuple[Any, ...]
    names_a: tuple[str, ...]
    names_b: tuple[str, ...]
    group: str = "head_to_head"

    @property
    def label(self) -> str:
        """str: ``"A vs B"``, partners joined with ``+`` unless they are the same method."""
        return f"{_team_name(self.names_a)} vs {_team_name(self.names_b)}"


def _team_name(names: Sequence[str]) -> str:
    return names[0] if len(set(names)) == 1 else "+".join(names)


def side_seats(game: Any) -> tuple[list[int], list[int]]:
    """Return the seats of side 0 and of side 1.

    Parameters
    ----------
    game : Game
        Game with ``num_players`` and optionally ``side(seat)``.

    Returns
    -------
    tuple of list of int
        Seats of each side.

    Raises
    ------
    ValueError
        If the game does not have exactly two sides of equal size.
    """
    side = getattr(game, "side", None)
    sides = [side(s) if side else s for s in range(game.num_players)]
    out = ([s for s in range(game.num_players) if sides[s] == 0],
           [s for s in range(game.num_players) if sides[s] == 1])  # fmt: skip
    if not out[0] or len(out[0]) != len(out[1]) or len(out[0]) * 2 != game.num_players:
        raise ValueError("duplicate play needs two sides of equal size")
    return out


def _seat_agents(game: Any, a: Sequence[Any], b: Sequence[Any], a_side: int) -> list[Any]:
    s0, s1 = side_seats(game)
    seats_a, seats_b = (s0, s1) if a_side == 0 else (s1, s0)
    agents: list[Any] = [None] * game.num_players
    for seat, agent in zip(seats_a, a, strict=True):
        agents[seat] = agent
    for seat, agent in zip(seats_b, b, strict=True):
        agents[seat] = agent
    return agents


def _play(game: Any, agents: Sequence[Any], seed: int, stream: int) -> HandResult:
    """Deal from ``seed`` as :func:`play_hand` does; agents draw from their own stream."""
    state = game.new_state(np.random.default_rng(seed))
    rng = np.random.default_rng([seed, stream])
    actions = []
    while not game.is_terminal(state):
        a = agents[game.current_player(state)].act(game, state, rng)
        actions.append(a)
        state = game.apply(state, a)
    summary = game.summary(state) if hasattr(game, "summary") else {}
    return HandResult(seed, tuple(game.returns(state)), tuple(actions), summary)


def duplicate_pair(
    game: Any, match: Match, seed: int, control: Control | None = None
) -> dict[str, Any]:
    """Play one deal twice with the teams swapped.

    Parameters
    ----------
    game : Game
        Game.
    match : Match
        The teams.
    seed : int
        Deal seed (both games).
    control : callable, optional
        ``control(game, seed)``: side 0's value of the deal, mean 0 by symmetry.

    Returns
    -------
    dict
        ``seed``, team A's net points in each game (``a_g1`` on side 0, ``a_g2`` on
        side 1), ``score`` (their mean), points scored by each team per game
        (``a_pts_g1``, ``b_pts_g1``, ...), ``cv`` (team A's control value in game 1),
        and, when the game summarizes hands, whether A made trump and went alone.
    """
    s0, s1 = side_seats(game)
    row: dict[str, Any] = {"seed": seed}
    for g, a_side in ((1, 0), (2, 1)):
        res = _play(game, _seat_agents(game, match.team_a, match.team_b, a_side), seed, g)
        sa, sb = (s0, s1) if a_side == 0 else (s1, s0)
        pa, pb = res.returns[sa[0]], res.returns[sb[0]]
        row[f"a_g{g}"] = pa - pb
        row[f"a_pts_g{g}"] = pa
        row[f"b_pts_g{g}"] = pb
        maker = res.summary.get("maker", res.summary.get("caller"))
        if maker is not None and maker >= 0:
            row[f"a_made_g{g}"] = int(maker in sa)
            row[f"alone_g{g}"] = int(res.summary.get("alone", 0))
    row["score"] = (row["a_g1"] + row["a_g2"]) / 2
    row["cv"] = float(control(game, seed)) if control is not None else 0.0
    return row


def _jsonable(x: Any) -> Any:
    """Convert numpy scalars for :func:`json.dumps`."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"{type(x).__name__} is not JSON serializable")


def _chunk(args: tuple[Any, list[tuple[int, Match]], list[int], Control | None]):
    game, matches, seeds, control = args
    rows = []
    for mi, match in matches:
        for s in seeds:
            r = duplicate_pair(game, match, s, control)
            r.update(match=mi, label=match.label, group=match.group,
                     a=_team_name(match.names_a), b=_team_name(match.names_b),
                     a_first=match.names_a[0], a_second=match.names_a[-1])  # fmt: skip
            rows.append(r)
    return rows


def cross_play(agents: dict[str, Any], reference: str, partners: int = 2) -> list[Match]:
    """Return the unfamiliar-partner matches: every pair of methods against a reference.

    Parameters
    ----------
    agents : dict
        Method name -> agent.
    reference : str
        Method whose team (all seats of a side) is the opponent in every cell.
    partners : int, default 2
        Seats per side.

    Returns
    -------
    list of Match
        One match per unordered pair of methods (a method with itself included), each
        as partners against ``reference``. The diagonal ranks the methods against the
        reference; off-diagonal cells test partners that were not trained together.
    """
    if partners != 2:
        raise ValueError("cross-play needs two seats per side")
    ref = (agents[reference],) * partners
    out = []
    for x, y in combinations_with_replacement(list(agents), 2):
        out.append(Match((agents[x], agents[y]), ref, (x, y), (reference,) * partners,
                         "crossplay"))  # fmt: skip
    return out


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def _cv_adjust(y: np.ndarray, c: np.ndarray) -> dict[str, float | None]:
    """Regression adjustment ``y - beta * c`` with ``E[c] = 0``."""
    if len(y) < 3 or not np.var(c) > 0:
        return {"mean": None, "se": None, "beta": None, "var_ratio": None}
    beta = float(np.cov(y, c, ddof=1)[0, 1] / np.var(c, ddof=1))
    adj = y - beta * c
    m, se = _mean_se(adj)
    vy = float(np.var(y, ddof=1))
    return {"mean": m, "se": se, "beta": beta,
            "var_ratio": float(np.var(adj, ddof=1) / vy) if vy > 0 else None}  # fmt: skip


def summarize(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize a tournament's pairs per match.

    Parameters
    ----------
    df : pandas.DataFrame
        ``pairs.csv`` rows (from :func:`run_tournament`).

    Returns
    -------
    list of dict
        Per match: ``label``, ``group``, ``a``, ``b``, ``n_pairs``, ``ppd`` (team A's
        points per deal over B with its paired SE), ``ppd_cv`` (the control-variate
        adjustment), ``single`` (game 1 only, raw and adjusted, to show what duplicate
        play saves), ``make_rate`` and ``alone_rate`` (how often A made trump / went
        alone), ``match_win`` (A's implied chance to win a match to 10, from the hand
        results, :mod:`cardsim.analysis.match_value`).
    """
    out = []
    for mi, sub in df.groupby("match", sort=True):
        y = sub["score"].to_numpy(float)
        c = sub["cv"].to_numpy(float)
        g1 = sub["a_g1"].to_numpy(float)
        m, se = _mean_se(y)
        sm, sse = _mean_se(g1)
        hands = list(zip(sub["a_pts_g1"], sub["b_pts_g1"], strict=True)) + list(
            zip(sub["a_pts_g2"], sub["b_pts_g2"], strict=True)
        )
        dist = hand_distribution(hands)
        row = {
            "match": int(mi),
            "label": sub["label"].iloc[0],
            "group": sub["group"].iloc[0],
            "a": sub["a"].iloc[0],
            "b": sub["b"].iloc[0],
            "a_first": sub["a_first"].iloc[0],
            "a_second": sub["a_second"].iloc[0],
            "n_pairs": len(sub),
            "ppd": {"mean": m, "se": se},
            "ppd_cv": _cv_adjust(y, c),
            "single": {"mean": sm, "se": sse, "cv": _cv_adjust(g1, c)},
            "match_win": match_win_prob(dist) if dist else None,
        }
        for col, key in (("a_made", "make_rate"), ("alone", "alone_rate")):
            if f"{col}_g1" in sub:
                v = np.concatenate([sub[f"{col}_g1"].to_numpy(float),
                                    sub[f"{col}_g2"].to_numpy(float)])  # fmt: skip
                row[key] = float(np.nanmean(v))
        out.append(row)
    return out


def _describe(agent: Any) -> dict[str, Any]:
    d = {"class": type(agent).__name__}
    if is_dataclass(agent):
        for k, v in asdict(agent).items():
            d[k] = v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)
    return d


def run_tournament(
    game: Any,
    matches: Sequence[Match],
    n_pairs: int,
    *,
    run_id: str,
    out_dir: str | Path = "results",
    seed: int = 0,
    control: Control | None = None,
    workers: int | None = None,
    chunk: int = 50,
    notes: Sequence[str] = (),
    extra: dict[str, Any] | None = None,
    progress: bool = True,
    resume: bool = False,
) -> Path:
    """Play every match over the same ``n_pairs`` duplicate deals and write the run.

    Each finished task (``chunk`` pairs of one match) is appended to
    ``partial.jsonl`` in the run folder as it completes, so a long run that stops can
    be restarted with ``resume=True`` and the same arguments; the file is removed once
    the run is written.

    Parameters
    ----------
    game : Game
        Game (picklable; its ``config`` is recorded when it has one).
    matches : Sequence[Match]
        Matches to play.
    n_pairs : int
        Deal pairs per match (seeds ``seed .. seed + n_pairs - 1``).
    run_id : str
        Output folder name.
    out_dir : str or Path, default "results"
        Results directory.
    seed : int, default 0
        First deal seed.
    control : callable, optional
        Control variate (see the module docstring).
    workers : int, optional
        Worker processes (default: all cores; 1 runs in this process).
    chunk : int, default 50
        Deal pairs per task.
    notes : Sequence[str], default ()
        Bias notes for the manifest.
    extra : dict, optional
        More manifest fields.
    progress : bool, default True
        Print progress to stderr.
    resume : bool, default False
        Continue a run folder that already exists: tasks found in its
        ``partial.jsonl`` are not played again. The caller must pass the same
        matches, ``n_pairs``, ``seed`` and ``chunk`` as the first attempt.

    Returns
    -------
    Path
        The run folder (``manifest.json``, ``pairs.csv``, ``summary.json``).
    """
    import cardsim
    from cardsim.analysis.study import _git_info
    from cardsim.core.config import config_to_dict

    workers = workers or os.cpu_count() or 1
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=resume)
    partial = run_dir / "partial.jsonl"
    indexed = list(enumerate(matches))
    tasks = [(game, [m], list(range(seed + i, min(seed + i + chunk, seed + n_pairs))), control)
             for m in indexed for i in range(0, n_pairs, chunk)]  # fmt: skip
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[int, int]] = set()
    elapsed_before = 0.0
    if resume and partial.exists():
        for line in partial.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # a line cut short by the crash
                continue
            key = (rec["match"], rec["first_seed"])
            if key not in done_keys:
                done_keys.add(key)
                rows.extend(rec["rows"])
                elapsed_before = max(elapsed_before, rec.get("elapsed", 0.0))
    todo = [t for t in tasks if (t[1][0][0], t[2][0]) not in done_keys]
    if progress and done_keys:
        print(f"  resuming: {len(tasks) - len(todo)}/{len(tasks)} tasks already done",
              file=sys.stderr)  # fmt: skip
    start = time.perf_counter() - elapsed_before
    if workers <= 1:
        results = map(_chunk, todo)
        pool = None
    else:
        pool = ProcessPoolExecutor(workers)
        results = pool.map(_chunk, todo)
    try:
        with partial.open("a") as fh:
            for done, (task, r) in enumerate(zip(todo, results, strict=True), start=1):
                rows.extend(r)
                rec = {"match": task[1][0][0], "first_seed": task[2][0], "rows": r,
                       "elapsed": round(time.perf_counter() - start, 2)}  # fmt: skip
                fh.write(json.dumps(rec, default=_jsonable) + "\n")
                fh.flush()
                if progress and (done % max(1, len(todo) // 20) == 0 or done == len(todo)):
                    print(f"  {done}/{len(todo)} tasks, {time.perf_counter() - start:.0f}s",
                          file=sys.stderr)  # fmt: skip
    finally:
        if pool is not None:
            pool.shutdown()
    elapsed = time.perf_counter() - start
    df = pd.DataFrame(rows).sort_values(["match", "seed"], ignore_index=True)
    df.to_csv(run_dir / "pairs.csv", index=False)
    summary = summarize(df)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    config = getattr(game, "config", None)
    described = [
        {
            "label": m.label,
            "group": m.group,
            "team_a": [_describe(x) for x in m.team_a],
            "team_b": [_describe(x) for x in m.team_b],
        }
        for m in matches
    ]
    manifest = {
        "schema_version": "1.0",
        "run_id": run_id,
        "kind": "tournament",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "game": game.name,
        "config": config_to_dict(config) if config is not None else None,
        "n_pairs": n_pairs,
        "n_deals": n_pairs,
        "seed": seed,
        "control": getattr(control, "__name__", None),
        "matches": described,
        "workers": workers,
        "elapsed_seconds": round(elapsed, 2),
        "cardsim_version": cardsim.__version__,
        **_git_info(),
        "python_version": platform.python_version(),
        "notes": list(notes),
        **(extra or {}),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    partial.unlink(missing_ok=True)
    return run_dir
