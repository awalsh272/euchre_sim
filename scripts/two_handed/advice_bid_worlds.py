"""How much the Hint panel's and the coach's play figures move with bid-weighted worlds.

Self-plays deals (both seats bid with ``HeuristicAgent``, play with ``RulePlayAgent``).
At every play decision with two or more legal cards it runs
:func:`~cardsim.analysis.two_handed.advice.advise` from the acting seat's view three times on the
same world count: ``worlds="uniform"`` and ``worlds="bid"`` on one seed, and, when the
worlds are sampled, ``worlds="uniform"`` again on another seed as a noise baseline (the
two models draw different worlds, so part of any difference is sampling noise).

Usage::

    uv run python scripts/two_handed/advice_bid_worlds.py run --n 200 --start 610000 \\
        --run-id advice_bid_worlds_200
    uv run python scripts/two_handed/advice_bid_worlds.py analyse advice_bid_worlds_200

Results are in ``docs/findings/pimc_bid_worlds.md``, section e.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cardsim.analysis.two_handed.advice import advise
from cardsim.analysis.two_handed.play_features import opponent_bid
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, RulePlayAgent
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre
from cardsim.games.euchre.two_handed.tracker import TableTracker

NOISE_SEED_OFFSET = 7_000_000_000


def compare_deal(args: tuple[int, int]) -> list[dict]:
    """Worker: one self-played deal; one row per play decision with a choice.

    Parameters
    ----------
    args : tuple of int
        ``(seed, n_samples)``: deal seed and worlds per analysis.

    Returns
    -------
    list of dict
        Per decision: the opponent's bid, the world mode, whether the best card is the
        same, and the change in the uniform best card's EV and P(make) under bid
        worlds and under a second uniform seed.
    """
    seed, n_samples = args
    game = TwoHandedEuchre()
    state = game.new_state(np.random.default_rng(seed))
    bidder, rng = HeuristicAgent(), np.random.default_rng(0)
    while state.trump < 0 and not game.is_terminal(state):
        state = game.apply(state, bidder.act(game, state, rng))
    agent, rng = RulePlayAgent(), np.random.default_rng(seed)
    rows, k = [], 0
    while not game.is_terminal(state):
        p = state.to_act
        if len(game.legal_actions(state)) > 1:
            t = TableTracker(game, p, state)
            s = seed * 100 + k
            u = advise(t, n_samples=n_samples, seed=s, worlds="uniform")
            b = advise(t, n_samples=n_samples, seed=s, worlds="bid")
            sampled = u["world_mode"] == "sample"
            u2 = (advise(t, n_samples=n_samples, seed=s + NOISE_SEED_OFFSET, worlds="uniform")
                  if sampled else u)  # fmt: skip
            best = u["best"]

            def delta(other: dict, key: str, base: dict = u, best: str = best) -> float:
                return other["options"][best][key] - base["options"][best][key]

            rows.append({
                "seed": seed,
                "decision": k,
                "bid": opponent_bid(state, p),
                "mode": u["world_mode"],
                "same_best": best == b["best"],
                "d_ev": delta(b, "ev"),
                "d_make": delta(b, "p_make"),
                "noise_same_best": best == u2["best"],
                "noise_d_ev": delta(u2, "ev"),
                "noise_d_make": delta(u2, "p_make"),
            })  # fmt: skip
        state = game.apply(state, agent.act(game, state, rng))
        k += 1
    return rows


def cmd_run(a: argparse.Namespace) -> None:
    """Run the comparison and save ``results/<run_id>/rows.json``."""
    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, a.samples) for s in range(a.start, a.start + a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(compare_deal, jobs) for r in rs]
    meta = {"n": a.n, "start": a.start, "samples": a.samples}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    (out / "rows.json").write_text(json.dumps(rows))
    print(f"{len(rows)} decisions -> {out}")


def _summary(g: pd.DataFrame) -> pd.Series:
    n = len(g)
    ch, nch = 1 - g.same_best.mean(), 1 - g.noise_same_best.mean()
    return pd.Series({
        "n": n,
        "best changes %": 100 * ch,
        "± %": 100 * np.sqrt(ch * (1 - ch) / n),
        "noise changes %": 100 * nch,
        "dEV": g.d_ev.mean(),
        "dEV SE": g.d_ev.std() / np.sqrt(n),
        "|dEV|": g.d_ev.abs().mean(),
        "noise |dEV|": g.noise_d_ev.abs().mean(),
        "dP(make)": g.d_make.mean(),
        "|dP(make)|": g.d_make.abs().mean(),
        "noise |dP(make)|": g.noise_d_make.abs().mean(),
    })  # fmt: skip


def cmd_analyse(a: argparse.Namespace) -> None:
    """Print the shift by world mode and by the opponent's bid."""
    rows = []
    for run in a.runs:
        rows += json.loads((Path(a.results) / run / "rows.json").read_text())
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(d.groupby("mode").apply(_summary, include_groups=False).round(3).to_string())
    print()
    keys = ["mode", "bid"]
    print(d.groupby(keys).apply(_summary, include_groups=False).round(3).to_string())


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--n", type=int, default=200, help="deals")
    p.add_argument("--start", type=int, default=610000, help="first deal seed")
    p.add_argument("--samples", type=int, default=200, help="worlds (the hint's default)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("analyse")
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=cmd_analyse)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
