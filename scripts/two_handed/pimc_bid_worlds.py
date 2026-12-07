"""PIMC with worlds conditioned on the bid: calibration and playouts against plain PIMC.

Usage::

    uv run --with tabulate python scripts/two_handed/pimc_bid_worlds.py calibrate --n 2000 \\
        --run-id bid_worlds_calibration_2k
    uv run python scripts/two_handed/pimc_bid_worlds.py versus --n 400 --start 400000 \\
        --run-id bid_worlds_pilot_400_w100 [--worlds 100] [--baseline]
    uv run --with tabulate python scripts/two_handed/pimc_bid_worlds.py analyse \\
        bid_worlds_pilot_400_w100+bid_worlds_4k_w100

``calibrate`` self-plays deals with :class:`RulePlayAgent` (count bidder on both seats,
as ``play_rules.py calibrate``) and, at every card played while the opponent holds
cards, draws worlds the way ``PIMCAgent`` does, uniform and conditioned on the bid
(``worlds="bid"``), and compares the mean trumps in the opponent's sampled hand with
their real hand. The conditioned worlds should remove the uniform model's excess.

``versus`` plays each deal (both seats bid with ``HeuristicAgent``) twice: bid-world
PIMC as non-dealer against uniform PIMC as dealer, and the reverse; with
``--baseline``, also uniform against uniform, which splits the gain by seat. The
either-seat gain ``(net(B, U) - net(U, B)) / 2`` (non-dealer's net points) needs no
baseline. Deals are paired; the SE is over deals.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cardsim.analysis.two_handed.play_features import TRUMP_WEIGHTS, opponent_bid
from cardsim.core.cards import popcount
from cardsim.games.euchre.rules import trump_tables
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, PIMCAgent, RulePlayAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

sys.path.insert(0, str(Path(__file__).parent))
from play_rules import _bid, _git, _play_out, _table
from study_common import fmt, mean_se

SITUATIONS = ("called", "stuck", "passed", "never bid")


# -------------------------------------------------------------------- calibrate
def calibrate_deal(args: tuple[dict, int, int]) -> list[dict]:
    """Worker: self-play one deal; per decision, mean opponent trumps in sampled worlds."""
    config, seed, n_worlds = args
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = _bid(game, seed, HeuristicAgent())
    agent, rng = RulePlayAgent(), np.random.default_rng(seed)
    tm = trump_tables(state.trump).trump_mask
    rows = []
    while not game.is_terminal(state):
        p, opp = state.to_act, 1 - state.to_act
        if state.hands[opp]:
            sit = opponent_bid(state, p)
            w = TRUMP_WEIGHTS[sit]
            uni = [game.determinize(state, p, rng) for _ in range(n_worlds)]
            bid = [game.determinize_trump_weighted(state, p, rng, w) for _ in range(n_worlds)]
            rows.append({"seed": seed, "situation": sit, "trick": sum(state.tricks_won) + 1,
                         "true": popcount(state.hands[opp] & tm),
                         "uniform": np.mean([popcount(x.hands[opp] & tm) for x in uni]),
                         "bid": np.mean([popcount(x.hands[opp] & tm) for x in bid])})  # fmt: skip
        state = game.apply(state, agent.act(game, state, None))
    return rows


def cmd_calibrate(a: argparse.Namespace) -> None:
    """Sampled worlds' opponent trumps against the real hand, uniform and by the bid."""
    out = Path(a.results) / a.run_id
    path = out / "calibration.csv"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        config = asdict(TwoHandedEuchreConfig())
        jobs = [(config, s, a.samples) for s in range(a.start, a.start + a.n)]
        with ProcessPoolExecutor(a.workers) as pool:
            rows = [r for got in pool.map(calibrate_deal, jobs, chunksize=20) for r in got]
        pd.DataFrame(rows).to_csv(path, index=False)
        manifest = {"kind": "pimc_bid_worlds_calibration", "config": config,
                    "seeds": [a.start, a.start + a.n - 1], "n_deals": a.n,
                    "samples_per_decision": a.samples, "trump_weights": TRUMP_WEIGHTS,
                    "heuristic_rule": HeuristicAgent().rule_name,
                    "play": "RulePlayAgent self-play", **_git()}  # fmt: skip
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    df = pd.read_csv(path)
    print(f"{df['seed'].nunique()} deals, {len(df)} decisions\n")
    print("Trumps in the opponent's real hand minus the mean in sampled worlds "
          "(SE from per-deal means; by-trick columns are row means).\n")  # fmt: skip
    tb = pd.cut(df["trick"], [0, 3, 6, 9, 12], labels=["1-3", "4-6", "7-9", "10-12"])
    rows = []
    for sit in SITUATIONS:
        g = df[df["situation"] == sit]
        for model in ("uniform", "bid"):
            ex = g["true"] - g[model]
            row = [sit, model, len(g), fmt(*mean_se(ex.groupby(g["seed"]).mean())[:2])]
            row += [
                f"{ex[tb[g.index] == lab].mean():+.2f}" for lab in ("1-3", "4-6", "7-9", "10-12")
            ]
            rows.append(row)
    print(_table(rows, ["Opponent", "Worlds", "n", "Excess (mean ± SE)", "tricks 1-3", "4-6",
                        "7-9", "10-12"]))  # fmt: skip


# --------------------------------------------------------------------- playouts
def versus_deal(args: tuple[dict, int, int, bool]) -> dict:
    """Worker: bid-world PIMC against uniform PIMC on one deal, both seats."""
    config, seed, worlds, baseline = args
    t0 = time.perf_counter()
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = _bid(game, seed, HeuristicAgent())
    nd = 1 - state.dealer
    bid, uni = PIMCAgent(n_worlds=worlds, worlds="bid"), PIMCAgent(n_worlds=worlds)
    row = {"seed": seed, "caller": "non_dealer" if state.caller == nd else "dealer"}
    pairs = {"bu": (bid, uni), "ub": (uni, bid)}
    if baseline:
        pairs["uu"] = (uni, uni)
    for j, (tag, (a_nd, a_d)) in enumerate(pairs.items()):
        agents = [None, None]
        agents[nd], agents[state.dealer] = a_nd, a_d
        row[tag] = _play_out(game, state, agents, np.random.default_rng([seed, j]))
    row["seconds"] = time.perf_counter() - t0
    return row


def cmd_versus(a: argparse.Namespace) -> None:
    """Play bid-world PIMC against uniform PIMC on fresh deals."""
    config = asdict(TwoHandedEuchreConfig())
    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "playouts.csv"
    seeds = list(range(a.start, a.start + a.n))
    done = set(pd.read_csv(path)["seed"]) if path.exists() else set()
    todo = [s for s in seeds if s not in done]
    manifest = {"kind": "pimc_bid_worlds_playouts", "config": config,
                "seeds": [seeds[0], seeds[-1]], "n_deals": len(seeds), "worlds": a.worlds,
                "baseline": a.baseline, "trump_weights": TRUMP_WEIGHTS,
                "heuristic_rule": HeuristicAgent().rule_name, **_git(),
                "notes": ["both seats bid with HeuristicAgent; the contract is the same "
                          "in every playout of a deal",
                          "bu = bid-world PIMC as non-dealer against uniform PIMC; ub the "
                          "reverse; uu uniform against uniform; values are the "
                          "non-dealer's net points"]}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(done)} deals done, {len(todo)} to play", flush=True)
    t0 = time.perf_counter()
    jobs = [(config, s, a.worlds, a.baseline) for s in todo]
    with ProcessPoolExecutor(a.workers) as pool, open(path, "a", newline="") as f:
        w = None
        for i, row in enumerate(pool.map(versus_deal, jobs, chunksize=1), 1):
            if w is None:
                w = csv.DictWriter(f, list(row))
                if not done:
                    w.writeheader()
            w.writerow(row)
            if i % a.every == 0 or i == len(todo):
                f.flush()
                print(f"{i}/{len(todo)} deals, {time.perf_counter() - t0:.0f} s", flush=True)
    manifest["elapsed_seconds"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def cmd_analyse(a: argparse.Namespace) -> None:
    """Print the paired gain of bid-world PIMC over uniform PIMC (runs pooled with ``+``)."""
    frames, worlds = [], set()
    for run in a.run_id.split("+"):
        out = Path(a.results) / run
        worlds.add(json.loads((out / "manifest.json").read_text())["worlds"])
        frames.append(pd.read_csv(out / "playouts.csv"))
    if len(worlds) > 1:
        raise SystemExit(f"runs differ in worlds per decision: {sorted(worlds)}")
    df = pd.concat(frames, ignore_index=True).drop_duplicates("seed")
    print(f"{len(df)} deals, {worlds.pop()} worlds per decision; net points per deal, "
          "paired on the deal.\n")  # fmt: skip
    rows = []
    for name, g in [("all", df), *df.groupby("caller")]:
        gain = (g["bu"] - g["ub"]) / 2
        row = [f"{name} ({len(g)})", fmt(*mean_se(gain)[:2])]
        if "uu" in g:
            b = g.dropna(subset=["uu"])
            row += [fmt(*mean_se(b["bu"] - b["uu"])[:2]), fmt(*mean_se(b["uu"] - b["ub"])[:2])]
        rows.append(row)
    heads = ["Deals (caller)", "Gain, either seat"]
    if "uu" in df:
        heads += [f"as non-dealer ({df['uu'].notna().sum()} deals)", "as dealer"]
    print(_table(rows, heads))
    sec = df["seconds"]
    print(f"\n{sec.mean():.1f} s per deal per core ({len(df)} deals, {sec.sum() / 3600:.2f} "
          "core-hours)")  # fmt: skip


def main() -> None:
    """Parse arguments and run a subcommand."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    sub = ap.add_subparsers(required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--run-id", required=True)
    c.add_argument("--n", type=int, default=2000)
    c.add_argument("--start", type=int, default=320000)
    c.add_argument("--samples", type=int, default=50)
    c.set_defaults(func=cmd_calibrate)
    v = sub.add_parser("versus")
    v.add_argument("--run-id", required=True)
    v.add_argument("--n", type=int, default=400)
    v.add_argument("--start", type=int, default=400000)
    v.add_argument("--worlds", type=int, default=100)
    v.add_argument("--baseline", action="store_true")
    v.add_argument("--every", type=int, default=20)
    v.set_defaults(func=cmd_versus)
    s = sub.add_parser("analyse")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_analyse)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
