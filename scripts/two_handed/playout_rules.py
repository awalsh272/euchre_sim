"""How much does double-dummy play after the bid change the call/pass rules?

Usage::

    uv run python scripts/two_handed/playout_rules.py run --source pilot_2k_w200 --n 1000 \\
        --worlds 50 --run-id playouts_1k_w50 [--start 0] [--workers 10]
    uv run --with tabulate python scripts/two_handed/playout_rules.py analyse playouts_1k_w50

The bid study values every option by PIMC with double-dummy play in each sampled world,
so after the bid both players act as if every card were visible (strategy fusion). Here
the *true* deal of each study seed is played to the end twice by :class:`PIMCAgent` on
both seats, each choosing every card from its own view only:

- **call**: the non-dealer calls its ``suit_strength`` suit (the suit every rule below
  calls);
- **pass**: the non-dealer passes and the stuck dealer calls its ``suit_strength`` suit,
  as in the study's ``pass_mode = "heuristic"``.

Each playout records the non-dealer's net points. For reference the same two contracts
are also solved double-dummy on the true deal (``dd_call``, ``dd_pass``).

``run`` writes ``results/<run-id>/playouts.csv`` (one row per deal, appended as deals
finish, so an interrupted run resumes where it stopped) and ``manifest.json``.

``analyse`` scores call/pass rules on the playouts, all calling the ``suit_strength``
suit, with paired standard errors against ``HeuristicAgent``'s old strength rule
(``call_rule="strength"``; the default became ``count >= 11`` after this study):

- ``heuristic``: call if ``suit_strength >= 6.0``;
- ``count >= k`` for k = 10, 11, 12: the point count ``3*trumps + 2*right + 2*voids -
  2*opp_trumps`` from ``docs/findings/bid_10k_w200.md``;
- ``oracle``: call when the call playout beat the pass playout.

Each rule is scored twice: by the playouts and by the study's double-dummy EVs on the
same deals. It then compares the playout gain of calling (call - pass) with the study's
``ev_<suit> - ev_pass`` by count total, to show the size and direction of the bias.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cardsim.analysis.query import load_manifest, load_pooled
from cardsim.analysis.two_handed.guides import LETTER, SUITS, _suit_row
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, PIMCAgent, suit_strength
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.dd import make_solver, play_metrics, with_call
from cardsim.games.euchre.two_handed.game import CALL_BASE, PASS, TwoHandedEuchre

sys.path.insert(0, str(Path(__file__).parent))
from study_common import fmt, mean_se

COLUMNS = [
    "seed", "player", "suit", "strength", "heuristic_calls", "call_net", "call_tricks",
    "pass_trump", "pass_net", "pass_tricks", "dd_call", "dd_pass", "seconds",
]  # fmt: skip
THRESHOLDS = (10, 11, 12)


# ------------------------------------------------------------------------- run
def _play_out(game, state, agents, rng) -> tuple[float, int]:
    """Play ``state`` to the end; return the non-dealer's net points and caller tricks."""
    p = 1 - state.dealer
    while not game.is_terminal(state):
        state = game.apply(state, agents[state.to_act].act(game, state, rng))
    r = game.returns(state)
    return r[p] - r[1 - p], state.tricks_won[state.caller]


def _dd_net(game, state, trump: int, caller: int, player: int) -> float:
    tricks = make_solver(with_call(game, state, trump, caller)).caller_tricks()
    return play_metrics(game, caller, player, tricks).ev


def playout_deal(args: tuple[dict, int, int]) -> dict:
    """Worker: both playouts of one deal (seeded by the deal's seed, so reproducible)."""
    config, seed, worlds = args
    t0 = time.perf_counter()
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = game.new_state(np.random.default_rng(seed))
    p, d = 1 - state.dealer, state.dealer
    # The strength rule the playouts were run against (the agent's default until after 0.3.0).
    heur = HeuristicAgent(call_rule="strength", suit_rule="strength")
    strengths = [suit_strength(state, p, s) for s in range(4)]
    suit = int(np.argmax(strengths))
    agents = [PIMCAgent(n_worlds=worlds), PIMCAgent(n_worlds=worlds)]

    call_net, call_tricks = _play_out(
        game, game.apply(state, CALL_BASE + suit), agents, np.random.default_rng([seed, 1])
    )
    stuck = game.apply(state, PASS)
    pass_trump = heur.act(game, stuck, np.random.default_rng(0)) - CALL_BASE
    pass_net, pass_tricks = _play_out(
        game, game.apply(stuck, CALL_BASE + pass_trump), agents, np.random.default_rng([seed, 2])
    )
    return {
        "seed": seed,
        "player": p,
        "suit": SUITS[suit],
        "strength": strengths[suit],
        "heuristic_calls": int(heur.act(game, state, np.random.default_rng(0)) != PASS),
        "call_net": call_net,
        "call_tricks": call_tricks,
        "pass_trump": SUITS[pass_trump],
        "pass_net": pass_net,
        "pass_tricks": pass_tricks,
        "dd_call": _dd_net(game, state, suit, p, p),
        "dd_pass": _dd_net(game, state, pass_trump, d, p),
        "seconds": time.perf_counter() - t0,
    }


def _git() -> dict:
    def out(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    return {"git_sha": out("git", "rev-parse", "HEAD"),
            "git_dirty": bool(out("git", "status", "--porcelain", "--untracked-files=no"))}  # fmt: skip


def cmd_run(a: argparse.Namespace) -> None:
    """Play out deals ``start .. start+n-1`` of the source run's seeds.

    ``--source`` may pool runs with ``+``; seeds count from the first run's seed.
    """
    src = load_manifest(a.source.split("+")[0], a.results)  # pooled runs share a config
    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "playouts.csv"
    done = set(pd.read_csv(path)["seed"]) if path.exists() else set()
    seeds = [src["seed"] + i for i in range(a.start, a.start + a.n)]
    todo = [s for s in seeds if s not in done]
    manifest = {
        "kind": "playout_rules",
        "source": a.source,
        "config": src["config"],
        "seeds": [seeds[0], seeds[-1]],
        "n_deals": len(seeds),
        "worlds": a.worlds,
        "workers": a.workers,
        **_git(),
        "notes": [
            "both seats play with PIMCAgent from their own view; no player sees hidden cards",
            "the non-dealer calls its suit_strength suit; after a pass the stuck dealer "
            "calls its suit_strength suit",
            "each playout is one realization: per-deal values are noisy, means are not",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(done)} deals done, {len(todo)} to play", flush=True)
    t0 = time.perf_counter()
    new = not path.exists()
    with open(path, "a", newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        w = csv.DictWriter(f, COLUMNS)
        if new:
            w.writeheader()
        jobs = [(src["config"], s, a.worlds) for s in todo]
        for i, row in enumerate(pool.map(playout_deal, jobs, chunksize=1), 1):
            w.writerow(row)
            f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.perf_counter() - t0
                print(f"{i}/{len(todo)} deals, {el:.0f} s, "
                      f"{el / i:.2f} s/deal wall", flush=True)  # fmt: skip
    manifest["elapsed_seconds"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------- analyse
def _table(rows: list[list], headers: list[str]) -> str:
    from tabulate import tabulate

    return tabulate(rows, headers, tablefmt="github", disable_numparse=True)


def cmd_analyse(a: argparse.Namespace) -> None:
    """Score the call/pass rules on the playouts and on the study's EVs."""
    out = Path(a.results) / a.run_id
    man = json.loads((out / "manifest.json").read_text())
    po = pd.read_csv(out / "playouts.csv").sort_values("seed").reset_index(drop=True)
    st = load_pooled(man["source"], a.results)
    st = st[st["decision_role"] == "non_dealer"].set_index("seed").loc[po["seed"]]
    assert (st["best_strength_suit"].to_numpy() == po["suit"].to_numpy()).all()

    feats = pd.DataFrame(
        [_suit_row(h.split(), u.split(), o.split(), LETTER[s])
         for h, u, o, s in zip(st["hand"], st["up"], st["opp_up"], po["suit"], strict=True)]
    )  # fmt: skip
    count = (3 * feats["trumps"] + 2 * feats["right"] + 2 * feats["voids"]
             - 2 * feats["opp_trumps"]).to_numpy()  # fmt: skip
    po["count"] = count
    ev_call = np.array([st[f"ev_{s}"].iloc[i] for i, s in enumerate(po["suit"])])
    ev_pass = st["ev_pass"].to_numpy()
    po["play_gain"] = po["call_net"] - po["pass_net"]
    po["dd_gain"] = ev_call - ev_pass  # the study's PIMC/double-dummy gain
    po["true_dd_gain"] = po["dd_call"] - po["dd_pass"]
    n = len(po)
    print(f"{n} deals (seeds {po['seed'].min()}-{po['seed'].max()} of {man['source']}), "
          f"{man['worlds']} worlds per play decision\n")  # fmt: skip

    heur = po["heuristic_calls"].to_numpy().astype(bool)
    rules = {"heuristic (strength >= 6)": heur}
    for k in THRESHOLDS:
        rules[f"count >= {k}"] = count >= k
    rules["oracle (playouts)"] = po["play_gain"].to_numpy() > 0
    rules["oracle (study)"] = po["dd_gain"].to_numpy() > 0
    rules["always call"] = np.ones(n, bool)
    rules["never call"] = np.zeros(n, bool)

    def value(calls, c, p):
        return np.where(calls, c, p)

    pc, pp = po["call_net"].to_numpy(), po["pass_net"].to_numpy()
    base_play, base_dd = value(heur, pc, pp), value(heur, ev_call, ev_pass)
    rows = []
    for name, calls in rules.items():
        vp, vd = value(calls, pc, pp), value(calls, ev_call, ev_pass)
        rows.append([
            name, f"{calls.mean():.1%}", fmt(*mean_se(vp)[:2]),
            fmt(*mean_se(vp - base_play)[:2]), fmt(*mean_se(vd - base_dd)[:2]),
        ])  # fmt: skip
    print("## Rules (all call the suit_strength suit)\n")
    print(_table(rows, ["Rule", "Call rate", "Playout EV", "vs heuristic (playouts)",
                        "vs heuristic (study)"]))  # fmt: skip

    print("\n## Gain of calling: playouts vs the study\n")
    rows = []
    for name, col in [("playouts (own view)", "play_gain"), ("study (PIMC, double-dummy)",
                      "dd_gain"), ("true deal, double-dummy", "true_dd_gain")]:  # fmt: skip
        rows.append([name, fmt(*mean_se(po[col])[:2])])
    for a_, b_, lab in [
        ("play_gain", "dd_gain", "playouts - study (paired)"),
        ("play_gain", "true_dd_gain", "playouts - true-deal double-dummy"),
        ("true_dd_gain", "dd_gain", "true-deal double-dummy - study (≈ 0)"),
    ]:
        rows.append([lab, fmt(*mean_se(po[a_] - po[b_])[:2])])  # fmt: skip
    for col, lab in [("call_net", "call"), ("pass_net", "pass")]:
        ref = ev_call if col == "call_net" else ev_pass
        rows.append([f"{lab}: playouts - study", fmt(*mean_se(po[col] - ref)[:2])])
    print(_table(rows, ["Quantity", "Mean ± SE"]))

    print("\n## By count total (n >= 30)\n")
    rows = []
    for c, g in po.groupby("count"):
        if len(g) < 30:
            continue
        pg, dg, tg = (mean_se(g[c]) for c in ("play_gain", "dd_gain", "true_dd_gain"))
        diff = mean_se(g["play_gain"] - g["dd_gain"])
        rows.append([int(c), len(g), fmt(*pg[:2]), fmt(*dg[:2]), fmt(*tg[:2]), fmt(*diff[:2]),
                     f"{(g['play_gain'] > 0).mean():.0%}",
                     f"{(g['dd_gain'] > 0).mean():.0%}"])  # fmt: skip
    print(_table(rows, ["Count", "n", "Playout gain", "Study gain", "True-deal DD gain",
                        "Playout - study",
                        "P(call beats pass), playouts", "P(call best), study"]))  # fmt: skip

    print("\n## Count threshold sweep (playouts vs study, paired vs heuristic)\n")
    rows = []
    c11_play = value(count >= 11, pc, pp)
    c11_dd = value(count >= 11, ev_call, ev_pass)
    for k in range(7, 16):
        calls = count >= k
        vp, vd = value(calls, pc, pp), value(calls, ev_call, ev_pass)
        rows.append([k, f"{calls.mean():.1%}", fmt(*mean_se(vp - base_play)[:2]),
                     fmt(*mean_se(vd - base_dd)[:2]), fmt(*mean_se(vp - c11_play)[:2]),
                     fmt(*mean_se(vd - c11_dd)[:2])])  # fmt: skip
    print(_table(rows, ["Call at", "Call rate", "vs heuristic (playouts)",
                        "vs heuristic (study)", "vs 11 (playouts)", "vs 11 (study)"]))  # fmt: skip

    print("\n## Playout outcomes\n")
    rows = []
    for lab, net in [("call", pc), ("pass", pp)]:
        rows.append([lab, fmt(*mean_se(net)[:2]), f"{(net < 0).mean():.1%}" if lab == "call"
                     else f"{(net > 0).mean():.1%}"])  # fmt: skip
    print(_table(rows, ["Branch", "Non-dealer net", "Caller euchred"]))
    print(f"\nSeconds per deal (both playouts, one core): {po['seconds'].mean():.1f} "
          f"(max {po['seconds'].max():.1f})")  # fmt: skip


def main() -> None:
    """Parse arguments and run a subcommand."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--source", default="pilot_2k_w200")
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--worlds", type=int, default=50)
    r.add_argument("--workers", type=int, default=os.cpu_count())
    r.add_argument("--run-id", required=True)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("analyse")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_analyse)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
