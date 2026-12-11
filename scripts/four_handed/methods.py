"""Four-handed method comparison (PR5): CFR bidding training and duplicate tournaments.

Usage::

    # M2's bidder: MCCFR on the bidding abstraction (writes results/RUN/strategy.npz)
    uv run python scripts/four_handed/methods.py train --deals 1000000 --run-id 4h_cfr_1m

    # M0-M3 (+ M1-pilot): cross-play matrix against M0 and head-to-head matches
    uv run python scripts/four_handed/methods.py tournament --pairs 2000 \
        --strategy results/4h_cfr_1m/strategy.npz --run-id 4h_methods_2k

    # the bidding pilot's thresholds as whole heuristic bots (cheap)
    uv run python scripts/four_handed/methods.py thresholds --pairs 5000 --run-id 4h_thresholds_5k

    # the exploitability probe of a trained strategy on larger deal sets
    uv run python scripts/four_handed/methods.py probe 4h_cfr_1m --deals 100000

    # print a run's summary
    uv run python scripts/four_handed/methods.py show RUN

Ask the owner before full CFR training or tens of thousands of pairs. A stopped tournament
resumes from its ``partial.jsonl`` when rerun with the same arguments plus ``--resume``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cardsim.analysis.four_handed.methods import THRESHOLD_VARIANTS, dd_deal_value, method_agents
from cardsim.analysis.tournament import Match, cross_play, run_tournament
from cardsim.games.euchre.four_handed.agents import HeuristicAgent, PIMCAgent
from cardsim.games.euchre.four_handed.cfr_bidding import train_bidding
from cardsim.games.euchre.four_handed.game import FourHandedEuchre

NOTES = [
    "duplicate deals: each deal played twice with the teams swapped; points per deal are "
    "team A's net points over B, with the paired SE across deal pairs",
    "the bots' own randomness uses a separate stream in each game of a pair",
    "M2/M3 bid by a CFR strategy trained on double-dummy leaf payoffs over a hand-bucket "
    "abstraction (pilot training)",
    "match_win assumes independent hands drawn from the observed hand results",
]


def _same(name: str, agent) -> tuple:
    return (agent, agent), (name, name)


def cmd_train(a: argparse.Namespace) -> None:
    """Train the CFR bidder."""
    run = train_bidding(
        a.deals,
        run_id=a.run_id,
        out_dir=a.results_dir,
        seed=a.seed,
        weighting=a.weighting,
        checkpoints=a.checkpoints,
        probe_deals=a.probe_deals,
        workers=a.workers,
    )
    print(run)


def cmd_tournament(a: argparse.Namespace) -> None:
    """Cross-play matrix against M0 plus head-to-head matches."""
    agents = method_agents(a.strategy, n_worlds=a.worlds, candidates=a.candidates)
    matches = cross_play(agents, "M0")
    heads = [("M1", "M1")]  # sanity: a stochastic bot against itself
    if "M2" in agents:
        heads += [("M2", "M1"), ("M3", "M2")]
    for x, y in heads:
        ta, na = _same(x, agents[x])
        tb, nb = _same(y, agents[y])
        matches.append(Match(ta, tb, na, nb))
    run = run_tournament(
        FourHandedEuchre(),
        matches,
        a.pairs,
        run_id=a.run_id,
        out_dir=a.results_dir,
        seed=a.seed,
        control=dd_deal_value,
        workers=a.workers,
        resume=a.resume,
        notes=NOTES,
        extra={
            "strategy": a.strategy,
            "n_worlds": a.worlds,
            "reference": "M0",
            "methods": list(agents),
        },
    )
    print(run)


def cmd_thresholds(a: argparse.Namespace) -> None:
    """The bidding pilot's thresholds as whole bots, against the default heuristic."""
    h = HeuristicAgent()
    matches = []
    for name, bot in THRESHOLD_VARIANTS.items():
        ta, na = _same(name, bot)
        matches.append(Match(ta, (h, h), na, ("M0", "M0")))
    if a.worlds:
        p = PIMCAgent(n_worlds=a.worlds)
        for name, bot in THRESHOLD_VARIANTS.items():
            pb = PIMCAgent(n_worlds=a.worlds, bidder=bot)
            matches.append(Match((pb, pb), (p, p), (f"M1/{name}",) * 2, ("M1", "M1")))
    run = run_tournament(
        FourHandedEuchre(),
        matches,
        a.pairs,
        run_id=a.run_id,
        out_dir=a.results_dir,
        seed=a.seed,
        control=dd_deal_value,
        workers=a.workers,
        resume=a.resume,
        notes=NOTES[:2],
        extra={
            "n_worlds": a.worlds,
            "reference": "M0",
            "variants": {k: repr(v) for k, v in THRESHOLD_VARIANTS.items()},
        },
    )
    print(run)


def cmd_probe(a: argparse.Namespace) -> None:
    """Probe a trained strategy on larger fit / held-out deal sets."""
    from cardsim.games.euchre.four_handed.cfr_bidding import deal_records, load_strategy, probe

    d = Path(a.results_dir) / a.run
    pol = load_strategy(d / "strategy.npz")
    game = FourHandedEuchre()
    base = 3 * 10**9 + a.seed
    fit = list(deal_records(game, range(base, base + a.deals), a.workers or 10, chunk=2000))
    held = list(
        deal_records(game, range(base + 10**8, base + 10**8 + a.deals), a.workers or 10, chunk=2000)
    )
    out = {"deals": a.deals, "seed_base": base, **probe(fit, pol, held)}
    uniform = probe(fit, type(pol)({}, {}, {}), held)
    out["uniform"] = {k: uniform[k] for k in ("gain_fit", "gain_held_out")}
    (d / f"probe_{a.deals}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def cmd_show(a: argparse.Namespace) -> None:
    """Print a tournament's or a CFR run's summary."""
    d = Path(a.results_dir) / a.run
    man = json.loads((d / "manifest.json").read_text())
    if man["kind"] == "cfr_bidding":
        print((d / "curve.csv").read_text())
        calls = json.loads((d / "calls.json").read_text())
        for role, r in calls.items():
            print(
                f"{role:16} CFR calls {r['call']:.3f} (alone {r['alone']:.3f}), "
                f"heuristic {r['heuristic_call']:.3f}"
            )
        return
    for r in json.loads((d / "summary.json").read_text()):
        cv = r["ppd_cv"]
        single = r["single"]
        print(
            f"{r['label']:22} n={r['n_pairs']:5}  ppd {r['ppd']['mean']:+.3f} ± "
            f"{r['ppd']['se']:.3f}  cv {cv['mean'] if cv['mean'] is None else round(cv['mean'], 3)}"
            f"  single {single['mean']:+.3f} ± {single['se']:.3f} (cv se "
            f"{single['cv']['se'] and round(single['cv']['se'], 3)})  "
            f"match win {r['match_win'] and round(100 * r['match_win'], 1)}%  "
            f"makes {r.get('make_rate', 0):.3f} alone {r.get('alone_rate', 0):.3f}"
        )


def main() -> None:
    """Parse arguments and run a subcommand."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--workers", type=int, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--deals", type=int, default=200_000)
    t.add_argument("--run-id", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--weighting", default="linear", choices=["vanilla", "linear", "plus"])
    t.add_argument("--checkpoints", type=int, default=10)
    t.add_argument("--probe-deals", type=int, default=20_000)
    t.set_defaults(func=cmd_train)
    for name, func in (("tournament", cmd_tournament), ("thresholds", cmd_thresholds)):
        p = sub.add_parser(name)
        p.add_argument("--pairs", type=int, default=1000)
        p.add_argument("--run-id", required=True)
        p.add_argument("--seed", type=int, default=100_000)
        p.add_argument("--worlds", type=int, default=50)
        p.add_argument("--candidates", type=int, default=8)
        p.add_argument("--strategy", default=None)
        p.add_argument(
            "--resume", action="store_true", help="continue a stopped run with the same arguments"
        )
        p.set_defaults(func=func)
    pr = sub.add_parser("probe")
    pr.add_argument("run")
    pr.add_argument("--deals", type=int, default=100_000)
    pr.add_argument("--seed", type=int, default=0)
    pr.set_defaults(func=cmd_probe)
    s = sub.add_parser("show")
    s.add_argument("run")
    s.set_defaults(func=cmd_show)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
