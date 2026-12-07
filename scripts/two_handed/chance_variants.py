"""Phase 0c of the chance-flips work: cheaper face-down models against the exact one.

Same positions as ``chance_endgames.py`` (heuristic hands stopped at ``T`` tricks left).
Every method averages over the same opponent hands; they differ only in how face-down
cards are treated:

* ``dd``: today's PIMC, every layout solved double-dummy (enumerated up to
  ``--max-layouts``, else sampled).
* ``k0``, ``k1``, ``k2``: ``ChanceSolver(chance_depth=k)``, the next k turn-ups by chance,
  then double-dummy averaged over ``--leaf-layouts`` layouts.
* ``m2``, ``m3``: ``ChanceSolver(chance_samples=m)``, m random cards tried per turn-up.
* ``exact``: ``ChanceSolver`` with every turn-up by chance (only with ``--exact``).

With ``--exact`` the regret of each method's card is valued by the exact solver, and the
script reports how much of the double-dummy regret each method recovers. Without it, it
only times the methods (for positions too deep to solve exactly).

Usage::

    uv run python scripts/two_handed/chance_variants.py --tricks 6 7 8 --positions 150 --exact
    uv run python scripts/two_handed/chance_variants.py --tricks 9 10 11 12 --positions 20 \\
        --methods k0 k1 k2 m2
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from chance_endgames import position

from cardsim.core.cards import iter_bits, mask_of
from cardsim.games.euchre.two_handed.chance import ChanceSolver
from cardsim.games.euchre.two_handed.dd import make_solver
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

VARIANTS = {
    "k0": {"chance_depth": 0},
    "k1": {"chance_depth": 1},
    "k2": {"chance_depth": 2},
    "m2": {"chance_samples": 2},
    "m3": {"chance_samples": 3},
    "exact": {},
}


def analyse(seed: int, tricks_left: int, methods: list[str], opts: dict) -> dict | None:
    """Value every legal card at one position by each method.

    Returns
    -------
    dict or None
        Per-method card values (player's view), times and position facts, or None if the
        position has no real decision.
    """
    game = TwoHandedEuchre()
    st = position(game, seed, tricks_left)
    if st is None:
        return None
    player = st.to_act
    legal = game.legal_actions(st)
    unknown, k, slots, forbidden = game._unknown_slots(st, player)
    if len(legal) < 2 or not slots:
        return None
    sign = 1.0 if player == st.caller else -1.0
    rng = np.random.default_rng(seed)
    hands = list(itertools.combinations(list(iter_bits(unknown & ~forbidden)), k))
    if opts["max_hands"] and len(hands) > opts["max_hands"]:
        picks = rng.choice(len(hands), size=opts["max_hands"], replace=False)
        hands = [hands[int(i)] for i in sorted(picks)]
    n_layouts = math.factorial(len(slots))
    values = {m: {c: 0.0 for c in legal} for m in methods}
    times = dict.fromkeys(methods, 0.0)
    for h, combo in enumerate(hands):
        opp = mask_of(combo)
        rest = list(iter_bits(unknown & ~opp))
        world = game._assign(st, player, opp, slots, rest)
        for m in methods:
            t0 = time.perf_counter()
            if m == "dd":
                if n_layouts <= opts["max_layouts"]:
                    layouts = list(itertools.permutations(rest))
                else:
                    layouts = [
                        tuple(int(c) for c in rng.permutation(rest))
                        for _ in range(opts["max_layouts"])
                    ]
                for perm in layouts:
                    w = game._assign(st, player, opp, slots, list(perm))
                    for c, tricks in make_solver(w).action_values().items():
                        values[m][c] += sign * game.config.caller_value(tricks) / len(layouts)
            else:
                solver = ChanceSolver(game, world, seed=seed * 1000 + h,
                                      leaf_layouts=opts["leaf_layouts"], **VARIANTS[m])  # fmt: skip
                for c, v in solver.action_values().items():
                    values[m][c] += sign * v
            times[m] += time.perf_counter() - t0
    n = len(hands)
    return {
        "seed": seed,
        "tricks_left": tricks_left,
        "hidden": len(slots),
        "opp_hands": n,
        "values": {m: {str(c): v / n for c, v in vals.items()} for m, vals in values.items()},
        "times": {m: t / n for m, t in times.items()},
    }


def report_exact(rows: list[dict], methods: list[str], tricks: list[int]) -> None:
    """Print regret against the exact solver per method and T."""
    others = [m for m in methods if m != "exact"]
    print("Regret per decision (points, valued by the exact solver), mean ± SE; "
          "[share of decisions with a worse card]")  # fmt: skip
    print(f"{'T':>3}{'n':>5}" + "".join(f"{m:>22}" for m in others))
    for t in tricks:
        rs = [r for r in rows if r["tricks_left"] == t]
        if not rs:
            continue
        line = f"{t:>3}{len(rs):>5}"
        for m in others:
            reg = []
            for r in rs:
                ex, mv = r["values"]["exact"], r["values"][m]
                best = max(ex.values())
                pick = max(mv, key=lambda c: mv[c])
                reg.append(best - ex[pick])
            reg = np.array(reg)
            se = reg.std(ddof=1) / np.sqrt(len(reg))
            line += f"{reg.mean():9.4f} ± {se:.4f} [{np.mean(reg > 1e-9):4.0%}]"
        print(line)


def report_times(rows: list[dict], methods: list[str], tricks: list[int]) -> None:
    """Print median and 90th-percentile seconds per opponent hand."""
    print("\nSeconds per opponent hand: median (90th percentile)")
    print(f"{'T':>3}{'n':>5}" + "".join(f"{m:>18}" for m in methods))
    for t in tricks:
        rs = [r for r in rows if r["tricks_left"] == t]
        if not rs:
            continue
        line = f"{t:>3}{len(rs):>5}"
        for m in methods:
            x = np.array([r["times"][m] for r in rs])
            line += f"{np.median(x):9.4f} ({np.percentile(x, 90):6.3f})"
        print(line)


def main() -> None:
    """Run the positions and print regret and cost per method."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tricks", type=int, nargs="+", default=[6, 7, 8])
    ap.add_argument("--positions", type=int, default=150, help="seeds tried per T")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=["dd", "k0", "k1", "k2", "m2", "m3"])
    ap.add_argument("--exact", action="store_true", help="also run the exact solver")
    ap.add_argument("--max-layouts", type=int, default=120)
    ap.add_argument("--leaf-layouts", type=int, default=12)
    ap.add_argument("--max-hands", type=int, default=0, help="sample this many hands (0: all)")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=None, help="write per-position results as JSON")
    args = ap.parse_args()

    methods = [*args.methods, "exact"] if args.exact else list(args.methods)
    opts = {"max_layouts": args.max_layouts, "leaf_layouts": args.leaf_layouts,
            "max_hands": args.max_hands}  # fmt: skip
    tasks = [(args.seed + i, t) for t in args.tricks for i in range(args.positions)]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(analyse, [s for s, _ in tasks], [t for _, t in tasks],
                           [methods] * len(tasks), [opts] * len(tasks)))  # fmt: skip
    rows = [r for r in rows if r is not None]
    if args.exact:
        report_exact(rows, methods, args.tricks)
    report_times(rows, methods, args.tricks)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    main()
