"""Phase 0b of the chance-flips work: does knowing the face-down cards change the play?

Positions come from hands played by ``HeuristicAgent`` (bid and play) and stopped when
``T`` tricks remain (odd position indices stop with one card led). At each position the
player to act is analysed from their own view, going through every opponent hand that
fits what they have seen:

* **clairvoyant** (today's PIMC): each face-down layout of that hand is solved
  double-dummy, so both players know what lies under every card; layouts are
  enumerated when there are at most ``--max-layouts``, else that many are sampled.
* **chance**: :class:`~cardsim.games.euchre.two_handed.chance.ChanceSolver` on that hand, with the
  face-down cards turned up at random when the rules reveal them.

Both average over the same opponent hands, so the only difference is the face-down
model. Per position the script records each method's best card, the **regret** (EV the
clairvoyant card gives up, valued by the chance model) and the **bias** (clairvoyant
minus chance value of the chance-best card), plus solve times.

Usage::

    uv run python scripts/two_handed/chance_endgames.py --tricks 3 4 5 6 --positions 100 --jobs 10
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cardsim.core.cards import iter_bits, mask_of
from cardsim.games.euchre.two_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.chance import ChanceSolver
from cardsim.games.euchre.two_handed.dd import make_solver
from cardsim.games.euchre.two_handed.game import Phase, TwoHandedEuchre


def position(game: TwoHandedEuchre, seed: int, tricks_left: int):
    """Play a heuristic hand from ``seed`` until ``tricks_left`` tricks remain.

    Returns
    -------
    TwoHandedState or None
        The position, or None if nobody called or the hand ended first.
    """
    rng = np.random.default_rng(seed)
    st = game.new_state(rng)
    agent = HeuristicAgent()
    while st.phase in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
        st = game.apply(st, agent.act(game, st, rng))
    if st.phase != Phase.PLAY:
        return None
    target = 24 - 2 * tricks_left + seed % 2
    while st.phase == Phase.PLAY and st.played.bit_count() < target:
        st = game.apply(st, agent.act(game, st, rng))
    return st if st.phase == Phase.PLAY else None


def analyse(seed: int, tricks_left: int, max_layouts: int) -> dict | None:
    """Compare the two face-down models at one position.

    Returns
    -------
    dict or None
        Per-position results, or None if the position has no real decision (one legal
        card, or no face-down card left).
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
    n_layouts = math.factorial(len(slots))

    clair = {c: 0.0 for c in legal}
    chance = {c: 0.0 for c in legal}
    t_dd = t_chance = 0.0
    nodes = 0
    for combo in hands:
        opp = mask_of(combo)
        rest = list(iter_bits(unknown & ~opp))
        if n_layouts <= max_layouts:
            layouts = list(itertools.permutations(rest))
        else:
            layouts = [tuple(int(c) for c in rng.permutation(rest)) for _ in range(max_layouts)]
        t0 = time.perf_counter()
        for perm in layouts:
            world = game._assign(st, player, opp, slots, list(perm))
            for c, tricks in make_solver(world).action_values().items():
                clair[c] += sign * game.config.caller_value(tricks) / len(layouts)
        t1 = time.perf_counter()
        solver = ChanceSolver(game, game._assign(st, player, opp, slots, rest))
        for c, v in solver.action_values().items():
            chance[c] += sign * v
        t_chance += time.perf_counter() - t1
        t_dd += t1 - t0
        nodes += solver.nodes
    n = len(hands)
    clair = {c: v / n for c, v in clair.items()}
    chance = {c: v / n for c, v in chance.items()}
    best_chance = max(legal, key=lambda c: chance[c])
    best_clair = max(legal, key=lambda c: clair[c])
    return {
        "seed": seed,
        "tricks_left": tricks_left,
        "mid_trick": bool(st.trick),
        "hidden": len(slots),
        "opp_hands": n,
        "layouts": min(n_layouts, max_layouts),
        "legal": len(legal),
        "regret": chance[best_chance] - chance[best_clair],
        "bias": clair[best_chance] - chance[best_chance],
        "value_chance": chance[best_chance],
        "value_clair": clair[best_clair],
        "t_chance": t_chance,
        "t_dd": t_dd,
        "chance_nodes": nodes,
    }


def main() -> None:
    """Run the positions and print a summary per number of tricks left."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tricks", type=int, nargs="+", default=[3, 4, 5, 6])
    ap.add_argument("--positions", type=int, default=100, help="seeds tried per T")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-layouts", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=None, help="write per-position results as JSON")
    args = ap.parse_args()

    tasks = [(args.seed + i, t) for t in args.tricks for i in range(args.positions)]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(analyse, [s for s, _ in tasks], [t for _, t in tasks],
                           [args.max_layouts] * len(tasks)))  # fmt: skip
    rows = [r for r in rows if r is not None]

    print(f"{'T':>3}{'n':>5}{'hidden':>8}{'hands':>7}{'differ':>8}{'regret':>16}"
          f"{'max regret':>11}{'bias':>16}{'chance s':>10}{'DD s':>8}")  # fmt: skip
    for t in args.tricks:
        rs = [r for r in rows if r["tricks_left"] == t]
        if not rs:
            continue
        reg = np.array([r["regret"] for r in rs])
        bias = np.array([r["bias"] for r in rs])
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")  # noqa: E731
        print(f"{t:>3}{len(rs):>5}{np.mean([r['hidden'] for r in rs]):8.1f}"
              f"{np.mean([r['opp_hands'] for r in rs]):7.1f}{np.mean(reg > 1e-9):8.1%}"
              f"{reg.mean():9.4f} ± {se(reg):.3f}{reg.max():11.3f}"
              f"{bias.mean():+9.4f} ± {se(bias):.3f}"
              f"{np.median([r['t_chance'] for r in rs]):10.3f}"
              f"{np.median([r['t_dd'] for r in rs]):8.3f}")  # fmt: skip
    print(
        "\ndiffer: share of positions where the clairvoyant card is worse under the chance"
        " model. regret/bias in points per decision (mean ± SE); times are medians"
        " per position."
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    main()
