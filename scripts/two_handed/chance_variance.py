"""Phase 0a of the chance-flips work: where does the bid-value spread come from?

For each deal the non-dealer's view is fixed and ``--hands`` opponent hands are drawn
(without replacement from the 495 possible), each with ``--layouts`` random face-down
layouts. Every world is solved double-dummy for the four calls and for a pass (the
dealer then calls its strongest suit by ``suit_strength``, as ``pass_mode="heuristic"``).

A one-way variance split per option gives the spread *between opponent hands*
(``var_hand``) and *between layouts of one hand* (``var_layout``). From those the script
reports the standard error of today's estimator (200 uniform worlds) and of the
stratified one (all 495 hands, one layout each), for each option and for the decision
that matters: the best call minus pass.

Usage::

    uv run python scripts/two_handed/chance_variance.py --deals 200 --hands 40 --layouts 8 --jobs 10
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cardsim.analysis.two_handed.bidding import _WorldSolver
from cardsim.core.cards import iter_bits, mask_of
from cardsim.games.euchre.two_handed.agents import suit_strength
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

OPTIONS = ["clubs", "diamonds", "hearts", "spades", "pass"]
N_HANDS_TOTAL = 495


def deal_values(seed: int, n_hands: int, n_layouts: int) -> np.ndarray:
    """Return ``(n_hands, n_layouts, 5)`` bidder EVs for one deal.

    Parameters
    ----------
    seed : int
        Deal seed (``seed`` also seeds the world draws).
    n_hands : int
        Opponent hands drawn without replacement.
    n_layouts : int
        Face-down layouts per hand.

    Returns
    -------
    numpy.ndarray
        EV of each option (four calls, then pass) in each world.
    """
    game = TwoHandedEuchre()
    rng = np.random.default_rng(seed)
    state = game.new_state(rng)
    bidder, dealer = state.non_dealer, state.dealer
    unknown, k, slots, _ = game._unknown_slots(state, bidder)
    allowed = list(iter_bits(unknown))
    combos = rng.choice(math.comb(len(allowed), k), size=n_hands, replace=False)
    all_hands = _combinations(allowed, k)
    out = np.zeros((n_hands, n_layouts, 5))
    for h, ci in enumerate(combos):
        opp_hand = mask_of(all_hands[int(ci)])
        rest = list(iter_bits(unknown & ~opp_hand))
        for j in range(n_layouts):
            perm = [int(c) for c in rng.permutation(rest)]
            world = game._assign(state, bidder, opp_hand, slots, perm)
            ws = _WorldSolver(game, world, "numba")
            for s in range(4):
                out[h, j, s] = ws.net(s, bidder)
            pick = int(np.argmax([suit_strength(world, dealer, s) for s in range(4)]))
            out[h, j, 4] = -ws.net(pick, dealer)
    return out


def _combinations(items: list[int], k: int) -> list[tuple[int, ...]]:
    import itertools

    return list(itertools.combinations(items, k))


def split(x: np.ndarray) -> tuple[float, float]:
    """One-way random-effects variance split of ``x[hand, layout]``.

    Returns
    -------
    tuple of float
        ``(var_hand, var_layout)``; ``var_hand`` is clipped at 0.
    """
    n_layouts = x.shape[1]
    var_layout = float(np.mean(np.var(x, axis=1, ddof=1)))
    var_means = float(np.var(x.mean(axis=1), ddof=1))
    return max(var_means - var_layout / n_layouts, 0.0), var_layout


def main() -> None:
    """Run the deals and print the variance split."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hands", type=int, default=40)
    ap.add_argument("--layouts", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=None, help="write per-deal results as JSON")
    args = ap.parse_args()

    seeds = [args.seed + i for i in range(args.deals)]
    with ProcessPoolExecutor(args.jobs) as ex:
        values = list(ex.map(deal_values, seeds, [args.hands] * len(seeds),
                             [args.layouts] * len(seeds)))  # fmt: skip

    rows = []
    for seed, v in zip(seeds, values, strict=True):
        means = v.mean(axis=(0, 1))
        best = int(np.argmax(means[:4]))
        series = {name: v[:, :, i] for i, name in enumerate(OPTIONS)}
        series["best_call-pass"] = v[:, :, best] - v[:, :, 4]
        rows.append({name: split(x) for name, x in series.items()} | {"seed": seed})

    print(f"deals {args.deals}, {args.hands} hands x {args.layouts} layouts each\n")
    print(f"{'option':<16}{'var_hand':>9}{'var_layout':>11}{'hand share':>11}"
          f"{'SE now(200)':>12}{'SE strat(495x1)':>16}{'equal-cost gain':>16}")  # fmt: skip
    for name in [*OPTIONS, "best_call-pass"]:
        vh = np.array([r[name][0] for r in rows])
        vl = np.array([r[name][1] for r in rows])
        se_now = np.sqrt((vh + vl) / 200)
        se_strat = np.sqrt(vl / N_HANDS_TOTAL)
        share = vh.mean() / (vh.mean() + vl.mean())
        gain = (vh.mean() + vl.mean()) / vl.mean()
        print(f"{name:<16}{vh.mean():9.3f}{vl.mean():11.3f}{share:11.1%}"
              f"{np.median(se_now):12.3f}{np.median(se_strat):16.3f}{gain:16.2f}")  # fmt: skip
    print(
        "\nSE columns are medians across deals. Equal-cost gain: variance of plain"
        " sampling divided by stratified sampling at the same number of solves."
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    main()
