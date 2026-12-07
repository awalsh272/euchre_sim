"""Four-handed method comparison: the M0-M3 lineup and the deal control variate.

* M0 :class:`~cardsim.games.euchre.four_handed.agents.HeuristicAgent`: point-count
  bidding, rule-based play.
* M1 :class:`~cardsim.games.euchre.four_handed.agents.PIMCAgent`: heuristic bidding,
  PIMC play over uniform worlds.
* M2 :class:`~cardsim.games.euchre.four_handed.agents.CFRBidderAgent`: CFR bidding,
  PIMC play over uniform worlds.
* M3: M2 with card-play worlds weighted by the CFR bidding policy (``worlds="cfr"``).

Bidding-threshold variants of the heuristic (:data:`THRESHOLD_VARIANTS`) test the
bidding pilot's suggestions (``docs/findings/four_handed_pilot.md``) as whole bots,
without changing the bot's defaults.

:func:`dd_deal_value` is the tournament's control variate: side 0's net points when
every seat bids by the heuristic and the hand is played double dummy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cardsim.games.euchre.four_handed.agents import CFRBidderAgent, HeuristicAgent, PIMCAgent
from cardsim.games.euchre.four_handed.dd import make_solver
from cardsim.games.euchre.four_handed.game import FourHandedEuchre, Phase

__all__ = ["THRESHOLD_VARIANTS", "dd_deal_value", "method_agents"]

THRESHOLD_VARIANTS = {
    "H-pilot": HeuristicAgent(order_threshold=10, dealer_order_threshold=9, call_threshold=8,
                              partner_call_threshold=9, dealer_alone_threshold=15),
    "H-mid": HeuristicAgent(order_threshold=11, dealer_order_threshold=10, call_threshold=10,
                            partner_call_threshold=10),
}  # fmt: skip
"""dict: Heuristic bidders with the bidding pilot's thresholds. ``H-pilot``: order up at
10 (dealer 9), call at 8 (dealer's partner 9), dealer alone at 15. ``H-mid``: half-way
from the defaults (12 / 11) to the pilot's, allowing for strategy fusion."""


def method_agents(
    strategy: str | None = None,
    n_worlds: int = 50,
    candidates: int = 8,
    thresholds: bool = True,
) -> dict[str, Any]:
    """Return the methods to compare, by name.

    Parameters
    ----------
    strategy : str, optional
        ``strategy.npz`` of a CFR bidding run; without it M2 and M3 are left out.
    n_worlds : int, default 50
        PIMC worlds per card decision (M1-M3).
    candidates : int, default 8
        Uniform worlds per kept world for M3.
    thresholds : bool, default True
        Also include ``M1-pilot``: PIMC play with the ``H-pilot`` bidder.

    Returns
    -------
    dict
        Name -> agent.
    """
    out: dict[str, Any] = {"M0": HeuristicAgent(), "M1": PIMCAgent(n_worlds=n_worlds)}
    if thresholds:
        out["M1-pilot"] = PIMCAgent(n_worlds=n_worlds, bidder=THRESHOLD_VARIANTS["H-pilot"])
    if strategy:
        out["M2"] = CFRBidderAgent(strategy, n_worlds=n_worlds)
        out["M3"] = CFRBidderAgent(strategy, n_worlds=n_worlds, worlds="cfr",
                                   candidates=candidates)  # fmt: skip
    return out


_BIDDER = HeuristicAgent()


def dd_deal_value(game: FourHandedEuchre, seed: int) -> float:
    """Return side 0's double-dummy net points for deal ``seed`` with heuristic bids.

    The deal is the one :func:`cardsim.core.simulate.play_hand` makes from ``seed``.
    Every seat bids by :class:`HeuristicAgent`; the hand is then solved double dummy.
    By symmetry (a random dealer) its mean over deals is 0, so it can serve as a
    control variate.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    seed : int
        Deal seed.

    Returns
    -------
    float
        Side 0's net points.
    """
    rng = np.random.default_rng(seed)
    state = game.new_state(rng)
    while state.phase in (Phase.BID_R1, Phase.BID_R2, Phase.DISCARD):
        state = game.apply(state, _BIDDER.act(game, state, rng))
    if state.maker < 0:
        return 0.0
    tricks = make_solver(state).maker_tricks()
    v = float(game.config.maker_value(tricks, state.alone))
    return v if state.maker_side == 0 else -v
