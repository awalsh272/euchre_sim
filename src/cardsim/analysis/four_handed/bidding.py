"""Bid and discard evaluation for four-handed euchre via PIMC and double-dummy play.

For every world consistent with the bidder's view (:meth:`FourHandedEuchre.determinize`),
each bid is valued by double-dummy play of the contract it leads to:

* ordering up or naming a suit (alone or not): the contract as named, the dealer
  discarding by :func:`~cardsim.games.euchre.four_handed.agents.choose_discard`;
* passing: the rest of the bidding, every seat including the bidder's later turns, then
  the contract it reaches (no score if everyone passes without stick-the-dealer). With
  ``pass_mode="cfr"`` (the default) the other seats bid by the shipped CFR policy
  (:func:`~cardsim.games.euchre.four_handed.cfr_bidding.bid_distribution`), and a pass
  is worth the probability-weighted average over every way the bidding can go on
  (branches under 0.1% are dropped); with ``"heuristic"`` they bid as
  :class:`HeuristicAgent` would.

A dealer's discard is valued the same way, one contract per legal discard.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from cardsim.games.euchre.four_handed.agents import HeuristicAgent, choose_discard
from cardsim.games.euchre.four_handed.cfr_bidding import bid_distribution
from cardsim.games.euchre.four_handed.dd import make_solver, play_metrics, with_call
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    ORDER_ALONE,
    ORDER_UP,
    PASS,
    FourHandedEuchre,
    FourHandedState,
    Phase,
)
from cardsim.games.euchre.four_handed.tracker import bid_name
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.solvers.pimc import ActionStats, PIMCResult, pimc

__all__ = [
    "BID_NOTES",
    "PASS_MODES",
    "PASS_NOTES",
    "BidEvaluation",
    "evaluate_bid",
    "evaluate_discard",
]

PASS_MODES = ("cfr", "heuristic")
"""tuple of str: how the bidding goes on after a pass (see the module docstring)."""

_PLAY_NOTE = ("double-dummy play: every seat plays as if it saw all the cards, which "
              "flatters both sides alike but most of all hands that need finesses "
              "(strategy fusion)")  # fmt: skip
_WORLDS_NOTE = "worlds are uniform: they use no inference from the other seats' passes"
PASS_NOTES = {
    "cfr": "a pass is valued with the remaining bids made by the trained CFR bidder (the "
    "bots' bidding), your own later bids included, averaged over its mixed choices",
    "heuristic": "a pass is valued with the remaining bids made by the heuristic bot (point "
    "count), your own later bids included",
}
"""dict: pass mode -> the note on how a pass is valued."""

BID_NOTES = (_PLAY_NOTE, PASS_NOTES["heuristic"], _WORLDS_NOTE)
"""tuple of str: the notes of a heuristic-pass bid evaluation (kept for callers)."""

_FLOOR = 1e-3

_ZERO = {"ev": 0.0, "make": 0.0, "march": 0.0, "euchred": 0.0, "maker_tricks": 0.0, "win": 0.0}


def _contract_metrics(game: FourHandedEuchre, state: FourHandedState, player: int,
                      backend: str) -> dict[str, float]:  # fmt: skip
    if state.phase == Phase.DONE:  # everyone passed
        return dict(_ZERO)
    tricks = make_solver(state, backend).maker_tricks()
    m = play_metrics(game, state.maker, state.alone, player, tricks).to_dict()
    m["win"] = float(m["ev"] > 0)
    return m


def _finish_bidding(game: FourHandedEuchre, state: FourHandedState) -> FourHandedState:
    bot = HeuristicAgent()
    while state.phase in (Phase.BID_R1, Phase.BID_R2, Phase.DISCARD):
        state = game.apply(state, bot.act(game, state, None))  # type: ignore[arg-type]
    return state


def _cfr_branches(game: FourHandedEuchre, state: FourHandedState, prob: float,
                  out: list[tuple[float, FourHandedState]]) -> None:  # fmt: skip
    """Append ``(probability, state after bidding)`` for every way the CFR bids go on."""
    if state.phase in (Phase.BID_R1, Phase.BID_R2):
        for a, p in bid_distribution(game, state)[0]:
            if prob * p >= _FLOOR:
                _cfr_branches(game, game.apply(state, a), prob * p, out)
        return
    while state.phase == Phase.DISCARD:
        d = choose_discard(state.hands[state.dealer], state.trump, state.upcard)
        state = game.apply(state, d)
    out.append((prob, state))


def _pass_metrics(game: FourHandedEuchre, state: FourHandedState, player: int,
                  backend: str, pass_mode: str) -> dict[str, float]:  # fmt: skip
    """Metrics of a pass: the contract the rest of the bidding reaches."""
    if pass_mode == "heuristic":
        return _contract_metrics(game, _finish_bidding(game, state), player, backend)
    branches: list[tuple[float, FourHandedState]] = []
    _cfr_branches(game, state, 1.0, branches)
    total = sum(p for p, _ in branches)
    out = dict.fromkeys(_ZERO, 0.0)
    for p, after in branches:
        for k, v in _contract_metrics(game, after, player, backend).items():
            out[k] += p / total * v
    return out


def _bid_values(game: FourHandedEuchre, world: FourHandedState, player: int,
                backend: str,
                pass_mode: str = "heuristic") -> dict[int, dict[str, float]]:  # fmt: skip
    out = {}
    up_suit = EUCHRE_SPEC.suit(world.upcard)
    for a in game.legal_actions(world):
        if a == PASS:
            out[a] = _pass_metrics(game, game.apply(world, PASS), player, backend, pass_mode)
            continue
        elif a in (ORDER_UP, ORDER_ALONE):
            after = with_call(game, world, up_suit, player, alone=a == ORDER_ALONE)
        else:
            alone = a >= CALL_ALONE_BASE
            trump = a - (CALL_ALONE_BASE if alone else CALL_BASE)
            after = with_call(game, world, trump, player, alone=alone)
        out[a] = _contract_metrics(game, after, player, backend)
    return out


def _discard_values(game: FourHandedEuchre, world: FourHandedState, player: int,
                    backend: str) -> dict[int, dict[str, float]]:  # fmt: skip
    return {c: _contract_metrics(game, game.apply(world, c), player, backend)
            for c in game.legal_actions(world)}  # fmt: skip


@dataclass(frozen=True)
class BidEvaluation:
    """Result of :func:`evaluate_bid` or :func:`evaluate_discard`.

    Parameters
    ----------
    player : int
        Deciding seat.
    result : PIMCResult
        Per-option statistics: ``ev`` (the player's side's net points), ``win`` (1 when
        that side scores the hand), ``make``,
        ``march``, ``euchred`` and ``maker_tricks`` (of whichever side makes trump).
    names : dict of int to str
        Action -> option name (bid text, or a card name for a discard).
    notes : tuple of str
        Known biases.
    """

    player: int
    result: PIMCResult
    names: dict[int, str]
    notes: tuple[str, ...]

    @property
    def options(self) -> dict[str, ActionStats]:
        """dict: Option name -> statistics."""
        return {self.names[a.action]: a for a in self.result.actions}

    def best(self, metric: str = "ev") -> str:
        """Return the name of the option with the highest mean ``metric``.

        Parameters
        ----------
        metric : str, default "ev"
            Metric to maximize.

        Returns
        -------
        str
            Option name.
        """
        return self.names[self.result.best(metric).action]

    def to_dict(self) -> dict[str, Any]:
        """Return the evaluation as a JSON-serializable dict.

        Returns
        -------
        dict
            ``best``, per-option metric summaries, world counts and notes.
        """
        return {"player": self.player, "best": self.best(), "n_worlds": self.result.n_worlds,
                "options": {n: {k: v.to_dict() for k, v in a.metrics.items()}
                            for n, a in self.options.items()},
                "notes": list(self.notes)}  # fmt: skip


def evaluate_bid(
    game: FourHandedEuchre,
    state: FourHandedState,
    *,
    pass_mode: str = "cfr",
    n_samples: int = 200,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    backend: str = "numba",
) -> BidEvaluation:
    """Value every legal bid of the seat to act.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    state : FourHandedState
        A round-1 or round-2 bidding state.
    pass_mode : {"cfr", "heuristic"}, default "cfr"
        How the bidding goes on after a pass (see the module docstring): the trained
        CFR bidder (the four-handed bots' default) or the point count.
    n_samples : int, default 200
        Worlds to sample.
    seed : int, optional
        Seed used when ``rng`` is not given.
    rng : numpy.random.Generator, optional
        Random source.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend.

    Returns
    -------
    BidEvaluation
        Per-bid statistics.

    Raises
    ------
    ValueError
        If ``state`` is not a bidding state or ``pass_mode`` is unknown.
    """
    if state.phase not in (Phase.BID_R1, Phase.BID_R2):
        raise ValueError("evaluate_bid needs a bidding state")
    if pass_mode not in PASS_MODES:
        raise ValueError(f"pass_mode must be one of {PASS_MODES}")
    p = state.to_act
    evaluate = partial(_bid_values, game, player=p, backend=backend, pass_mode=pass_mode)
    result = pimc(game, state, p, evaluate, mode="sample", n_samples=n_samples, rng=rng,
                  seed=seed)  # fmt: skip
    names = {a: bid_name(a) for a in game.legal_actions(state)}
    return BidEvaluation(p, result, names, (_PLAY_NOTE, PASS_NOTES[pass_mode], _WORLDS_NOTE))


def evaluate_discard(
    game: FourHandedEuchre,
    state: FourHandedState,
    *,
    n_samples: int = 200,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    backend: str = "numba",
) -> BidEvaluation:
    """Value every legal discard of the dealer.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    state : FourHandedState
        A discard-phase state.
    n_samples : int, default 200
        Worlds to sample.
    seed : int, optional
        Seed used when ``rng`` is not given.
    rng : numpy.random.Generator, optional
        Random source.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend.

    Returns
    -------
    BidEvaluation
        Per-card statistics (option names are card names).

    Raises
    ------
    ValueError
        If ``state`` is not the discard phase.
    """
    if state.phase != Phase.DISCARD:
        raise ValueError("evaluate_discard needs a discard-phase state")
    p = state.dealer
    evaluate = partial(_discard_values, game, player=p, backend=backend)
    result = pimc(game, state, p, evaluate, mode="sample", n_samples=n_samples, rng=rng,
                  seed=seed)  # fmt: skip
    names = {a: EUCHRE_SPEC.name(a) for a in game.legal_actions(state)}
    return BidEvaluation(p, result, names, (_PLAY_NOTE, _WORLDS_NOTE))
