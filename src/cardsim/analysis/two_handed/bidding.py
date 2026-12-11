"""Bid evaluation for two-handed euchre: whether to call a suit or pass.

For each world consistent with the bidder's view, every option is valued with the
double-dummy solver. Calling suit ``s`` means the bidder is the caller with ``s`` as
trump. Passing hands the choice to the dealer, so its value depends on how the dealer is
assumed to choose; see ``pass_mode`` in :func:`evaluate_bid`.

Every metric is reported from the bidder's side: ``ev`` is the bidder's net points
(points scored minus points conceded). ``make``, ``march``, ``euchred`` and
``caller_tricks`` describe the *caller* of that option: the bidder for a suit, and the
dealer for ``pass``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from cardsim.games.euchre.rules import SUIT_NAMES
from cardsim.games.euchre.two_handed.agents import (
    COUNT_THRESHOLD,
    SUIT_RULES,
    call_count,
    pick_suit,
    suit_strength,
)
from cardsim.games.euchre.two_handed.dd import make_solver, play_metrics, with_call
from cardsim.games.euchre.two_handed.game import (
    CALL_BASE,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedState,
)
from cardsim.solvers.pimc import ActionStats, PIMCResult, pimc

__all__ = ["PASS_MODES", "BidEvaluation", "evaluate_bid", "option_name"]

PASS_MODES = ("heuristic", "omniscient", "nested")
"""tuple of str: Supported models of the dealer's choice after a pass."""

PASS_MODE_NOTES = {
    "heuristic": (
        "pass value assumes the dealer picks trump by a visible-card suit rule ({rule}); "
        "a stronger dealer would make passing look worse"
    ),
    "omniscient": (
        "pass value lets the dealer pick the best suit for the actual deal, seeing every "
        "card; this biases the result against passing"
    ),
    "nested": (
        "pass value has the dealer pick trump by an inner PIMC from the dealer's own view; "
        "closest to real play, but noisy with few inner samples"
    ),
}

GENERAL_NOTES = (
    "after the bid both sides are assumed to play double-dummy (PIMC strategy fusion), "
    "which tends to overstate play quality",
    "worlds are uniform over the hidden cards: no inference from the opponent's actions",
)

_ZERO = {"ev": 0.0, "make": 0.0, "march": 0.0, "euchred": 0.0, "caller_tricks": 0.0}


def option_name(action: int) -> str:
    """Return the record label of a bid action.

    Parameters
    ----------
    action : int
        ``CALL_BASE + suit`` or ``PASS``.

    Returns
    -------
    str
        A suit name such as ``"hearts"``, or ``"pass"``.
    """
    return "pass" if action == PASS else SUIT_NAMES[action - CALL_BASE]


@dataclass(frozen=True)
class BidEvaluation:
    """Result of :func:`evaluate_bid`.

    Parameters
    ----------
    player : int
        Bidder seat.
    role : str
        ``"non_dealer"`` or ``"dealer_stuck"``.
    pass_mode : str
        Dealer model used to value ``pass`` (see :data:`PASS_MODES`).
    result : PIMCResult
        Per-option statistics; actions are ``CALL_BASE + suit`` and ``PASS``.
    notes : tuple of str
        Known biases of this evaluation.
    """

    player: int
    role: str
    pass_mode: str
    result: PIMCResult
    notes: tuple[str, ...]

    @property
    def options(self) -> dict[str, ActionStats]:
        """Return statistics keyed by option label (``"hearts"``, ``"pass"``, ...)."""
        return {option_name(a.action): a for a in self.result.actions}

    def best(self, metric: str = "ev") -> str:
        """Return the label of the option with the highest mean ``metric``.

        Parameters
        ----------
        metric : str, default "ev"
            Metric to maximize.

        Returns
        -------
        str
            Option label.
        """
        return option_name(self.result.best(metric).action)

    def to_dict(self) -> dict[str, Any]:
        """Return the evaluation as a JSON-serializable dict.

        Returns
        -------
        dict
            Bidder, role, pass mode, world counts, ``best`` option, per-option metric
            summaries and bias notes.
        """
        return {
            "player": self.player,
            "role": self.role,
            "pass_mode": self.pass_mode,
            "mode": self.result.mode,
            "n_worlds": self.result.n_worlds,
            "total_worlds": self.result.total_worlds,
            "best": self.best(),
            "options": {
                name: {k: v.to_dict() for k, v in a.metrics.items()}
                for name, a in self.options.items()
            },
            "notes": list(self.notes),
        }


class _WorldSolver:
    """Caches double-dummy trick counts for one world, keyed by ``(trump, caller)``."""

    def __init__(self, game: TwoHandedEuchre, world: TwoHandedState, backend: str) -> None:
        self.game, self.world, self.backend = game, world, backend
        self._cache: dict[tuple[int, int], int] = {}

    def tricks(self, trump: int, caller: int) -> int:
        key = (trump, caller)
        if key not in self._cache:
            st = with_call(self.game, self.world, trump, caller)
            self._cache[key] = make_solver(st, self.backend).caller_tricks()
        return self._cache[key]

    def net(self, trump: int, caller: int) -> int:
        return self.game.config.caller_value(self.tricks(trump, caller))


def _call_metrics(game: TwoHandedEuchre, ws: _WorldSolver, caller: int, player: int, s: int):
    return play_metrics(game, caller, player, ws.tricks(s, caller)).to_dict()


def evaluate_bid(
    game: TwoHandedEuchre,
    state: TwoHandedState,
    player: int | None = None,
    *,
    pass_mode: str = "heuristic",
    mode: str = "auto",
    n_samples: int = 200,
    max_exhaustive: int = 2000,
    nested_samples: int = 30,
    call_threshold: float = 6.0,
    suit_rule: str = "linear",
    backend: str = "numba",
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> BidEvaluation:
    """Value every bid option for the player to act.

    Parameters
    ----------
    game : TwoHandedEuchre
        Game.
    state : TwoHandedState
        Bidding-phase state (``BID_NON_DEALER`` or ``BID_DEALER``).
    player : int, optional
        Bidder; must be the player to act (the default).
    pass_mode : {"heuristic", "omniscient", "nested"}, default "heuristic"
        How the dealer picks trump after the non-dealer passes:

        * ``"heuristic"``: the suit picked by ``suit_rule`` from the dealer's visible
          cards (:func:`~cardsim.games.euchre.two_handed.agents.pick_suit`).
        * ``"omniscient"``: the double-dummy best suit for the actual world. Biased
          against passing.
        * ``"nested"``: the best suit by an inner PIMC of ``nested_samples`` worlds
          from the dealer's view. Expensive.

        Ignored when the bidder is the dealer.
    mode : {"auto", "sample", "exhaustive"}, default "auto"
        World generation (see :func:`cardsim.solvers.pimc.pimc`).
    n_samples : int, default 200
        Worlds to sample.
    max_exhaustive : int, default 2000
        Largest world count enumerated in ``"auto"`` mode.
    nested_samples : int, default 30
        Inner worlds per outer world when ``pass_mode="nested"``.
    call_threshold : float, default 6.0
        Without stick-the-dealer, a heuristic dealer with ``suit_rule="strength"``
        passes below this strength (with ``"linear"``, below a count of 11).
    suit_rule : {"linear", "strength"}, default "linear"
        The heuristic dealer's suit rule
        (:data:`~cardsim.games.euchre.two_handed.agents.SUIT_RULES`); ``"strength"`` reproduces
        studies from before 2026-12-06.
    backend : {"numba", "python"}, default "numba"
        Double-dummy solver backend.
    rng : numpy.random.Generator, optional
        Random source.
    seed : int, optional
        Seed used when ``rng`` is not given.

    Returns
    -------
    BidEvaluation
        Per-option statistics and bias notes.

    Raises
    ------
    ValueError
        If ``state`` is not a bidding state, ``player`` is not to act, or
        ``pass_mode`` is unknown.
    """
    if state.phase not in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
        raise ValueError("evaluate_bid needs a bidding-phase state")
    if player is None:
        player = state.to_act
    if player != state.to_act:
        raise ValueError("player must be the seat to act")
    if pass_mode not in PASS_MODES:
        raise ValueError(f"pass_mode must be one of {PASS_MODES}")
    if suit_rule not in SUIT_RULES:
        raise ValueError(f"suit_rule must be one of {SUIT_RULES}")
    if rng is None:
        rng = np.random.default_rng(seed)

    cfg = game.config
    role = "non_dealer" if state.phase == Phase.BID_NON_DEALER else "dealer_stuck"
    dealer = state.dealer
    legal = game.legal_actions(state)
    can_pass = PASS in legal
    stuck = cfg.stick_the_dealer

    def dealer_choice(world: TwoHandedState, ws: _WorldSolver) -> int | None:
        if pass_mode == "heuristic":
            best = pick_suit(world, dealer, "dealer", suit_rule)
            if stuck:
                return best
            if suit_rule == "strength":
                return best if suit_strength(world, dealer, best) >= call_threshold else None
            return best if call_count(world, dealer, best) >= COUNT_THRESHOLD else None
        if pass_mode == "omniscient":
            nets = [ws.net(s, dealer) for s in range(4)]
            best = int(np.argmax(nets))
            return best if stuck or nets[best] >= 0 else None
        dealer_view = replace(world, phase=Phase.BID_DEALER, to_act=dealer)

        def inner(w: TwoHandedState) -> dict[int, dict[str, float]]:
            iws = _WorldSolver(game, w, backend)
            return {CALL_BASE + s: {"ev": float(iws.net(s, dealer))} for s in range(4)}

        res = pimc(game, dealer_view, dealer, inner, mode="sample", n_samples=nested_samples,
                   rng=rng)  # fmt: skip
        means = [res.actions[s].metrics["ev"].mean for s in range(4)]
        best = int(np.argmax(means))
        return best if stuck or means[best] >= 0 else None

    def evaluate(world: TwoHandedState) -> dict[int, dict[str, float]]:
        ws = _WorldSolver(game, world, backend)
        out = {CALL_BASE + s: _call_metrics(game, ws, player, player, s) for s in range(4)}
        if can_pass:
            if role == "dealer_stuck":
                out[PASS] = dict(_ZERO)  # the dealer passing too voids the hand
            else:
                choice = dealer_choice(world, ws)
                out[PASS] = (
                    dict(_ZERO)
                    if choice is None
                    else _call_metrics(game, ws, dealer, player, choice)
                )
        return out

    result = pimc(game, state, player, evaluate, mode=mode, n_samples=n_samples,
                  max_exhaustive=max_exhaustive, rng=rng)  # fmt: skip
    notes = GENERAL_NOTES
    if can_pass and role == "non_dealer":
        rule = "linear suit rule" if suit_rule == "linear" else "suit_strength"
        notes = (PASS_MODE_NOTES[pass_mode].format(rule=rule), *GENERAL_NOTES)
    return BidEvaluation(player, role, pass_mode if role == "non_dealer" else "", result, notes)
