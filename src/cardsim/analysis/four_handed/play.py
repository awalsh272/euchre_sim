"""Card-play recommendations for four-handed euchre via PIMC and double-dummy solving."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from cardsim.games.euchre.four_handed.dd import evaluate_play
from cardsim.games.euchre.four_handed.game import FourHandedEuchre, FourHandedState, Phase
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.solvers.pimc import ActionStats, PIMCResult, pimc

__all__ = ["PLAY_NOTES", "WEIGHTED_PLAY_NOTES", "PlayRecommendation", "recommend_play"]

PLAY_NOTES = (
    "PIMC assumes hidden cards are revealed after this play (strategy fusion), so EVs "
    "are optimistic, most of all early in the hand",
    "worlds respect the upcard, the dealer's pick-up and suits each seat has shown out "
    "of, but no inference from the bidding",
)

WEIGHTED_PLAY_NOTES = (
    PLAY_NOTES[0],
    "worlds are weighted by how likely the other seats' bids are with the hands each "
    "world gives them, under the CFR bidding policy (method M3)",
)


@dataclass(frozen=True)
class PlayRecommendation:
    """Result of :func:`recommend_play`.

    Parameters
    ----------
    player : int
        Seat to play.
    result : PIMCResult
        Per-card statistics (``ev`` is the player's side's net points, ``win`` 1 when
        that side scores the hand; ``make``, ``march``, ``euchred`` and ``maker_tricks``
        describe the makers).
    notes : tuple of str
        Known biases.
    """

    player: int
    result: PIMCResult
    notes: tuple[str, ...]

    @property
    def cards(self) -> dict[str, ActionStats]:
        """Return statistics keyed by card name, e.g. ``"JH"``."""
        return {EUCHRE_SPEC.name(a.action): a for a in self.result.actions}

    def best(self, metric: str = "ev") -> str:
        """Return the name of the card with the highest mean ``metric``.

        Parameters
        ----------
        metric : str, default "ev"
            Metric to maximize.

        Returns
        -------
        str
            Card name.
        """
        return EUCHRE_SPEC.name(self.result.best(metric).action)

    def to_dict(self) -> dict[str, Any]:
        """Return the recommendation as a JSON-serializable dict.

        Returns
        -------
        dict
            Player, world counts, ``best`` card, per-card metric summaries and notes.
        """
        return {
            "player": self.player,
            "mode": self.result.mode,
            "n_worlds": self.result.n_worlds,
            "total_worlds": self.result.total_worlds,
            "best": self.best(),
            "cards": {
                name: {k: v.to_dict() for k, v in a.metrics.items()}
                for name, a in self.cards.items()
            },
            "notes": list(self.notes),
        }


def recommend_play(
    game: FourHandedEuchre,
    state: FourHandedState,
    player: int | None = None,
    *,
    mode: str = "auto",
    n_samples: int = 200,
    max_exhaustive: int = 2000,
    backend: str = "numba",
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    world_weight: Callable[[FourHandedState], float] | None = None,
    candidates: int = 8,
) -> PlayRecommendation:
    """Value every legal card for the seat to act.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    state : FourHandedState
        Play-phase state.
    player : int, optional
        Seat to play; must be the seat to act (the default).
    mode : {"auto", "sample", "exhaustive"}, default "auto"
        World generation (see :func:`cardsim.solvers.pimc.pimc`).
    n_samples : int, default 200
        Worlds to sample.
    max_exhaustive : int, default 2000
        Largest world count enumerated in ``"auto"`` mode.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend.
    rng : numpy.random.Generator, optional
        Random source.
    seed : int, optional
        Seed used when ``rng`` is not given.
    world_weight : callable, optional
        Relative likelihood of each world (method M3: how likely the other seats'
        bids are with the hands it gives them). Sampled worlds are drawn by
        :meth:`FourHandedEuchre.determinize` with this weight (``candidates`` uniform
        worlds per world kept); enumerated worlds are weighted. Uniform by default.
    candidates : int, default 8
        Uniform candidates per sampled world when ``world_weight`` is given.

    Returns
    -------
    PlayRecommendation
        Per-card statistics.

    Raises
    ------
    ValueError
        If ``state`` is not in the play phase or ``player`` is not to act.
    """
    if state.phase != Phase.PLAY:
        raise ValueError("recommend_play needs a play-phase state")
    if player is None:
        player = state.to_act
    if player != state.to_act:
        raise ValueError("player must be the seat to act")
    solve = partial(evaluate_play, game, player=player, backend=backend)

    def evaluate(world: FourHandedState) -> dict[int, dict[str, float]]:
        return {a: {**m, "win": float(m["ev"] > 0)} for a, m in solve(world).items()}

    if world_weight is None:
        result = pimc(game, state, player, evaluate, mode=mode, n_samples=n_samples,
                      max_exhaustive=max_exhaustive, rng=rng, seed=seed)  # fmt: skip
        return PlayRecommendation(player, result, PLAY_NOTES)

    def sample_world(r: np.random.Generator) -> FourHandedState:
        return game.determinize(state, player, r, world_weight=world_weight,
                                candidates=candidates)  # fmt: skip

    result = pimc(game, state, player, evaluate, mode=mode, n_samples=n_samples,
                  max_exhaustive=max_exhaustive, rng=rng, seed=seed,
                  sample_world=sample_world, world_weight=world_weight)  # fmt: skip
    return PlayRecommendation(player, result, WEIGHTED_PLAY_NOTES)
