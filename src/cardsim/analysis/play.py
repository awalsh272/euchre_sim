"""Card-play recommendations for two-handed euchre via PIMC and double-dummy solving."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from cardsim.core.cards import popcount
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables
from cardsim.games.euchre.two_handed.dd import evaluate_play
from cardsim.games.euchre.two_handed.game import Phase, TwoHandedEuchre, TwoHandedState
from cardsim.solvers.pimc import ActionStats, PIMCResult, pimc

__all__ = ["PlayRecommendation", "recommend_play"]

PLAY_NOTES = (
    "PIMC assumes hidden cards are revealed after this play (strategy fusion), so EVs "
    "are optimistic, most of all early in the hand",
    "worlds respect suits the opponent has shown out of, but no other inference",
)

WEIGHTED_PLAY_NOTES = (
    PLAY_NOTES[0],
    "worlds respect suits the opponent has shown out of, and weight the opponent's "
    "trumps by how they bid",
)


@dataclass(frozen=True)
class PlayRecommendation:
    """Result of :func:`recommend_play`.

    Parameters
    ----------
    player : int
        Seat to play.
    result : PIMCResult
        Per-card statistics (``ev`` is the player's net points; ``make``, ``march``,
        ``euchred`` and ``caller_tricks`` describe the caller).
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
            "notes": list(PLAY_NOTES),
        }


def recommend_play(
    game: TwoHandedEuchre,
    state: TwoHandedState,
    player: int | None = None,
    *,
    mode: str = "auto",
    n_samples: int = 200,
    max_exhaustive: int = 2000,
    backend: str = "numba",
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    trump_weight: float | None = None,
) -> PlayRecommendation:
    """Value every legal card for the player to act.

    Parameters
    ----------
    game : TwoHandedEuchre
        Game.
    state : TwoHandedState
        Play-phase state.
    player : int, optional
        Seat to play; must be the player to act (the default).
    mode : {"auto", "sample", "exhaustive"}, default "auto"
        World generation (see :func:`cardsim.solvers.pimc.pimc`).
    n_samples : int, default 200
        Worlds to sample.
    max_exhaustive : int, default 2000
        Largest world count enumerated in ``"auto"`` mode.
    backend : {"numba", "python"}, default "numba"
        Double-dummy solver backend.
    rng : numpy.random.Generator, optional
        Random source.
    seed : int, optional
        Seed used when ``rng`` is not given.
    trump_weight : float, optional
        Weight each world by ``trump_weight`` to the power of the trumps in the
        opponent's hand (sampled worlds are drawn from that distribution with
        :meth:`TwoHandedEuchre.determinize_trump_weighted`; enumerated worlds are
        weighted). ``None`` (the default) samples uniformly, as before. See
        :data:`cardsim.analysis.two_handed.play_features.TRUMP_WEIGHTS` for values by bid.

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
    evaluate = partial(evaluate_play, game, player=player, backend=backend)
    if trump_weight is None:
        result = pimc(game, state, player, evaluate, mode=mode, n_samples=n_samples,
                      max_exhaustive=max_exhaustive, rng=rng, seed=seed)  # fmt: skip
        return PlayRecommendation(player, result, PLAY_NOTES)
    opp, trump_mask = 1 - player, trump_tables(state.trump).trump_mask

    def sample_world(r: np.random.Generator) -> TwoHandedState:
        return game.determinize_trump_weighted(state, player, r, trump_weight)

    def world_weight(world: TwoHandedState) -> float:
        return trump_weight ** popcount(world.hands[opp] & trump_mask)

    result = pimc(game, state, player, evaluate, mode=mode, n_samples=n_samples,
                  max_exhaustive=max_exhaustive, rng=rng, seed=seed,
                  sample_world=sample_world, world_weight=world_weight)  # fmt: skip
    return PlayRecommendation(player, result, WEIGHTED_PLAY_NOTES)
