"""Perfect Information Monte Carlo (PIMC) over a game's hidden cards.

PIMC values each action by averaging a perfect-information evaluation over worlds
that are consistent with what the deciding player can see. Worlds are either sampled
uniformly with :meth:`Game.determinize` or, when there are few enough of them,
enumerated exhaustively (the game must then provide ``count_worlds`` and
``enumerate_worlds``).

PIMC assumes the hidden cards will be revealed before the remaining decisions, so its
play values are optimistic ("strategy fusion"). It also ignores any inference about
hidden cards from the opponent's earlier actions beyond what the game's
determinization already encodes, unless the caller supplies a non-uniform world
distribution (``sample_world`` and ``world_weight``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cardsim.core.game import Game

__all__ = ["ActionStats", "MetricStats", "PIMCResult", "pimc"]

_MODES = ("auto", "sample", "exhaustive")

EvaluateActions = Callable[[Any], dict[int, dict[str, float]]]
"""Type of the per-world evaluator: ``world -> {action: {metric: value}}``."""


@dataclass(frozen=True)
class MetricStats:
    """Summary of one metric for one action across worlds.

    Parameters
    ----------
    mean : float
        Mean over the evaluated worlds.
    std : float
        Standard deviation across worlds (population form).
    std_err : float
        Standard error of ``mean``: ``std / sqrt(n - 1)`` when sampling, and 0 when
        every world was enumerated (the mean is then exact).
    n : int
        Number of worlds the metric was evaluated in.
    """

    mean: float
    std: float
    std_err: float
    n: int

    def ci95(self) -> tuple[float, float]:
        """Return a normal-approximation 95% confidence interval for the mean.

        Returns
        -------
        tuple of float
            ``(low, high)``.
        """
        half = 1.96 * self.std_err
        return (self.mean - half, self.mean + half)

    def to_dict(self) -> dict[str, float | int]:
        """Return the summary as a plain dict.

        Returns
        -------
        dict
            ``mean``, ``std``, ``std_err`` and ``n``.
        """
        return {"mean": self.mean, "std": self.std, "std_err": self.std_err, "n": self.n}


@dataclass(frozen=True)
class ActionStats:
    """PIMC statistics for one action.

    Parameters
    ----------
    action : int
        Action id.
    name : str
        Human-readable action label.
    metrics : dict of str to MetricStats
        Statistics per metric name.
    """

    action: int
    name: str
    metrics: dict[str, MetricStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the statistics as a plain dict.

        Returns
        -------
        dict
            ``action``, ``name`` and ``metrics`` (metric name to its summary dict).
        """
        return {
            "action": self.action,
            "name": self.name,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }


@dataclass(frozen=True)
class PIMCResult:
    """Result of a PIMC evaluation.

    Parameters
    ----------
    player : int
        Deciding seat.
    mode : str
        ``"sample"`` or ``"exhaustive"`` (the mode actually used).
    n_worlds : int
        Worlds evaluated.
    total_worlds : int or None
        Worlds consistent with the observation, if the game can count them.
    actions : tuple of ActionStats
        Per-action statistics, in action order.
    """

    player: int
    mode: str
    n_worlds: int
    total_worlds: int | None
    actions: tuple[ActionStats, ...]

    def best(self, metric: str = "ev") -> ActionStats:
        """Return the action with the highest mean ``metric``.

        Parameters
        ----------
        metric : str, default "ev"
            Metric to maximize.

        Returns
        -------
        ActionStats
            The best action (ties go to the lowest action id).
        """
        return max(self.actions, key=lambda a: (a.metrics[metric].mean, -a.action))

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-serializable dict.

        Returns
        -------
        dict
            All fields, with actions as a list of dicts.
        """
        return {
            "player": self.player,
            "mode": self.mode,
            "n_worlds": self.n_worlds,
            "total_worlds": self.total_worlds,
            "actions": [a.to_dict() for a in self.actions],
        }


class _Accumulator:
    """Running sums per ``(action, metric)``."""

    def __init__(self) -> None:
        self.sums: dict[int, dict[str, list[float]]] = {}

    def add(self, values: dict[int, dict[str, float]]) -> None:
        for action, metrics in values.items():
            per = self.sums.setdefault(action, {})
            for name, v in metrics.items():
                s = per.setdefault(name, [0.0, 0.0, 0])
                s[0] += v
                s[1] += v * v
                s[2] += 1

    def stats(self, exact: bool) -> dict[int, dict[str, MetricStats]]:
        out: dict[int, dict[str, MetricStats]] = {}
        for action, per in self.sums.items():
            out[action] = {}
            for name, (s, ss, n) in per.items():
                mean = s / n
                var = max(ss / n - mean * mean, 0.0)
                std = math.sqrt(var)
                if exact:
                    se = 0.0
                elif n > 1:
                    se = std / math.sqrt(n - 1)
                else:
                    se = math.inf
                out[action][name] = MetricStats(mean, std, se, n)
        return out


class _WeightedAccumulator:
    """Weighted running sums per ``(action, metric)`` (for weighted enumerated worlds)."""

    def __init__(self) -> None:
        self.sums: dict[int, dict[str, list[float]]] = {}

    def add(self, values: dict[int, dict[str, float]], weight: float) -> None:
        for action, metrics in values.items():
            per = self.sums.setdefault(action, {})
            for name, v in metrics.items():
                s = per.setdefault(name, [0.0, 0.0, 0.0, 0])
                s[0] += weight * v
                s[1] += weight * v * v
                s[2] += weight
                s[3] += 1

    def stats(self) -> dict[int, dict[str, MetricStats]]:
        out: dict[int, dict[str, MetricStats]] = {}
        for action, per in self.sums.items():
            out[action] = {}
            for name, (s, ss, total, n) in per.items():
                mean = s / total
                std = math.sqrt(max(ss / total - mean * mean, 0.0))
                out[action][name] = MetricStats(mean, std, 0.0, n)
        return out


def pimc(
    game: Game,
    state: Any,
    player: int,
    evaluate_actions: EvaluateActions,
    *,
    mode: str = "auto",
    n_samples: int = 200,
    max_exhaustive: int = 2000,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    sample_world: Callable[[np.random.Generator], Any] | None = None,
    world_weight: Callable[[Any], float] | None = None,
) -> PIMCResult:
    """Evaluate ``player``'s actions by averaging over consistent worlds.

    Parameters
    ----------
    game : Game
        Game. Exhaustive mode needs ``count_worlds(state, player)`` and
        ``enumerate_worlds(state, player)`` methods.
    state : Any
        True state; only what ``player`` observes is used to build worlds.
    player : int
        Deciding seat.
    evaluate_actions : callable
        ``evaluate_actions(world) -> {action: {metric: value}}`` for one fully known
        world.
    mode : {"auto", "sample", "exhaustive"}, default "auto"
        ``"auto"`` enumerates when the world count is at most ``max_exhaustive``
        and samples otherwise.
    n_samples : int, default 200
        Worlds to sample in sample mode.
    max_exhaustive : int, default 2000
        Largest world count that ``"auto"`` enumerates.
    rng : numpy.random.Generator, optional
        Random source for sampling.
    seed : int, optional
        Seed used to build ``rng`` when it is not given.
    sample_world : callable, optional
        ``sample_world(rng) -> world`` draws one world in sample mode instead of
        ``game.determinize(state, player, rng)``: a non-uniform distribution over the
        consistent worlds (e.g. one conditioned on the bidding). Sampled worlds are
        averaged with equal weight, so they must already follow that distribution.
    world_weight : callable, optional
        ``world_weight(world) -> float``: the relative probability of each enumerated
        world in exhaustive mode (the same distribution ``sample_world`` draws from).
        Means and standard deviations are then weighted; the mean stays exact.

    Returns
    -------
    PIMCResult
        Per-action statistics.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, or exhaustive mode is requested for a game that
        cannot enumerate worlds.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")
    counter = getattr(game, "count_worlds", None)
    enumerator = getattr(game, "enumerate_worlds", None)
    total = counter(state, player) if counter is not None else None

    if mode == "auto":
        can_enumerate = total is not None and enumerator is not None
        mode = "exhaustive" if can_enumerate and total <= max_exhaustive else "sample"
    if mode == "exhaustive" and enumerator is None:
        raise ValueError(f"{game.name} cannot enumerate worlds")

    worlds: Iterable[Any]
    if mode == "exhaustive":
        worlds = enumerator(state, player)
    else:
        if rng is None:
            rng = np.random.default_rng(seed)
        if sample_world is not None:
            worlds = (sample_world(rng) for _ in range(n_samples))
        else:
            worlds = (game.determinize(state, player, rng) for _ in range(n_samples))

    n = 0
    if mode == "exhaustive" and world_weight is not None:
        wacc = _WeightedAccumulator()
        for world in worlds:
            wacc.add(evaluate_actions(world), world_weight(world))
            n += 1
        stats = wacc.stats()
    else:
        acc = _Accumulator()
        for world in worlds:
            acc.add(evaluate_actions(world))
            n += 1
        stats = acc.stats(exact=mode == "exhaustive")
    actions = tuple(ActionStats(a, game.action_name(state, a), stats[a]) for a in sorted(stats))
    return PIMCResult(player=player, mode=mode, n_worlds=n, total_worlds=total, actions=actions)
