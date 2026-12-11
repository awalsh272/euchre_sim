"""External-sampling Monte Carlo CFR for any small extensive-form game.

The solver is game-agnostic: a game exposes the few methods of :class:`CFRGame`
(histories are opaque values, actions are indices ``0 .. n-1`` at each decision).
Chance is sampled once per iteration at the root (:meth:`CFRGame.sample_root`), which
suits games whose only chance event is the deal, such as Kuhn poker or euchre bidding.

* :class:`MCCFR` keeps a regret table and an average-strategy table per infoset and
  runs external-sampling MCCFR (Lanctot et al. 2009): for each traversing player, every
  action is expanded at that player's nodes and one action is sampled at everyone
  else's. The average strategy is accumulated at the other players' nodes.
* Weighting: ``"vanilla"`` (uniform), ``"linear"`` (Linear CFR: regrets and strategy
  contributions of iteration ``t`` weighted by ``t``) or ``"plus"`` (CFR+: regret
  matching+ with regrets floored at 0 and the average weighted by ``t``).
* :func:`exploitability` computes the exact NashConv / 2 of a two-player zero-sum
  game's average strategy when the game can enumerate its root chance outcomes
  (:meth:`CFRGame.root_outcomes`); it is used to test the solver on Kuhn poker.

With more than two players (euchre's four seats in two teams) MCCFR has no
equilibrium guarantee; each seat is updated with its own (team) payoff, as in Pecht's
euchre bidding work, and convergence is measured empirically with a best-response probe.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

__all__ = ["MCCFR", "WEIGHTINGS", "CFRGame", "InfosetNode", "exploitability", "regret_match"]

WEIGHTINGS = ("vanilla", "linear", "plus")
"""tuple of str: Iteration weightings :class:`MCCFR` accepts."""


class CFRGame(Protocol):
    """What :class:`MCCFR` needs from a game.

    Attributes
    ----------
    num_players : int
        Number of players (each with its own utility).
    """

    num_players: int

    def sample_root(self, rng: np.random.Generator) -> Any:
        """Return a root history with all chance resolved (e.g. a deal)."""
        ...

    def is_terminal(self, h: Any) -> bool:
        """Return whether ``h`` is terminal."""
        ...

    def utility(self, h: Any) -> Sequence[float]:
        """Return each player's payoff at terminal ``h``."""
        ...

    def current_player(self, h: Any) -> int:
        """Return the player to act at non-terminal ``h``."""
        ...

    def infoset(self, h: Any) -> Hashable:
        """Return the acting player's information-set key at ``h``."""
        ...

    def num_actions(self, h: Any) -> int:
        """Return the number of actions at ``h`` (actions are ``0 .. n-1``)."""
        ...

    def child(self, h: Any, action: int) -> Any:
        """Return the history after ``action``."""
        ...


def regret_match(regrets: Sequence[float]) -> list[float]:
    """Return the regret-matching strategy for a vector of cumulative regrets.

    Parameters
    ----------
    regrets : Sequence[float]
        Cumulative regrets, one per action.

    Returns
    -------
    list of float
        Probabilities proportional to the positive regrets, uniform if none is positive.
    """
    pos = [r if r > 0.0 else 0.0 for r in regrets]
    total = sum(pos)
    if total <= 0.0:
        return [1.0 / len(regrets)] * len(regrets)
    return [p / total for p in pos]


@dataclass(slots=True)
class InfosetNode:
    """Regret and average-strategy sums of one information set.

    Parameters
    ----------
    regret : list of float
        Cumulative (weighted) regret per action.
    strategy_sum : list of float
        Cumulative (weighted) strategy per action.
    visits : int, default 0
        Times a traversal reached this infoset (a measure of how well trained it is).
    """

    regret: list[float]
    strategy_sum: list[float]
    visits: int = 0

    def average(self) -> list[float]:
        """Return the average strategy (uniform if never accumulated).

        Returns
        -------
        list of float
            Probabilities per action.
        """
        total = sum(self.strategy_sum)
        n = len(self.strategy_sum)
        if total <= 0.0:
            return [1.0 / n] * n
        return [s / total for s in self.strategy_sum]


@dataclass
class MCCFR:
    """External-sampling MCCFR over a :class:`CFRGame`.

    Parameters
    ----------
    game : CFRGame
        The game.
    weighting : {"vanilla", "linear", "plus"}, default "linear"
        Iteration weighting (see the module docstring).
    nodes : dict, optional
        Infoset key -> :class:`InfosetNode`; starts empty.
    iterations : int, default 0
        Iterations done so far (the next one is ``iterations + 1``).
    """

    game: CFRGame
    weighting: str = "linear"
    nodes: dict[Hashable, InfosetNode] = field(default_factory=dict)
    iterations: int = 0

    def __post_init__(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}")

    def _node(self, key: Hashable, n: int) -> InfosetNode:
        node = self.nodes.get(key)
        if node is None:
            node = InfosetNode([0.0] * n, [0.0] * n)
            self.nodes[key] = node
        return node

    def _traverse(self, h: Any, player: int, w: float, rng: np.random.Generator) -> float:
        game = self.game
        if game.is_terminal(h):
            return float(game.utility(h)[player])
        n = game.num_actions(h)
        node = self._node(game.infoset(h), n)
        node.visits += 1
        sigma = regret_match(node.regret)
        if game.current_player(h) == player:
            values = [self._traverse(game.child(h, a), player, w, rng) for a in range(n)]
            v = sum(p * x for p, x in zip(sigma, values, strict=True))
            reg = node.regret
            for a in range(n):
                reg[a] += w * (values[a] - v)
                if self.weighting == "plus" and reg[a] < 0.0:
                    reg[a] = 0.0
            return v
        ss = node.strategy_sum
        for a in range(n):
            ss[a] += w * sigma[a]
        a = _sample(sigma, rng)
        return self._traverse(game.child(h, a), player, w, rng)

    def iterate(self, root: Any, rng: np.random.Generator) -> None:
        """Run one iteration on a given root: one traversal per player.

        Parameters
        ----------
        root : Any
            A root history (chance already resolved), e.g. from
            :meth:`CFRGame.sample_root`.
        rng : numpy.random.Generator
            Random source for the sampled actions.
        """
        self.iterations += 1
        w = 1.0 if self.weighting == "vanilla" else float(self.iterations)
        for player in range(self.game.num_players):
            self._traverse(root, player, w, rng)

    def train(
        self,
        iterations: int,
        rng: np.random.Generator | None = None,
        roots: Iterable[Any] | None = None,
        callback: Callable[[MCCFR], None] | None = None,
        every: int = 0,
    ) -> MCCFR:
        """Run ``iterations`` iterations.

        Parameters
        ----------
        iterations : int
            Number of iterations.
        rng : numpy.random.Generator, optional
            Random source (seeded with 0 when omitted).
        roots : Iterable, optional
            Root histories to use in order (one per iteration) instead of
            :meth:`CFRGame.sample_root`; e.g. deals whose payoffs were precomputed.
        callback : callable, optional
            ``callback(self)`` every ``every`` iterations (e.g. to record a probe).
        every : int, default 0
            Callback period; 0 never calls it.

        Returns
        -------
        MCCFR
            ``self``.
        """
        rng = rng if rng is not None else np.random.default_rng(0)
        it = iter(roots) if roots is not None else None
        for i in range(1, iterations + 1):
            root = next(it) if it is not None else self.game.sample_root(rng)
            self.iterate(root, rng)
            if callback is not None and every and i % every == 0:
                callback(self)
        return self

    def average_strategy(self) -> dict[Hashable, list[float]]:
        """Return the average strategy of every visited infoset.

        Returns
        -------
        dict
            Infoset key -> probabilities per action.
        """
        return {k: node.average() for k, node in self.nodes.items()}


def _sample(probs: Sequence[float], rng: np.random.Generator) -> int:
    u = rng.random()
    acc = 0.0
    for a, p in enumerate(probs):
        acc += p
        if u < acc:
            return a
    return len(probs) - 1


def exploitability(
    game: Any, policy: Callable[[Hashable, int], Sequence[float]] | dict[Hashable, Sequence[float]]
) -> float:
    """Return NashConv / 2 of a strategy profile in a two-player zero-sum game.

    The game must also provide ``root_outcomes() -> [(probability, root), ...]``
    enumerating its chance outcomes. The tree is walked exactly, so this is for small
    games such as Kuhn poker.

    Parameters
    ----------
    game : CFRGame
        A two-player zero-sum game with ``root_outcomes``.
    policy : dict or callable
        Infoset key -> probabilities (unvisited infosets are uniform), or
        ``policy(key, n_actions)``.

    Returns
    -------
    float
        ``(BR_0 + BR_1) / 2`` where ``BR_i`` is the value player ``i`` gets with a best
        response to the other's strategy; 0 at a Nash equilibrium.
    """
    if isinstance(policy, dict):
        table = policy

        def pol(key: Hashable, n: int) -> Sequence[float]:
            return table.get(key) or [1.0 / n] * n
    else:
        pol = policy
    roots = game.root_outcomes()
    return sum(_best_response_value(game, pol, roots, i) for i in range(2)) / 2.0


def _best_response_value(game: Any, pol: Callable, roots: list[tuple[float, Any]], br: int):
    # Collect the BR player's decision histories with their weights (chance x opponent
    # reach), grouped by infoset; resolve infosets deepest first (perfect recall).
    groups: dict[Hashable, list[tuple[float, Any]]] = {}
    depth: dict[Hashable, int] = {}

    def collect(h: Any, w: float, d: int) -> None:
        if game.is_terminal(h) or w == 0.0:
            return
        n = game.num_actions(h)
        if game.current_player(h) == br:
            key = game.infoset(h)
            groups.setdefault(key, []).append((w, h))
            depth[key] = max(depth.get(key, 0), d)
            for a in range(n):
                collect(game.child(h, a), w, d + 1)
        else:
            for a, p in enumerate(pol(game.infoset(h), n)):
                collect(game.child(h, a), w * p, d + 1)

    for p, root in roots:
        collect(root, p, 0)
    choice: dict[Hashable, int] = {}

    def value(h: Any) -> float:
        if game.is_terminal(h):
            return float(game.utility(h)[br])
        n = game.num_actions(h)
        if game.current_player(h) == br:
            return value(game.child(h, choice[game.infoset(h)]))
        return sum(p * value(game.child(h, a))
                   for a, p in enumerate(pol(game.infoset(h), n)) if p > 0.0)  # fmt: skip

    for key in sorted(groups, key=lambda k: -depth[k]):
        hs = groups[key]
        n = game.num_actions(hs[0][1])
        q = [sum(w * value(game.child(h, a)) for w, h in hs) for a in range(n)]
        choice[key] = int(np.argmax(q))
    return sum(p * value(root) for p, root in roots)
