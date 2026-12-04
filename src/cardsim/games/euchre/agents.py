"""Rule-based euchre agents used as baselines and fast rollout policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cardsim.analysis.play import recommend_play
from cardsim.core.cards import iter_bits
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables
from cardsim.games.euchre.two_handed import (
    CALL_BASE,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedState,
)

__all__ = ["HeuristicAgent", "PIMCAgent", "suit_strength"]

_ACE = 5


def suit_strength(state: TwoHandedState, player: int, trump: int) -> float:
    """Score how good ``trump`` would be for ``player`` using only visible cards.

    Own visible cards (hand + own face-up) add weight; trumps visible on the
    opponent's table subtract a fraction of their weight.

    Parameters
    ----------
    state : TwoHandedState
        Game state.
    player : int
        Seat being evaluated.
    trump : int
        Candidate trump suit.

    Returns
    -------
    float
        Heuristic strength (higher is better).
    """
    t = trump_tables(trump)

    def weight(c: int) -> float:
        if c == t.right_bower:
            return 3.0
        if c == t.left_bower:
            return 2.5
        if t.eff_suit[c] == trump:
            return 1.0 + 0.2 * EUCHRE_SPEC.rank(c)
        return 0.8 if EUCHRE_SPEC.rank(c) == _ACE else 0.0

    mine = sum(weight(c) for c in iter_bits(state.available(player)))
    theirs = sum(weight(c) for c in iter_bits(state.up_mask(1 - player)) if t.eff_suit[c] == trump)
    return mine - 0.6 * theirs


@dataclass
class HeuristicAgent:
    """Simple rule-based two-handed euchre player.

    Bidding: call the strongest suit by :func:`suit_strength` if it reaches
    ``call_threshold`` (the stuck dealer always calls the strongest suit).

    Play: lead the highest trump while holding the top remaining trump, else an
    off-suit ace, else the lowest card; when following, win as cheaply as possible
    or throw the lowest card.

    Parameters
    ----------
    call_threshold : float, default 6.0
        Minimum :func:`suit_strength` for the non-dealer to call.
    """

    call_threshold: float = 6.0

    def act(self, game: TwoHandedEuchre, state: TwoHandedState, rng: np.random.Generator) -> int:
        """Choose an action.

        Parameters
        ----------
        game : TwoHandedEuchre
            The game.
        state : TwoHandedState
            Current state.
        rng : numpy.random.Generator
            Unused (the policy is deterministic).

        Returns
        -------
        int
            A legal action.
        """
        legal = game.legal_actions(state)
        if state.phase in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
            return self._bid(state, legal)
        return self._play(state, legal)

    def _bid(self, state: TwoHandedState, legal: list[int]) -> int:
        p = state.to_act
        scores = {s: suit_strength(state, p, s) for s in range(4)}
        best = max(scores, key=scores.__getitem__)
        if PASS in legal and scores[best] < self.call_threshold:
            return PASS
        return CALL_BASE + best

    def _play(self, state: TwoHandedState, legal: list[int]) -> int:
        t = trump_tables(state.trump)

        def key(c: int) -> int:
            return t.strength[c]

        if state.trick:
            lead = state.trick[0]
            winners = [c for c in legal if t.beats(lead, c)]
            if winners:
                return min(winners, key=key)
            return min(legal, key=key)

        trumps = [c for c in legal if t.eff_suit[c] == t.trump]
        if trumps:
            remaining = [c for c in iter_bits(t.trump_mask & ~state.played) if c not in trumps]
            top = max(trumps, key=key)
            if not remaining or key(top) > max(key(c) for c in remaining):
                return top
        aces = [c for c in legal if t.eff_suit[c] != t.trump and EUCHRE_SPEC.rank(c) == _ACE]
        if aces:
            return aces[0]
        return min(legal, key=key)


@dataclass
class PIMCAgent:
    """Two-handed euchre player that picks each card by PIMC from its own view.

    At every play decision the agent calls
    :func:`~cardsim.analysis.play.recommend_play`: it samples ``n_worlds`` deals of the
    cards it cannot see (consistent with its observation and the suits the opponent has
    shown out of), solves each double-dummy and plays the card with the highest mean
    EV. Only the sampled worlds are solved, so it never uses the true hidden cards;
    strategy fusion remains inside each decision, but neither player peeks.

    Ties on EV go to the card that wins the agent more tricks on average, then to the
    lowest card id.

    Parameters
    ----------
    n_worlds : int, default 50
        Worlds sampled per decision.
    max_exhaustive : int, default 2000
        Enumerate every consistent world instead when there are at most this many.
    backend : {"numba", "python"}, default "numba"
        Double-dummy solver backend.
    bidder : Agent, optional
        Policy for the bidding phase; defaults to ``HeuristicAgent()``.
    """

    n_worlds: int = 50
    max_exhaustive: int = 2000
    backend: str = "numba"
    bidder: object | None = None

    def act(self, game: TwoHandedEuchre, state: TwoHandedState, rng: np.random.Generator) -> int:
        """Choose an action.

        Parameters
        ----------
        game : TwoHandedEuchre
            The game.
        state : TwoHandedState
            Current state. Only what the player to act can see is used.
        rng : numpy.random.Generator
            Random source for sampling worlds.

        Returns
        -------
        int
            A legal action.
        """
        if state.phase != Phase.PLAY:
            bidder = self.bidder if self.bidder is not None else HeuristicAgent()
            return bidder.act(game, state, rng)
        legal = game.legal_actions(state)
        if len(legal) == 1:
            return legal[0]
        rec = recommend_play(game, state, n_samples=self.n_worlds,
                             max_exhaustive=self.max_exhaustive, backend=self.backend,
                             rng=rng)  # fmt: skip
        sign = 1.0 if state.to_act == state.caller else -1.0

        def key(a) -> tuple[float, float, int]:
            return (a.metrics["ev"].mean, sign * a.metrics["caller_tricks"].mean, -a.action)

        return max(rec.result.actions, key=key).action
