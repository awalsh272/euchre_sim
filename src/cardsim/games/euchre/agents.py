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

__all__ = ["COUNT_WEIGHTS", "HeuristicAgent", "PIMCAgent", "call_count", "suit_strength"]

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


COUNT_WEIGHTS = {"trumps": 3, "right": 2, "voids": 2, "opp_trumps": -2}
"""dict: points per unit in :func:`call_count` (fitted on 10,000 study deals and checked in
own-view playouts; see docs/findings/bid_10k_w200.md and playouts_6k_w100.md)."""


def call_count(state: TwoHandedState, player: int, trump: int) -> int:
    """Point count for calling ``trump``, from the cards ``player`` can see.

    3 per visible trump of the player's (hand and own face-up, bowers included), +2 for
    the right bower, +2 per off suit with no visible card of the player's, and -2 per
    trump on the opponent's face-up cards (see :data:`COUNT_WEIGHTS`).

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
    int
        The count; :class:`HeuristicAgent` calls at 11 or more by default.
    """
    t = trump_tables(trump)
    mine = list(iter_bits(state.available(player)))
    trumps = sum(t.eff_suit[c] == trump for c in mine)
    right = int(any(c == t.right_bower for c in mine))
    present = {int(t.eff_suit[c]) for c in mine}
    voids = sum(s not in present for s in range(4) if s != trump)
    opp = sum(t.eff_suit[c] == trump for c in iter_bits(state.up_mask(1 - player)))
    w = COUNT_WEIGHTS
    return w["trumps"] * trumps + w["right"] * right + w["voids"] * voids + w["opp_trumps"] * opp


@dataclass
class HeuristicAgent:
    """Simple rule-based two-handed euchre player.

    Bidding: pick the strongest suit by :func:`suit_strength`. The non-dealer calls it if
    its :func:`call_count` is at least ``count_threshold`` (``call_rule="count"``, the
    default) or if its strength is at least ``call_threshold`` (``call_rule="strength"``,
    the rule before December 2026). The stuck dealer always calls the strongest suit.

    Play: lead the highest trump while holding the top remaining trump, else an
    off-suit ace, else the lowest card; when following, win as cheaply as possible
    or throw the lowest card.

    Parameters
    ----------
    call_rule : {"count", "strength"}, default "count"
        How the non-dealer decides to call. The count gains about +0.05 points per deal
        over the strength rule, in the study and in own-view playouts.
    count_threshold : int, default 11
        Minimum :func:`call_count` to call (``call_rule="count"``).
    call_threshold : float, default 6.0
        Minimum :func:`suit_strength` to call (``call_rule="strength"``).
    """

    call_rule: str = "count"
    count_threshold: int = 11
    call_threshold: float = 6.0

    def __post_init__(self) -> None:
        if self.call_rule not in ("count", "strength"):
            raise ValueError("call_rule must be 'count' or 'strength'")

    @property
    def rule_name(self) -> str:
        """str: Short description of the bidding rule, for manifests and logs."""
        if self.call_rule == "count":
            return f"count>={self.count_threshold} in the suit_strength suit"
        return f"suit_strength>={self.call_threshold:g}"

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
        if PASS in legal:
            if self.call_rule == "count":
                call = call_count(state, p, best) >= self.count_threshold
            else:
                call = scores[best] >= self.call_threshold
            if not call:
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
