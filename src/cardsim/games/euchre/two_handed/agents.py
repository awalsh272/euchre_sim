"""Rule-based euchre agents used as baselines and fast rollout policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cardsim.analysis.play import recommend_play
from cardsim.analysis.two_handed.play_features import TRUMP_WEIGHTS, opponent_bid
from cardsim.core.cards import iter_bits, popcount
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables
from cardsim.games.euchre.two_handed.game import (
    CALL_BASE,
    PASS,
    Phase,
    TwoHandedEuchre,
    TwoHandedState,
)

__all__ = [
    "COUNT_THRESHOLD",
    "COUNT_WEIGHTS",
    "DEFAULT_PLAY_RULES",
    "PIMC_WORLDS",
    "PLAY_RULES",
    "SOURCE_ORDERS",
    "SUIT_RULES",
    "SUIT_RULE_WEIGHTS",
    "HeuristicAgent",
    "PIMCAgent",
    "PlayView",
    "RulePlayAgent",
    "call_count",
    "pick_suit",
    "play_fallback",
    "rule_caller_leads_trump",
    "rule_lead_off_suit",
    "rule_pull_trump",
    "suit_features",
    "suit_strength",
    "suit_value",
]

_ACE = 5
_KING = 4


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


COUNT_THRESHOLD = 11
"""int: :class:`HeuristicAgent`'s default ``count_threshold``."""

SUIT_RULES = ("linear", "strength")
"""tuple of str: suit-choice rules: ``"linear"`` (:func:`suit_value`, the default since
2026-12-06) and ``"strength"`` (:func:`suit_strength`, the rule before)."""

SUIT_RULE_WEIGHTS = {
    "non_dealer": {
        "trumps": 0.5635, "right": 0.4558, "left": 0.2115, "trump_ace": 0.0877,
        "trump_king": -0.0386, "low_trumps": -0.1528, "off_aces": 0.4824, "voids": 0.116,
        "opp_trumps": -0.227, "opp_bowers": -0.2009, "hand_trumps": -0.0014,
    },
    "dealer": {
        "trumps": 0.5404, "right": 0.4565, "left": 0.2058, "trump_ace": 0.0714,
        "trump_king": -0.0532, "low_trumps": -0.1402, "off_aces": 0.4744, "voids": 0.1858,
        "opp_trumps": -0.1834, "opp_bowers": -0.1921, "hand_trumps": -0.0137,
    },
}  # fmt: skip
"""dict: per role, expected points per unit of each :func:`suit_features` feature of a
candidate trump suit. Least-squares fits of the study EV of each suit on its features,
per role, on deals 6000-9999 of ``pilot_2k_w200+ext_8k_w200`` (run
``suit_playouts_6k_w100``'s ``manifest.json``; the intercepts, -2.14 and -2.46, do not
affect the pick). In own-view playouts on deals 0-5999 the pick gains +0.036 ± 0.008
points per deal for the non-dealer and +0.046 ± 0.009 for the stuck dealer over
:func:`suit_strength` (docs/findings/suit_rule_playouts.md). Do not refit at runtime."""


def suit_features(state: TwoHandedState, player: int, trump: int) -> dict[str, int]:
    """Visible-card features of ``trump`` for ``player`` (see :data:`SUIT_RULE_WEIGHTS`).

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
    dict of str to int
        ``trumps`` (own visible trumps, bowers included), ``right``, ``left``,
        ``trump_ace``, ``trump_king``, ``low_trumps`` (Q, 10, 9 of trump), ``off_aces``,
        ``voids`` (off suits with no own visible card), ``opp_trumps`` and ``opp_bowers``
        (on the opponent's face-up cards) and ``hand_trumps`` (own trumps in hand). The
        same features as ``cardsim.analysis.two_handed.guides`` computes from study records.
    """
    t = trump_tables(trump)
    mine = list(iter_bits(state.available(player)))
    trumps = [c for c in mine if t.eff_suit[c] == trump]
    plain = [c for c in trumps if c != t.left_bower]  # cards of the trump suit itself
    present = {int(t.eff_suit[c]) for c in mine}
    opp = [c for c in iter_bits(state.up_mask(1 - player)) if t.eff_suit[c] == trump]
    return {
        "trumps": len(trumps),
        "right": int(t.right_bower in trumps),
        "left": int(t.left_bower in trumps),
        "trump_ace": sum(EUCHRE_SPEC.rank(c) == _ACE for c in plain),
        "trump_king": sum(EUCHRE_SPEC.rank(c) == _KING for c in plain),
        "low_trumps": sum(EUCHRE_SPEC.rank(c) < 2 or EUCHRE_SPEC.rank(c) == 3 for c in plain),
        "off_aces": sum(t.eff_suit[c] != trump and EUCHRE_SPEC.rank(c) == _ACE for c in mine),
        "voids": sum(s not in present for s in range(4) if s != trump),
        "opp_trumps": len(opp),
        "opp_bowers": sum(c in (t.right_bower, t.left_bower) for c in opp),
        "hand_trumps": sum(t.eff_suit[c] == trump for c in iter_bits(state.hands[player])),
    }


def suit_value(state: TwoHandedState, player: int, trump: int, role: str = "non_dealer") -> float:
    """Return the linear suit rule's value of ``trump`` for ``player`` (no intercept).

    Parameters
    ----------
    state : TwoHandedState
        Game state.
    player : int
        Seat being evaluated.
    trump : int
        Candidate trump suit.
    role : {"non_dealer", "dealer"}, default "non_dealer"
        Which fit of :data:`SUIT_RULE_WEIGHTS` to use.

    Returns
    -------
    float
        Sum of feature times weight; only differences between suits matter.
    """
    w = SUIT_RULE_WEIGHTS[role]
    return sum(w[k] * v for k, v in suit_features(state, player, trump).items())


def pick_suit(state: TwoHandedState, player: int, role: str, rule: str = "linear") -> int:
    """Return the suit ``player`` would call by a suit-choice rule.

    Parameters
    ----------
    state : TwoHandedState
        Game state (only visible cards are used).
    player : int
        Seat choosing.
    role : {"non_dealer", "dealer"}
        The chooser's seat in the bid.
    rule : {"linear", "strength"}, default "linear"
        :func:`suit_value` or :func:`suit_strength`; see :data:`SUIT_RULES`.

    Returns
    -------
    int
        The suit with the highest score (ties to the lowest suit index).
    """
    if rule == "linear":
        scores = [suit_value(state, player, s, role) for s in range(4)]
    elif rule == "strength":
        scores = [suit_strength(state, player, s) for s in range(4)]
    else:
        raise ValueError(f"suit rule must be one of {SUIT_RULES}")
    return int(np.argmax(scores))


@dataclass
class HeuristicAgent:
    """Simple rule-based two-handed euchre player.

    Bidding: pick a suit by ``suit_rule`` (:func:`pick_suit`: the linear suit rule by
    default, :func:`suit_strength` before 2026-12-06). The non-dealer calls it if its
    :func:`call_count` is at least ``count_threshold`` (``call_rule="count"``, the
    default) or if its strength is at least ``call_threshold`` (``call_rule="strength"``,
    the rule before December 2026). The stuck dealer always calls its pick.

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
    suit_rule : {"linear", "strength"}, default "linear"
        How both seats pick the suit (:data:`SUIT_RULES`). ``"strength"`` reproduces
        runs from before 2026-12-06.
    """

    call_rule: str = "count"
    count_threshold: int = COUNT_THRESHOLD
    call_threshold: float = 6.0
    suit_rule: str = "linear"

    def __post_init__(self) -> None:
        if self.call_rule not in ("count", "strength"):
            raise ValueError("call_rule must be 'count' or 'strength'")
        if self.suit_rule not in SUIT_RULES:
            raise ValueError(f"suit_rule must be one of {SUIT_RULES}")

    @property
    def suit_rule_name(self) -> str:
        """str: The suit-choice rule's name in manifests (``linear`` or ``suit_strength``)."""
        return "linear" if self.suit_rule == "linear" else "suit_strength"

    @property
    def rule_name(self) -> str:
        """str: Short description of the bidding rule, for manifests and logs."""
        if self.call_rule == "count":
            return f"count>={self.count_threshold} in the {self.suit_rule_name} suit"
        return f"suit_strength>={self.call_threshold:g} in the {self.suit_rule_name} suit"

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
        role = "non_dealer" if state.phase == Phase.BID_NON_DEALER else "dealer"
        best = pick_suit(state, p, role, self.suit_rule)
        if PASS in legal:
            if self.call_rule == "count":
                call = call_count(state, p, best) >= self.count_threshold
            else:
                call = suit_strength(state, p, best) >= self.call_threshold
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


PIMC_WORLDS = ("uniform", "bid")
"""tuple of str: World models for :class:`PIMCAgent` (``worlds``)."""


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
    worlds : {"uniform", "bid"}, default "uniform"
        How worlds are drawn. ``"uniform"``: every consistent world equally likely.
        ``"bid"``: conditioned on how the opponent bid, each world weighted by
        ``w ** t`` (``t`` trumps in the opponent's hand, ``w`` from ``trump_weights``
        by :func:`~cardsim.analysis.two_handed.play_features.opponent_bid`); see
        ``docs/findings/pimc_bid_worlds.md``.
    trump_weights : dict of str to float, optional
        Weight per bid situation for ``worlds="bid"``; defaults to
        :data:`~cardsim.analysis.two_handed.play_features.TRUMP_WEIGHTS`.
    """

    n_worlds: int = 50
    max_exhaustive: int = 2000
    backend: str = "numba"
    bidder: object | None = None
    worlds: str = "uniform"
    trump_weights: dict[str, float] | None = None

    def __post_init__(self) -> None:
        """Validate ``worlds``."""
        if self.worlds not in PIMC_WORLDS:
            raise ValueError(f"worlds must be one of {PIMC_WORLDS}")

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
        weight = None
        if self.worlds == "bid":
            weights = self.trump_weights if self.trump_weights is not None else TRUMP_WEIGHTS
            weight = weights[opponent_bid(state, state.to_act)]
        rec = recommend_play(game, state, n_samples=self.n_worlds,
                             max_exhaustive=self.max_exhaustive, backend=self.backend,
                             rng=rng, trump_weight=weight)  # fmt: skip
        sign = 1.0 if state.to_act == state.caller else -1.0

        def key(a) -> tuple[float, float, int]:
            return (a.metrics["ev"].mean, sign * a.metrics["caller_tricks"].mean, -a.action)

        return max(rec.result.actions, key=key).action


# ---------------------------------------------------------------------------- rule play
SOURCE_ORDERS: dict[str, tuple[str, ...]] = {
    "covered": ("covered", "bare", "hand"),
    "bare": ("bare", "covered", "hand"),
    "hand": ("hand", "covered", "bare"),
}
"""dict: Source tie-break orders for :class:`RulePlayAgent` (first is preferred)."""


@dataclass(frozen=True)
class PlayView:
    """What a play rule sees: the player's own view of one play decision.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state (only the player's view is used).
    player : int
        Seat to act.
    legal : tuple of int
        Legal cards.
    source_order : tuple of str
        Preferred card sources, best first (see :data:`SOURCE_ORDERS`).
    """

    state: TwoHandedState
    player: int
    legal: tuple[int, ...]
    source_order: tuple[str, ...] = SOURCE_ORDERS["covered"]

    @property
    def tables(self):
        """Return the lookup tables for the trump suit."""
        return trump_tables(self.state.trump)

    @property
    def lead(self) -> int | None:
        """Return the card led to this trick, or ``None`` when leading."""
        return self.state.trick[0] if self.state.trick else None

    def is_trump(self, card: int) -> bool:
        """Return whether ``card`` is a trump (the left bower included)."""
        t = self.tables
        return t.eff_suit[card] == t.trump

    def is_boss(self, card: int) -> bool:
        """Return whether no unplayed card the player cannot see or play beats ``card``."""
        s, t = self.state, self.tables
        others = t.suit_masks[t.eff_suit[card]] & ~s.played & ~s.available(self.player)
        return all(t.strength[c] < t.strength[card] for c in iter_bits(others))

    def source_rank(self, card: int) -> int:
        """Return the position of ``card``'s source in :attr:`source_order` (0 is best)."""
        s, p = self.state, self.player
        if s.hands[p] >> card & 1:
            src = "hand"
        else:
            i = s.up[p].index(card)
            src = "covered" if s.down[p][i] != -1 else "bare"
        return self.source_order.index(src)

    def lowest(self, cards) -> int:
        """Return the lowest card by strength, ties broken by source preference."""
        t = self.tables
        return min(cards, key=lambda c: (t.strength[c], self.source_rank(c), c))

    def highest(self, cards) -> int:
        """Return the highest card by strength, ties broken by source preference."""
        t = self.tables
        return min(cards, key=lambda c: (-t.strength[c], self.source_rank(c), c))

    def suit_length(self, card: int) -> int:
        """Return how many cards of ``card``'s effective suit the player can play."""
        t = self.tables
        return popcount(self.state.available(self.player) & t.suit_masks[t.eff_suit[card]])

    def opp_shows_higher(self, card: int) -> bool:
        """Return whether the opponent has a face-up card of ``card``'s suit that beats it."""
        t, opp = self.tables, 1 - self.player
        same = self.state.up_mask(opp) & t.suit_masks[t.eff_suit[card]]
        return any(t.strength[c] > t.strength[card] for c in iter_bits(same))

    def opp_may_hold_trump(self) -> bool:
        """Return whether the opponent's hand can still hold a trump, from the player's view.

        False once every unseen trump is ruled out: none left unplayed outside the
        player's view, or the opponent has shown out of trump.
        """
        s, t = self.state, self.tables
        opp = 1 - self.player
        if s.shown_out[opp] >> t.trump & 1:
            return False
        unseen = s.hands[opp] | s.down_mask(0) | s.down_mask(1)
        return bool(unseen & t.trump_mask)


def rule_pull_trump(v: PlayView) -> int | None:
    """Lead trump with two boss trumps.

    Holding two or more boss trumps (trumps no card you cannot see beats), lead your
    highest trump while the opponent's hand may still hold one.
    """
    if v.lead is not None:
        return None
    bosses = [c for c in v.legal if v.is_trump(c) and v.is_boss(c)]
    if len(bosses) >= 2 and v.opp_may_hold_trump():
        return v.highest(bosses)
    return None


def rule_caller_leads_trump(v: PlayView) -> int | None:
    """As caller, lead trump with the top trump and another trump.

    If you called, hold the highest trump left and at least one more trump, lead your
    highest trump while the opponent's hand may still hold one.
    """
    if v.lead is not None or v.state.caller != v.player:
        return None
    trumps = [c for c in v.legal if v.is_trump(c)]
    if len(trumps) >= 2 and v.is_boss(v.highest(trumps)) and v.opp_may_hold_trump():
        return v.highest(trumps)
    return None


def rule_lead_off_suit(v: PlayView) -> int | None:
    """Otherwise lead off-suit, but not into the opponent's face-up cards.

    Lead an off-suit card (keep your trumps): first one the opponent shows no higher
    face-up card against, then one from a stack with a face-down card under it, then
    the lowest. Low cards go before your off-suit bosses.
    """
    if v.lead is not None:
        return None
    off = [c for c in v.legal if not v.is_trump(c)]
    if not off:
        return None
    t = v.tables
    return min(off, key=lambda c: (v.opp_shows_higher(c), v.source_rank(c), t.strength[c], c))


def play_fallback(v: PlayView) -> int:
    """``HeuristicAgent``'s play, with ties between equal cards broken by source.

    Following: win as cheaply as possible, else throw the lowest card. Leading: the
    highest trump while holding the top remaining trump, else an off-suit ace, else the
    lowest card.
    """
    t, legal = v.tables, v.legal
    if v.lead is not None:
        winners = [c for c in legal if t.beats(v.lead, c)]
        return v.lowest(winners) if winners else v.lowest(legal)
    trumps = [c for c in legal if v.is_trump(c)]
    if trumps:
        top = v.highest(trumps)
        if v.is_boss(top):
            return top
    aces = [c for c in legal if not v.is_trump(c) and EUCHRE_SPEC.rank(c) == _ACE]
    if aces:
        return v.lowest(aces)
    return v.lowest(legal)


PLAY_RULES = {
    "pull_trump": rule_pull_trump,
    "caller_leads_trump": rule_caller_leads_trump,
    "lead_off_suit": rule_lead_off_suit,
}
"""dict: The play rules :class:`RulePlayAgent` can use, by name (scripts may add more)."""

DEFAULT_PLAY_RULES = ("pull_trump", "caller_leads_trump", "lead_off_suit")
"""tuple of str: The rules :class:`RulePlayAgent` applies by default, in order.

Chosen by playouts against ``HeuristicAgent`` and ``PIMCAgent``
(``docs/findings/play_rules.md``).
"""


@dataclass
class RulePlayAgent:
    """Two-handed euchre player that plays by a short list of readable rules.

    At each play decision the first rule in ``rules`` that applies picks the card
    (see :data:`PLAY_RULES`; each rule's docstring is its wording in the player guide);
    if none applies, :func:`play_fallback` (``HeuristicAgent``'s play) does. Equal
    cards from different sources (hand, a face-up card with a face-down card under it,
    or a bare face-up card) are broken by ``source``. Bids like ``bidder``.

    Parameters
    ----------
    rules : tuple of str, default DEFAULT_PLAY_RULES
        Rule names, in priority order.
    source : {"covered", "bare", "hand"}, default "covered"
        Which source to prefer between otherwise equal cards (:data:`SOURCE_ORDERS`).
    bidder : Agent, optional
        Policy for the bidding phase; defaults to ``HeuristicAgent()``.
    """

    rules: tuple[str, ...] = DEFAULT_PLAY_RULES
    source: str = "covered"
    bidder: object | None = None

    def __post_init__(self) -> None:
        unknown = [r for r in self.rules if r not in PLAY_RULES]
        if unknown:
            raise ValueError(f"unknown play rules: {unknown}")
        if self.source not in SOURCE_ORDERS:
            raise ValueError(f"source must be one of {sorted(SOURCE_ORDERS)}")

    def choose(self, state: TwoHandedState, legal: list[int]) -> tuple[int, str]:
        """Return the card to play and the name of the rule that chose it.

        Parameters
        ----------
        state : TwoHandedState
            Play-phase state.
        legal : list of int
            Legal cards.

        Returns
        -------
        tuple of (int, str)
            The card, and the rule name (``"fallback"`` if no rule applied).
        """
        v = PlayView(state, state.to_act, tuple(legal), SOURCE_ORDERS[self.source])
        for name in self.rules:
            card = PLAY_RULES[name](v)
            if card is not None:
                return card, name
        return play_fallback(v), "fallback"

    def act(self, game: TwoHandedEuchre, state: TwoHandedState, rng: np.random.Generator) -> int:
        """Choose an action.

        Parameters
        ----------
        game : TwoHandedEuchre
            The game.
        state : TwoHandedState
            Current state. Only what the player to act can see is used.
        rng : numpy.random.Generator
            Passed to the bidder.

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
        return self.choose(state, legal)[0]
