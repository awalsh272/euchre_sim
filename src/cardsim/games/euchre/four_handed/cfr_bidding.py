"""CFR for four-handed euchre bidding (method M2), after Pecht's "Few word do trick".

Bidding is solved with external-sampling MCCFR (:mod:`cardsim.solvers.cfr`) on an
abstraction, with double-dummy leaf payoffs; card play is left to PIMC.

The game
--------
Positions are counted from the dealer: 1 (left of the dealer), 2 (the dealer's
partner), 3 (right of the dealer) and 4 (the dealer). Positions 1 and 3 are one team,
2 and 4 the other. Bidding has eight steps, ``k = 0 .. 7``: round ``k // 4 + 1``,
position ``k % 4 + 1``. Bidding stops at the first bid that is not a pass, so the bid
history before a step is always "everyone before passed": the step itself *is* the
history.

Actions (:data:`ACTIONS`): in round 1 ``pass``, ``order`` (order up) or ``alone``
(order up alone); in round 2 ``pass``, ``call`` or ``alone`` on the hand's best suit
(:func:`best_suit`: highest :func:`~cardsim.games.euchre.four_handed.agents.hand_count`
among the three callable suits, ties to "next", the suit of the upcard's colour);
the stuck dealer has only ``call`` and ``alone``. The dealer's discard is not learned:
it follows :func:`~cardsim.games.euchre.four_handed.agents.choose_discard`.

Leaf payoff: the makers' net points (:meth:`FourHandedEuchreConfig.maker_value`) of
the double-dummy result of the deal with that call, with every hand known (the
numba solver, :mod:`cardsim.games.euchre.four_handed.dd_numba`); the makers' team
gets it and the other team its negative. Each deal needs 16 solves (8 steps x
partnered / alone), cached in a :class:`DealRecord`.

The abstraction
---------------
An infoset (:func:`bid_key`) is the step and a bucket of the own hand for the suit
that would become trump (suits are thereby canonical: the upcard's suit in round 1,
the best suit in round 2): right bower, left bower, ace of trump, number of trumps,
off-suit aces (capped at 2) and off-suit voids (capped at 2); in round 1 also the
upcard's rank, in round 2 whether the best suit is next and whether the turned-down
card was a jack. The dealer's round-1 bucket is of the hand after picking up and
discarding. Exact own-hand infosets (~10^5 per step after suit canonicalisation) are
far beyond what a pilot can train; the buckets have a few thousand reachable keys.

Exploitability probe
--------------------
:func:`probe` fits a single-seat best response over the abstraction on one set of
deals (others fixed to the average strategy, the seat's round-2 choice resolved
before its round-1 choice) and reports its gain over the average strategy, in points
per deal for that seat's team, both on the fitting deals (biased up by the max over
noisy sums) and on held-out deals (unbiased for the fitted response, so a lower bound
on the true best-response gain).

Files
-----
:func:`save_strategy` / :func:`load_strategy` write and read ``strategy.npz``
(infoset keys, regrets, strategy sums and visit counts, so training can resume).

The shipped policy
------------------
:data:`DEFAULT_STRATEGY` is the trained strategy the four-handed bots, the Hint panel,
the review and the coach bid by: run ``4h_cfr_2m`` (2,000,000 deals), copied into the
package with its provenance in ``strategies/4h_cfr_2m.json``. :func:`default_policy`
loads it once; :func:`bid_distribution` turns it into probabilities over the legal bids
of a state.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from cardsim.core.cards import popcount
from cardsim.games.euchre.four_handed.agents import (
    HeuristicAgent,
    bid_count,
    choose_discard,
    hand_count,
)
from cardsim.games.euchre.four_handed.config import FourHandedEuchreConfig
from cardsim.games.euchre.four_handed.dd import make_solver, with_call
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
from cardsim.games.euchre.rules import EUCHRE_SPEC, JACK, same_color, trump_tables
from cardsim.solvers.cfr import MCCFR, InfosetNode

__all__ = [
    "ABSTRACTION",
    "ACTIONS",
    "DEFAULT_STRATEGY",
    "MIN_VISITS",
    "ROLES",
    "BiddingGame",
    "BiddingPolicy",
    "DealRecord",
    "best_suit",
    "bid_distribution",
    "bid_key",
    "bid_likelihood",
    "call_curves",
    "deal_record",
    "deal_records",
    "default_policy",
    "load_strategy",
    "position",
    "probe",
    "save_strategy",
    "state_key",
    "train_bidding",
]

ABSTRACTION = "buckets-1"
"""str: Version of :func:`bid_key`; stored with every strategy."""

ACE = 5
ROLES = ("r1_seat1", "r1_seat2", "r1_seat3", "r1_dealer",
         "r2_seat1", "r2_seat2", "r2_seat3", "r2_dealer_stuck")  # fmt: skip
"""tuple of str: The eight steps, named as in the bidding study."""

ACTIONS = {
    1: ("pass", "order", "alone"),
    2: ("pass", "call", "alone"),
    "stuck": ("call", "alone"),
}
"""dict: Action names per round (the stuck dealer separately)."""

DEFAULT_STRATEGY = Path(__file__).with_name("strategies") / "4h_cfr_2m.npz"
"""Path: the shipped bidding strategy (run ``4h_cfr_2m``; provenance in the ``.json``
beside it)."""

MIN_VISITS = 20
"""int: infosets reached fewer times than this in training fall back to the point count."""

_DEALER = 3  # deals for training put the dealer in seat 3, so seat = position - 1


def position(seat: int, dealer: int) -> int:
    """Return ``seat``'s position counted from the dealer (1-3, the dealer 4).

    Parameters
    ----------
    seat : int
        Seat.
    dealer : int
        Dealer seat.

    Returns
    -------
    int
        Position 1-4.
    """
    return (seat - dealer) & 3 or 4


def best_suit(hand: int, turned: int) -> int:
    """Return the suit the CFR bidder names in round 2.

    Parameters
    ----------
    hand : int
        The bidder's 5 cards.
    turned : int
        Suit of the turned-down upcard (not callable).

    Returns
    -------
    int
        The callable suit with the highest :func:`hand_count`, ties to next (the
        same colour as ``turned``), then the lower suit index.
    """
    nxt = same_color(turned)
    suits = [s for s in range(4) if s != turned]
    return max(suits, key=lambda s: (hand_count(hand, s), s == nxt, -s))


def _features(hand: int, trump: int) -> tuple[int, int, int, int, int, int]:
    t = trump_tables(trump)
    trumps = hand & t.trump_mask
    aces = voids = 0
    for s in range(4):
        if s == trump:
            continue
        if hand >> EUCHRE_SPEC.card(s, ACE) & 1:
            aces += 1
        if not hand & t.suit_masks[s]:
            voids += 1
    return (trumps >> t.right_bower & 1, trumps >> t.left_bower & 1,
            trumps >> EUCHRE_SPEC.card(trump, ACE) & 1, popcount(trumps),
            min(aces, 2), min(voids, 2))  # fmt: skip


def bid_key(
    hand: int, upcard: int, pos: int, rnd: int, post_discard: bool = False
) -> tuple[int, ...]:
    """Return the abstract infoset of a bidding decision.

    Parameters
    ----------
    hand : int
        The bidder's 5 cards at the time of the bid.
    upcard : int
        The upcard.
    pos : int
        Position from the dealer (4 = dealer).
    rnd : int
        Bidding round (1 or 2).
    post_discard : bool, default False
        For the dealer in round 1: ``hand`` is already the hand kept after picking up
        and discarding (as reconstructed from a world during play), so no discard is
        simulated.

    Returns
    -------
    tuple of int
        ``(round, pos, card info, right, left, ace, trumps, off aces, voids)``; card
        info is the upcard's rank in round 1, and ``2 * is_next + upcard_is_jack`` in
        round 2.
    """
    up_suit = EUCHRE_SPEC.suit(upcard)
    if rnd == 1:
        if pos == 4 and not post_discard:
            six = hand | 1 << upcard
            hand = six & ~(1 << choose_discard(six, up_suit, upcard))
        return (1, pos, EUCHRE_SPEC.rank(upcard), *_features(hand, up_suit))
    s = best_suit(hand, up_suit)
    info = 2 * (s == same_color(up_suit)) + (EUCHRE_SPEC.rank(upcard) == JACK)
    return (2, pos, info, *_features(hand, s))


def state_key(state: FourHandedState, seat: int | None = None) -> tuple[int, ...]:
    """Return :func:`bid_key` for the seat to act in a bidding state.

    Parameters
    ----------
    state : FourHandedState
        A ``BID_R1`` or ``BID_R2`` state.
    seat : int, optional
        Bidder; defaults to the seat to act.

    Returns
    -------
    tuple of int
        The infoset key.
    """
    seat = state.to_act if seat is None else seat
    rnd = 1 if state.phase == Phase.BID_R1 else 2
    return bid_key(state.hands[seat], state.upcard, position(seat, state.dealer), rnd)


def key_name(key: Sequence[int]) -> str:
    """Return a key as a string, e.g. ``"1|2|5|1|0|1|3|1|0"``."""
    return "|".join(str(int(x)) for x in key)


class DealRecord(NamedTuple):
    """One training deal: infosets, leaf payoffs and counts per bidding step.

    Parameters
    ----------
    seed : int
        Seed of the deal.
    keys : tuple of tuple of int
        :func:`bid_key` per step (8).
    values : tuple of float
        Makers' net points per step: ``values[2 * k]`` partnered, ``values[2 * k + 1]``
        alone (16).
    counts : tuple of int
        The heuristic's :func:`bid_count` per step for the suit the step would name.
    """

    seed: int
    keys: tuple[tuple[int, ...], ...]
    values: tuple[float, ...]
    counts: tuple[int, ...]


@cache
def _game(config_json: str) -> FourHandedEuchre:
    return FourHandedEuchre(FourHandedEuchreConfig(**json.loads(config_json)))


def _config_json(game: FourHandedEuchre) -> str:
    from dataclasses import asdict

    return json.dumps(asdict(game.config), sort_keys=True)


def deal_record(game: FourHandedEuchre, seed: int, backend: str = "numba") -> DealRecord:
    """Deal hand ``seed`` (dealer in seat 3) and compute its :class:`DealRecord`.

    Parameters
    ----------
    game : FourHandedEuchre
        Game (its scoring gives the payoffs).
    seed : int
        Deal seed.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend.

    Returns
    -------
    DealRecord
        Keys, the 16 leaf payoffs and the counts.
    """
    state = game.new_state(np.random.default_rng(seed), dealer=_DEALER)
    up_suit = EUCHRE_SPEC.suit(state.upcard)
    keys, values, counts = [], [], []
    for k in range(8):
        rnd, seat = k // 4 + 1, k % 4
        pos = seat + 1
        hand = state.hands[seat]
        keys.append(bid_key(hand, state.upcard, pos, rnd))
        if rnd == 1:
            trump = up_suit
            counts.append(bid_count(state, seat, trump))
        else:
            trump = best_suit(hand, up_suit)
            counts.append(hand_count(hand, trump))
        for alone in (False, True):
            world = with_call(game, state, trump, seat, alone)
            tricks = make_solver(world, backend).maker_tricks()
            values.append(float(game.config.maker_value(tricks, alone)))
    return DealRecord(seed, tuple(keys), tuple(values), tuple(counts))


def _records_chunk(args: tuple[str, list[int], str]) -> list[DealRecord]:
    config_json, seeds, backend = args
    game = _game(config_json)
    return [deal_record(game, s, backend) for s in seeds]


def deal_records(
    game: FourHandedEuchre,
    seeds: Sequence[int],
    workers: int = 1,
    chunk: int = 500,
    backend: str = "numba",
) -> Iterator[DealRecord]:
    """Yield :class:`DealRecord` for each seed, in order, computed in parallel.

    Parameters
    ----------
    game : FourHandedEuchre
        Game.
    seeds : Sequence[int]
        Deal seeds.
    workers : int, default 1
        Worker processes (1 computes in this process).
    chunk : int, default 500
        Deals per task.
    backend : {"numba", "python"}, default "numba"
        Double-dummy backend.

    Yields
    ------
    DealRecord
        One per seed.
    """
    if workers <= 1:
        for s in seeds:
            yield deal_record(game, s, backend)
        return
    cj = _config_json(game)
    tasks = ((cj, list(seeds[i : i + chunk]), backend) for i in range(0, len(seeds), chunk))
    with ProcessPoolExecutor(workers) as pool:
        pending: deque = deque()
        for task in tasks:  # keep at most 2 tasks per worker in flight (bounded memory)
            pending.append(pool.submit(_records_chunk, task))
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


# ----------------------------------------------------------------- CFR game
class BiddingGame:
    """The abstract bidding game for :class:`~cardsim.solvers.cfr.MCCFR`.

    Players are the positions ``0 .. 3`` (seat = position - 1 with the dealer in seat
    3). A history is ``(record, step)`` while bidding and ``(record, step, alone)`` once
    a bid ends it.

    Parameters
    ----------
    game : FourHandedEuchre, optional
        Used by :meth:`sample_root` (training normally passes precomputed roots).
    """

    num_players = 4

    def __init__(self, game: FourHandedEuchre | None = None) -> None:
        self.game = game or FourHandedEuchre()

    def sample_root(self, rng: np.random.Generator) -> tuple[DealRecord, int]:
        """Deal a random hand and return its root history."""
        return (deal_record(self.game, int(rng.integers(2**62))), 0)

    def is_terminal(self, h: tuple) -> bool:
        """Return whether a bid has ended the bidding."""
        return len(h) == 3

    def utility(self, h: tuple) -> tuple[float, float, float, float]:
        """Return each position's team payoff."""
        rec, step, alone = h
        v = rec.values[2 * step + alone]
        ms = step & 1  # the maker's seat parity (seat = step % 4)
        return (v if ms == 0 else -v, v if ms == 1 else -v,
                v if ms == 0 else -v, v if ms == 1 else -v)  # fmt: skip

    def current_player(self, h: tuple) -> int:
        """Return the position to bid (0-3)."""
        return h[1] % 4

    def infoset(self, h: tuple) -> tuple[int, ...]:
        """Return the bidder's :func:`bid_key`."""
        return h[0].keys[h[1]]

    def num_actions(self, h: tuple) -> int:
        """Return 2 for the stuck dealer, else 3."""
        return 2 if h[1] == 7 else 3

    def child(self, h: tuple, action: int) -> tuple:
        """Return the history after ``action`` (see :data:`ACTIONS`)."""
        rec, step = h
        if step == 7:
            return (rec, 7, action)
        if action == 0:
            return (rec, step + 1)
        return (rec, step, action - 1)


# ----------------------------------------------------------------- policies
@dataclass
class BiddingPolicy:
    """An average bidding strategy over :func:`bid_key` infosets.

    Parameters
    ----------
    table : dict
        Infoset key -> probabilities per action (see :data:`ACTIONS`).
    visits : dict
        Infoset key -> traversals that reached it during training.
    meta : dict
        Training metadata (abstraction, weighting, iterations, ...).
    """

    table: dict[tuple[int, ...], list[float]]
    visits: dict[tuple[int, ...], int]
    meta: dict[str, Any]

    def probs(self, key: tuple[int, ...], min_visits: int = 0) -> list[float] | None:
        """Return the action probabilities at ``key``, or None if unknown.

        Parameters
        ----------
        key : tuple of int
            Infoset key.
        min_visits : int, default 0
            Treat infosets reached fewer times than this as unknown.

        Returns
        -------
        list of float or None
            Probabilities per action.
        """
        p = self.table.get(key)
        if p is None or self.visits.get(key, 0) < min_visits:
            return None
        return p

    def probs_or_uniform(self, key: tuple[int, ...]) -> list[float]:
        """Return the probabilities at ``key``, uniform if never visited."""
        p = self.table.get(key)
        if p is not None:
            return p
        n = 2 if key[0] == 2 and key[1] == 4 else 3
        return [1.0 / n] * n

    @classmethod
    def from_solver(cls, solver: MCCFR, meta: dict[str, Any] | None = None) -> BiddingPolicy:
        """Return the solver's average strategy as a policy."""
        return cls(solver.average_strategy(), {k: n.visits for k, n in solver.nodes.items()},
                   dict(meta or {}))  # fmt: skip


def save_strategy(path: str | Path, solver: MCCFR, meta: dict[str, Any]) -> Path:
    """Write the solver's tables to ``strategy.npz``.

    Parameters
    ----------
    path : str or Path
        File to write.
    solver : MCCFR
        Trained solver.
    meta : dict
        Metadata stored as JSON (``abstraction`` and ``iterations`` are added).

    Returns
    -------
    Path
        The file written.
    """
    keys = list(solver.nodes)
    regret = np.full((len(keys), 3), np.nan)
    ssum = np.full((len(keys), 3), np.nan)
    for i, k in enumerate(keys):
        node = solver.nodes[k]
        regret[i, : len(node.regret)] = node.regret
        ssum[i, : len(node.strategy_sum)] = node.strategy_sum
    meta = {**meta, "abstraction": ABSTRACTION, "iterations": solver.iterations,
            "weighting": solver.weighting}  # fmt: skip
    path = Path(path)
    np.savez_compressed(
        path,
        keys=np.array([key_name(k) for k in keys]),
        n_actions=np.array([len(solver.nodes[k].regret) for k in keys], dtype=np.int8),
        regret=regret,
        strategy_sum=ssum,
        visits=np.array([solver.nodes[k].visits for k in keys], dtype=np.int64),
        meta=np.array(json.dumps(meta)),
    )
    return path


def _load_tables(path: str | Path):
    with np.load(Path(path), allow_pickle=False) as z:
        keys = [tuple(int(x) for x in s.split("|")) for s in z["keys"]]
        meta = json.loads(str(z["meta"]))
        return keys, z["n_actions"], z["regret"], z["strategy_sum"], z["visits"], meta


def load_solver(path: str | Path) -> MCCFR:
    """Rebuild a :class:`MCCFR` from ``strategy.npz`` to continue training.

    Parameters
    ----------
    path : str or Path
        A file written by :func:`save_strategy`.

    Returns
    -------
    MCCFR
        Solver with the saved tables, weighting and iteration count.
    """
    keys, n_act, regret, ssum, visits, meta = _load_tables(path)
    nodes = {k: InfosetNode(list(map(float, regret[i, : n_act[i]])),
                            list(map(float, ssum[i, : n_act[i]])), int(visits[i]))
             for i, k in enumerate(keys)}  # fmt: skip
    return MCCFR(BiddingGame(), meta.get("weighting", "linear"), nodes, meta["iterations"])


@cache
def load_strategy(path: str | Path) -> BiddingPolicy:
    """Load the average strategy of ``strategy.npz`` (cached per path).

    Parameters
    ----------
    path : str or Path
        A file written by :func:`save_strategy`.

    Returns
    -------
    BiddingPolicy
        The average strategy.

    Raises
    ------
    ValueError
        If the file was written with another abstraction version.
    """
    keys, n_act, _, ssum, visits, meta = _load_tables(path)
    if meta.get("abstraction") != ABSTRACTION:
        raise ValueError(f"{path} uses abstraction {meta.get('abstraction')!r}, "
                         f"not {ABSTRACTION!r}")  # fmt: skip
    table, vis = {}, {}
    for i, k in enumerate(keys):
        s = ssum[i, : n_act[i]]
        total = float(s.sum())
        table[k] = [float(x) / total for x in s] if total > 0 else [1.0 / n_act[i]] * n_act[i]
        vis[k] = int(visits[i])
    return BiddingPolicy(table, vis, meta)


def default_policy() -> BiddingPolicy:
    """Return the shipped policy (:data:`DEFAULT_STRATEGY`), loaded once."""
    return load_strategy(DEFAULT_STRATEGY)


def bid_distribution(
    game: FourHandedEuchre,
    state: FourHandedState,
    policy: BiddingPolicy | None = None,
    min_visits: int = MIN_VISITS,
) -> tuple[list[tuple[int, float]], bool]:
    """Return the CFR bidder's probabilities over the legal bids of the seat to act.

    Parameters
    ----------
    game : FourHandedEuchre
        The game.
    state : FourHandedState
        A bidding-phase state.
    policy : BiddingPolicy, optional
        The strategy; default :func:`default_policy`.
    min_visits : int, default :data:`MIN_VISITS`
        Infosets visited fewer times in training fall back to the heuristic bot's bid
        (probability 1).

    Returns
    -------
    pairs : list of (int, float)
        ``(action, probability)`` for the actions the strategy may take, summing to 1:
        in round 1 pass, order up and order up alone; in round 2 pass (not for the stuck
        dealer) and naming :func:`best_suit`, with or without a partner. Actions the
        strategy never takes (other suits) are left out.
    fallback : bool
        True when the infoset was too rarely trained and the point count decided.
    """
    pol = policy if policy is not None else default_policy()
    probs = pol.probs(state_key(state), min_visits)
    legal = game.legal_actions(state)
    if probs is not None:
        if state.phase == Phase.BID_R1:
            actions = [PASS, ORDER_UP, ORDER_ALONE]
        else:
            s = best_suit(state.hands[state.to_act], EUCHRE_SPEC.suit(state.upcard))
            actions = [CALL_BASE + s, CALL_ALONE_BASE + s]
            if len(probs) == 3:
                actions = [PASS, *actions]
        pairs = [(a, p) for a, p in zip(actions, probs, strict=True) if a in legal]
        total = sum(p for _, p in pairs)
        if total > 0:
            return [(a, p / total) for a, p in pairs], False
    return [(HeuristicAgent().bid(game, state), 1.0)], True


# ----------------------------------------------------------------- inference (M3)
def _bid_hands(world: FourHandedState) -> list[int]:
    """Each seat's cards at bidding time (current hand plus the cards it played)."""
    hands = list(world.hands)
    seen_bid = False
    for seat, a in world.history:
        if a >= ORDER_UP:
            seen_bid = seen_bid or a != PASS
            continue
        if seen_bid and a >= 0 and world.played >> a & 1:
            hands[seat] |= 1 << a
    return hands


def bid_likelihood(
    world: FourHandedState,
    observer: int,
    policy: BiddingPolicy,
    floor: float = 0.01,
) -> float:
    """Return the probability that the other seats bid as they did in ``world``.

    Each other seat's bids (passes included) are scored with ``policy`` on the hand
    that seat held when bidding in this world (its hand plus the cards it has played;
    the dealer who picked up is scored on its kept hand). This is the M3 world weight.

    Parameters
    ----------
    world : FourHandedState
        A fully dealt state (e.g. from :meth:`FourHandedEuchre.determinize`).
    observer : int
        Seat whose own bids are not scored.
    policy : BiddingPolicy
        The bidders' assumed policy.
    floor : float, default 0.01
        Lowest factor per bid, so a bid the policy never makes (or a round-2 call in a
        suit other than :func:`best_suit`) does not rule a world out.

    Returns
    -------
    float
        Product of the bid probabilities (each at least ``floor``).
    """
    hands = _bid_hands(world)
    up_suit = EUCHRE_SPEC.suit(world.upcard)
    w = 1.0
    k = 0
    for seat, a in world.history:
        if a < ORDER_UP:
            continue
        rnd, pos = k // 4 + 1, position(seat, world.dealer)
        k += 1
        if seat == observer:
            continue
        post = rnd == 1 and pos == 4 and world.picked_up and a != PASS
        hand = hands[seat]
        key = bid_key(hand, world.upcard, pos, rnd, post_discard=post)
        p = policy.probs_or_uniform(key)
        stuck = rnd == 2 and pos == 4
        if a == PASS:
            q = p[0]
        elif a in (ORDER_UP, ORDER_ALONE):
            q = p[1 if a == ORDER_UP else 2]
        else:
            alone = a >= CALL_ALONE_BASE
            suit = a - (CALL_ALONE_BASE if alone else CALL_BASE)
            idx = (1 if alone else 0) + (0 if stuck else 1)
            q = p[idx] if suit == best_suit(hand, up_suit) else 0.0
        w *= max(q, floor)
    return w


# ----------------------------------------------------------------- probe
def _seat_q(rec: DealRecord, i: int, pol_at) -> tuple:
    """Values for position ``i`` on one deal: (w1, Q1 parts, w2, Q2)."""
    sign = [1.0 if (k & 1) == (i & 1) else -1.0 for k in range(4)]

    def u(k: int, alone: int) -> float:
        return sign[k % 4] * rec.values[2 * k + alone]

    def run(lo: int, hi: int) -> tuple[float, float]:
        """Return the value of the others' bids at steps lo..hi-1 and P(all pass)."""
        val, reach = 0.0, 1.0
        for k in range(lo, hi):
            p = pol_at(rec.keys[k])
            if k == 7:
                val += reach * (p[0] * u(7, 0) + p[1] * u(7, 1))
                reach = 0.0
            else:
                val += reach * (p[1] * u(k, 0) + p[2] * u(k, 1))
                reach *= p[0]
        return val, reach

    _, pre = run(0, i)
    s2 = i + 4
    between, p_between = run(i + 1, s2)
    if s2 == 7:
        q2 = (u(7, 0), u(7, 1))
    else:
        after, _ = run(s2 + 1, 8)
        q2 = (after, u(s2, 0), u(s2, 1))
    return pre, between, p_between, q2, (u(i, 0), u(i, 1))


def _gain(recs: Sequence[DealRecord], qs: list, i: int, pol_at, br1: dict, br2: dict) -> float:
    """Mean gain of the best response (``br1``, ``br2``) over the policy at position ``i``."""
    total = 0.0
    for rec, (pre, btw, pb, q2, q1) in zip(recs, qs, strict=True):
        k1, k2 = rec.keys[i], rec.keys[i + 4]
        p1, p2 = pol_at(k1), pol_at(k2)
        v2_sig = sum(p * v for p, v in zip(p2, q2, strict=True))
        v1_sig = sum(p * v for p, v in zip(p1, (btw + pb * v2_sig, *q1), strict=True))
        a2 = br2.get(k2)
        v2_br = q2[a2] if a2 is not None else v2_sig
        q_br = (btw + pb * v2_br, *q1)
        a1 = br1.get(k1)
        v1_sig_br = sum(p * v for p, v in zip(p1, q_br, strict=True))
        v1_br = q_br[a1] if a1 is not None else v1_sig_br
        total += pre * (v1_br - v1_sig)
    return total / max(len(recs), 1)


def probe(
    records: Sequence[DealRecord],
    policy: BiddingPolicy,
    held_out: Sequence[DealRecord] | None = None,
) -> dict[str, Any]:
    """Fit a single-seat best response per position and measure its gain.

    Parameters
    ----------
    records : Sequence[DealRecord]
        Deals the best response is fitted on.
    policy : BiddingPolicy
        The average strategy (unvisited infosets uniform).
    held_out : Sequence[DealRecord], optional
        Deals the fitted response is also scored on.

    Returns
    -------
    dict
        ``gain_fit`` and ``gain_held_out`` (mean over the four positions, points per
        deal for the deviating seat's team) and per position ``by_position``.
    """
    pol_at = policy.probs_or_uniform
    out: dict[str, Any] = {"by_position": {}}
    fit_all, held_all = [], []
    for i in range(4):
        qs = [_seat_q(r, i, pol_at) for r in records]
        s2_sums: dict[tuple, list[float]] = {}
        for rec, (pre, _, pb, q2, _) in zip(records, qs, strict=True):
            acc = s2_sums.setdefault(rec.keys[i + 4], [0.0] * len(q2))
            for a, v in enumerate(q2):
                acc[a] += pre * pb * v
        br2 = {k: int(np.argmax(v)) for k, v in s2_sums.items()}
        s1_sums: dict[tuple, list[float]] = {}
        for rec, (pre, btw, pb, q2, q1) in zip(records, qs, strict=True):
            k2 = rec.keys[i + 4]
            v2 = q2[br2[k2]]
            q = (btw + pb * v2, *q1)
            acc = s1_sums.setdefault(rec.keys[i], [0.0, 0.0, 0.0])
            for a, v in enumerate(q):
                acc[a] += pre * v
        br1 = {k: int(np.argmax(v)) for k, v in s1_sums.items()}

        g_fit = _gain(records, qs, i, pol_at, br1, br2)
        row = {"gain_fit": g_fit}
        fit_all.append(g_fit)
        if held_out is not None:
            hq = [_seat_q(r, i, pol_at) for r in held_out]
            g_held = _gain(held_out, hq, i, pol_at, br1, br2)
            row["gain_held_out"] = g_held
            held_all.append(g_held)
        out["by_position"][i + 1] = row
    out["gain_fit"] = float(np.mean(fit_all))
    out["gain_held_out"] = float(np.mean(held_all)) if held_all else None
    return out


def call_curves(records: Sequence[DealRecord], policy: BiddingPolicy) -> dict[str, Any]:
    """Return the policy's call rates per role and per point count.

    Every role is scored on every deal (earlier seats forced to pass, as in the
    bidding study), with the heuristic's rule on the same deals for comparison.

    Parameters
    ----------
    records : Sequence[DealRecord]
        Deals.
    policy : BiddingPolicy
        Average strategy.

    Returns
    -------
    dict
        Role -> ``n``, ``call`` (probability of a call, alone included), ``alone``,
        ``heuristic_call`` and ``by_count`` (count, n, mean call and alone probability).
    """
    h = HeuristicAgent()
    out = {}
    for k, role in enumerate(ROLES):
        rnd, stuck = k // 4 + 1, k == 7
        thr = h.order_threshold if rnd == 1 else h.call_threshold
        calls, alones, heur = [], [], []
        by: dict[int, list[float]] = {}
        for rec in records:
            p = policy.probs_or_uniform(rec.keys[k])
            c, a = (1.0, p[1]) if stuck else (p[1] + p[2], p[2])
            calls.append(c)
            alones.append(a)
            heur.append(1.0 if stuck or rec.counts[k] >= thr else 0.0)
            b = by.setdefault(rec.counts[k], [0, 0.0, 0.0])
            b[0] += 1
            b[1] += c
            b[2] += a
        out[role] = {
            "n": len(records),
            "call": float(np.mean(calls)) if calls else None,
            "alone": float(np.mean(alones)) if alones else None,
            "heuristic_call": float(np.mean(heur)) if heur else None,
            "heuristic_t": None if stuck else thr,
            "by_count": [
                {"count": c, "n": v[0], "call": v[1] / v[0], "alone": v[2] / v[0]}
                for c, v in sorted(by.items())
            ],
        }
    return out


# ----------------------------------------------------------------- training
def train_bidding(
    n_deals: int,
    *,
    run_id: str,
    out_dir: str | Path = "results",
    seed: int = 0,
    weighting: str = "linear",
    checkpoints: int = 10,
    probe_deals: int = 5000,
    workers: int | None = None,
    game: FourHandedEuchre | None = None,
    progress: bool = True,
) -> Path:
    """Train the M2 bidder and write ``results/<run_id>/``.

    Deals ``seed .. seed + n_deals - 1`` are the training iterations (one deal per
    iteration, each position traversed once). Their leaf payoffs are computed by
    ``workers`` processes while the main process runs MCCFR. The probe uses deals from
    ``seed + 10**9`` (fit) and ``seed + 2 * 10**9`` (held out).

    Parameters
    ----------
    n_deals : int
        Training iterations.
    run_id : str
        Output folder name.
    out_dir : str or Path, default "results"
        Results directory.
    seed : int, default 0
        Base seed.
    weighting : {"vanilla", "linear", "plus"}, default "linear"
        MCCFR weighting.
    checkpoints : int, default 10
        Probe this many times after training starts, spaced geometrically from 1,000
        deals to ``n_deals`` (and once before training).
    probe_deals : int, default 5000
        Deals in each probe set.
    workers : int, optional
        Worker processes (default: all cores).
    game : FourHandedEuchre, optional
        Game (standard rules by default).
    progress : bool, default True
        Print progress to stderr.

    Returns
    -------
    Path
        The run folder, holding ``manifest.json`` (``kind = "cfr_bidding"``),
        ``strategy.npz``, ``curve.csv`` and ``calls.json``.
    """
    import pandas as pd

    import cardsim
    from cardsim.analysis.study import _git_info
    from cardsim.core.config import config_to_dict

    game = game or FourHandedEuchre()
    workers = workers or os.cpu_count() or 1
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    fit = list(deal_records(game, range(seed + 10**9, seed + 10**9 + probe_deals), workers))
    held = list(deal_records(game, range(seed + 2 * 10**9, seed + 2 * 10**9 + probe_deals),
                             workers))  # fmt: skip
    solver = MCCFR(BiddingGame(game), weighting=weighting)
    rng = np.random.default_rng(seed)
    curve = []

    def checkpoint() -> None:
        pol = BiddingPolicy.from_solver(solver)
        pr = probe(fit, pol, held)
        row = {"iterations": solver.iterations, "infosets": len(solver.nodes),
               "seconds": round(time.perf_counter() - start, 1),
               "gain_fit": pr["gain_fit"], "gain_held_out": pr["gain_held_out"]}  # fmt: skip
        for pos, r in pr["by_position"].items():
            row[f"held_out_p{pos}"] = r.get("gain_held_out")
        curve.append(row)
        if progress:
            print(f"  {row['iterations']} deals, {row['infosets']} infosets, probe "
                  f"fit {row['gain_fit']:.4f} held-out {row['gain_held_out']:.4f}, "
                  f"{row['seconds']}s", file=sys.stderr)  # fmt: skip

    checkpoint()
    marks = {int(x) for x in np.geomspace(min(1000, n_deals), n_deals, max(checkpoints, 1))}
    roots = ((rec, 0) for rec in deal_records(game, range(seed, seed + n_deals), workers,
                                                 chunk=2000))  # fmt: skip

    def maybe(s: MCCFR) -> None:
        if s.iterations in marks:
            checkpoint()

    solver.train(n_deals, rng=rng, roots=roots, callback=maybe, every=1)
    if curve[-1]["iterations"] != solver.iterations:
        checkpoint()
    elapsed = time.perf_counter() - start
    meta = {"run_id": run_id, "seed": seed, "n_deals": n_deals}
    save_strategy(run_dir / "strategy.npz", solver, meta)
    pd.DataFrame(curve).to_csv(run_dir / "curve.csv", index=False)
    pol = BiddingPolicy.from_solver(solver)
    (run_dir / "calls.json").write_text(json.dumps(call_curves(held, pol), indent=1) + "\n")
    manifest = {
        "schema_version": "1.0",
        "run_id": run_id,
        "kind": "cfr_bidding",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "game": game.name,
        "config": config_to_dict(game.config),
        "abstraction": ABSTRACTION,
        "weighting": weighting,
        "n_deals": n_deals,
        "seed": seed,
        "probe_deals": probe_deals,
        "infosets": len(solver.nodes),
        "final_probe": curve[-1],
        "workers": workers,
        "elapsed_seconds": round(elapsed, 2),
        "cardsim_version": cardsim.__version__,
        **_git_info(),
        "python_version": platform.python_version(),
        "notes": [
            "bidding abstraction: hand buckets per step (see cfr_bidding.bid_key); "
            "round 2 calls only the hand's best suit; the discard is the heuristic's",
            "leaf payoffs are double-dummy (every hand known), which flatters play",
            "probe: single-seat best response over the abstraction, others fixed; the "
            "fit-set gain is biased up, the held-out gain is a lower bound",
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run_dir
