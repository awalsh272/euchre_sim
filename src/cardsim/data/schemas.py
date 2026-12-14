"""Schema 1 of the decision datasets and of the web app's raw hand records.

Each table is a pydantic model (one row, with its invariants) and an Arrow schema (the
Parquet columns). The two agree column for column (a test checks it).

The tables serve two readers: **training** (a network reads the decider's view and the
labels as tensors) and **analytics** (DuckDB, pandas or Polars query the columns). So
every column a model or a query uses is typed and flat or fixed-shape: the decider's
view (``infoset``) is an Arrow struct of int8 card ids, int32 card bitmasks and
fixed-size lists, which converts to arrays with no parsing; action ids are a dense space
per variant (:data:`N_ACTIONS`), so a label list aligned with ``legal`` scatters into a
fixed-length vector; readable names (``legal_names``, ``action_name``) and the stats
features (``seat_role``, ``point_count``, ``alone``, ``play_type``) are plain columns for
queries. Only the replay inputs of ``deals`` (``rules``, ``deal``), which no model or
query reads column by column, are canonical JSON text; :func:`to_arrow_row` and
:func:`from_arrow_row` convert.

Cards are ids 0-23 (``EUCHRE_SPEC``: suit * 6 + rank, suits ``C D H S``, ranks
``9 T J Q K A``) and -1 for none; a hand or a set of cards is a bitmask of those ids.

Tables
------
:class:`DealRow`
    One row per deal: the rules, the whole deal (as :mod:`cardsim.web.hand_log` writes
    it, so the variant's ``deal_from_record`` rebuilds it), every action, the policy of
    each seat and the outcome. Replaying ``actions[:at]`` on the deal gives the state of
    any decision, whatever happens later to the dealing RNG.
:class:`DecisionRow`
    One row per decision: keys, the decider's view (``infoset``), the legal moves and the
    move made, and, when labelled, the solver's value of every legal move (lists aligned
    with ``legal``; units are the decider's net points for the hand, as the review's
    ``ev``), with the label's provenance and the targets derived from it.
:class:`ReferenceRow`
    Independent labels for test decisions (another seed stream, more worlds), so a
    policy's regret on test is not measured with the worlds that chose PIMC's move.
:class:`DatasetCard`
    ``card.json`` of a generated dataset: what made it, its splits, counts and files.
:class:`RawHandRecord`
    One line of a web hand log (``schema`` 1 or 2, both variants).

The layout of a dataset on disk and the meaning of every column are in
``docs/datasets.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "DEALS_SCHEMA",
    "DECISIONS_SCHEMA",
    "EV_BOUND",
    "FORBIDDEN_SEEDS",
    "GENERATION_SEED_START",
    "INFOSET_VERSION",
    "JSON_COLUMNS",
    "N_ACTIONS",
    "N_SEATS",
    "REFERENCE_SCHEMA",
    "SCHEMA_VERSION",
    "SPLITS",
    "TABLES",
    "VARIANT_COLUMNS",
    "DatasetCard",
    "DealRow",
    "DecisionRow",
    "Infoset2H",
    "Infoset4H",
    "RawHandRecord",
    "ReferenceRow",
    "canonical_json",
    "decisions_schema",
    "from_arrow_row",
    "infoset_key",
    "make_decision_id",
    "rules_hash",
    "split_bucket",
    "split_for",
    "to_arrow_row",
]

SCHEMA_VERSION = "1"
"""str: Version of the dataset tables (bump on an incompatible change)."""

Variant = Literal["two_handed", "four_handed"]
Source = Literal["solver", "bot", "human"]
Kind = Literal["bid", "discard", "play"]
Line = Literal["selfplay", "final", "first", "undone"]
Split = Literal["train", "val", "test"]
SPLITS: tuple[str, ...] = ("train", "val", "test")
"""tuple of str: The splits, in order."""

N_SEATS = {"two_handed": 2, "four_handed": 4}
"""dict: Seats per variant."""

N_ACTIONS = {"two_handed": 29, "four_handed": 35}
"""dict: Size of each variant's action space: two-handed 0-23 play a card, 24-27 call
clubs/diamonds/hearts/spades, 28 pass; four-handed 0-23 play or discard a card, 24 order
up, 25 order up alone, 26-29 call a suit, 30-33 call it alone, 34 pass. A variant missing
here has no decisions table yet."""

INFOSET_VERSION = {"two_handed": "1", "four_handed": "1"}
"""dict: Version of each variant's ``infoset`` layout (bump on any change to it)."""

EV_BOUND = {"two_handed": 2.0, "four_handed": 4.0}
"""dict: Largest possible net points for one hand, per variant (a label's ``|ev|`` bound)."""

GENERATION_SEED_START = 1_000_000
"""int: Generated datasets take deal seeds from here up."""

FORBIDDEN_SEEDS: tuple[tuple[int, int], ...] = ((0, 9_999), (200_000, 299_999))
"""tuple: Deal seed ranges (inclusive) never generated: the bid studies the rule bots
were fitted on, and the seeds reserved for evaluation tournaments."""

_HUMAN_LINES = ("final", "first", "undone")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TOL = 1e-9


# ---------------------------------------------------------------------- helpers
def canonical_json(obj: Any) -> str:
    """Return the canonical JSON of ``obj``: sorted keys, no spaces, UTF-8 kept.

    Parameters
    ----------
    obj : Any
        JSON-serializable value.

    Returns
    -------
    str
        The JSON text (the same for equal values).
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rules_hash(rules: dict[str, Any]) -> str:
    """Return the SHA-256 of a rules dict's canonical JSON.

    Parameters
    ----------
    rules : dict
        Config fields (``config_to_dict``).

    Returns
    -------
    str
        Hex digest.
    """
    return _sha256(canonical_json(rules))


def infoset_key(infoset: dict[str, Any]) -> str:
    """Return the SHA-256 of an information set's canonical JSON.

    Two decisions with the same view of the game have the same key.

    Parameters
    ----------
    infoset : dict
        The decider's view.

    Returns
    -------
    str
        Hex digest.
    """
    return _sha256(canonical_json(infoset))


def make_decision_id(deal_id: str, line: str, line_no: int, at: int) -> str:
    """Return a decision's id: SHA-256 of ``deal_id|line|line_no|at``.

    Parameters
    ----------
    deal_id : str
        The deal (``<dataset>/<version>:<seed>``, or a hand log's ``hand_id``).
    line : str
        ``"selfplay"``, or for a human hand ``"final"``, ``"first"`` or ``"undone"``.
    line_no : int
        Which line of that kind (a hand can have several undone lines); 0 otherwise.
    at : int
        Index of the decision in the line's action list.

    Returns
    -------
    str
        Hex digest.
    """
    return _sha256(f"{deal_id}|{line}|{line_no}|{at}")


def split_bucket(variant: str, deal_seed: int) -> int:
    """Return a deal's split bucket, 0-99, from a hash of (``variant``, ``deal_seed``).

    Parameters
    ----------
    variant : str
        Variant name.
    deal_seed : int
        Seed the deal was dealt from.

    Returns
    -------
    int
        Bucket; 0-89 train, 90-94 val, 95-99 test.
    """
    return int(_sha256(f"{variant}:{int(deal_seed)}")[:16], 16) % 100


def split_for(variant: str, deal_seed: int) -> str:
    """Return a deal's split: ``"train"`` (90%), ``"val"`` (5%) or ``"test"`` (5%).

    The split depends only on the deal, so every decision of a deal is in one split, any
    seed range yields all three, and a later version over more seeds extends each split.

    Parameters
    ----------
    variant : str
        Variant name.
    deal_seed : int
        Seed the deal was dealt from.

    Returns
    -------
    str
        The split.
    """
    b = split_bucket(variant, deal_seed)
    return "train" if b < 90 else "val" if b < 95 else "test"


def _finite(name: str, xs: list[float]) -> None:
    if not all(math.isfinite(x) for x in xs):
        raise ValueError(f"{name} has a value that is not finite")


def _seed_forbidden(seed: int) -> bool:
    return any(a <= seed <= b for a, b in FORBIDDEN_SEEDS)


# ---------------------------------------------------------------------- dataset rows
class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DealRow(_Row):
    """One deal of a dataset (or one logged human hand).

    Attributes
    ----------
    deal_id : str
        ``<dataset>/<version>:<deal_seed>`` for generated deals; the hand log's
        ``hand_id`` for human hands.
    variant : str
        ``"two_handed"`` or ``"four_handed"``.
    source : str
        ``"solver"`` or ``"bot"`` (generated) or ``"human"`` (the web app).
    rules : dict
        The game's config fields (``config_to_dict``).
    rules_hash : str
        :func:`rules_hash` of ``rules``.
    deal_seed : int or None
        Seed the deal was dealt from (``None`` for human hands).
    dealer : int
        Dealer seat (as in ``deal``).
    deal : dict
        The whole deal, every card, as the variant's ``deal_record`` writes it.
    actions : list of [int, int]
        Every ``[seat, action]`` of the hand, in order.
    complete : bool
        The actions end the hand.
    policy : list of str
        The policy of each seat (``"human"`` for the person in a human hand).
    points : list of float or None
        Points each seat scored (``game.returns``), when complete.
    tricks : list of int or None
        Tricks won (``state.tricks_won``: per seat two-handed, per side four-handed).
    split : str or None
        ``train``, ``val`` or ``test`` (:func:`split_for`); ``None`` for human hands.
    cardsim_version, git_sha, environment, created_at : str
        What wrote the row and when (``environment`` is the hand log's for human rows).
    raw_sha256 : str or None
        Human rows: SHA-256 of the hand's record as :func:`canonical_json` (the raw
        source the row was graded from). ``None`` for generated deals and for rows
        graded before it was added (optional column, added after schema 1 shipped).
    """

    deal_id: str
    variant: Variant
    source: Source
    rules: dict[str, Any]
    rules_hash: str
    deal_seed: int | None
    dealer: int = Field(ge=0, le=3)
    deal: dict[str, Any]
    actions: list[tuple[int, int]]
    complete: bool
    policy: list[str]
    points: list[float] | None
    tricks: list[int] | None
    split: Split | None
    cardsim_version: str
    git_sha: str | None
    environment: str | None
    created_at: str
    raw_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _check(self) -> DealRow:
        n = N_SEATS[self.variant]
        if self.rules_hash != rules_hash(self.rules):
            raise ValueError("rules_hash does not match rules")
        if self.dealer >= n or self.deal.get("dealer") != self.dealer:
            raise ValueError("dealer does not match the deal")
        if len(self.policy) != n:
            raise ValueError(f"policy needs one entry per seat ({n})")
        if any(not 0 <= p < n for p, _ in self.actions):
            raise ValueError("an action's seat is out of range")
        if self.complete and (self.points is None or self.tricks is None):
            raise ValueError("a complete deal needs points and tricks")
        if self.points is not None:
            if len(self.points) != n:
                raise ValueError(f"points needs one entry per seat ({n})")
            _finite("points", self.points)
        if self.source == "human":
            if self.deal_seed is not None or self.split is not None:
                raise ValueError("a human hand has no deal_seed or split")
            return self
        if self.deal_seed is None:
            raise ValueError("a generated deal needs its deal_seed")
        if not re.fullmatch(rf"[\w.-]+/[\w.-]+:{self.deal_seed}", self.deal_id):
            raise ValueError("deal_id is not <dataset>/<version>:<deal_seed>")
        if _seed_forbidden(self.deal_seed):
            raise ValueError(f"deal_seed {self.deal_seed} is in a reserved range")
        if self.split != split_for(self.variant, self.deal_seed):
            raise ValueError("split does not match split_for(variant, deal_seed)")
        return self


class Infoset2H(_Row):
    """What the decider sees in two-handed euchre, seats relative to the decider.

    Built from the game state by :func:`cardsim.data.infoset.infoset_from_state` (and
    from nothing else the decider cannot see). "Opp" is the other seat.

    Attributes
    ----------
    am_dealer : bool
        The decider dealt.
    phase : int
        0 non-dealer bids, 1 dealer bids, 2 play.
    trump : int
        Trump suit (0-3 = C D H S) or -1 before it is called.
    caller : int
        -1 nobody yet, 0 the decider, 1 the opponent.
    hand : int
        Bitmask of the decider's hand.
    my_up, opp_up : list of int
        Face-up card on each of the 4 stacks, or -1.
    my_covered, opp_covered : list of bool
        Each stack still has an unseen face-down card.
    opp_hand_size : int
        Cards in the opponent's hand.
    trick_lead : int
        The card led to the current trick when the decider follows, else -1.
    leader : int
        Who leads the current trick (0 decider, 1 opponent; -1 while bidding).
    tricks_won : list of int
        [decider, opponent].
    played : int
        Bitmask of every card played so far.
    shown_out : list of int
        [decider, opponent]: 4-bit masks of effective suits each failed to follow.
    hist_seat, hist_action : list of int
        Every action so far (bids and plays, all public), who (0 decider, 1 opponent)
        and the action id, in order.
    """

    am_dealer: bool
    phase: int = Field(ge=0, le=2)
    trump: int = Field(ge=-1, le=3)
    caller: int = Field(ge=-1, le=1)
    hand: int = Field(ge=0, lt=1 << 24)
    my_up: list[int] = Field(min_length=4, max_length=4)
    opp_up: list[int] = Field(min_length=4, max_length=4)
    my_covered: list[bool] = Field(min_length=4, max_length=4)
    opp_covered: list[bool] = Field(min_length=4, max_length=4)
    opp_hand_size: int = Field(ge=0, le=4)
    trick_lead: int = Field(ge=-1, le=23)
    leader: int = Field(ge=-1, le=1)
    tricks_won: list[int] = Field(min_length=2, max_length=2)
    played: int = Field(ge=0, lt=1 << 24)
    shown_out: list[int] = Field(min_length=2, max_length=2)
    hist_seat: list[int]
    hist_action: list[int]

    @model_validator(mode="after")
    def _check(self) -> Infoset2H:
        if any(not -1 <= c <= 23 for c in self.my_up + self.opp_up):
            raise ValueError("a face-up card is not a card id or -1")
        if len(self.hist_seat) != len(self.hist_action):
            raise ValueError("hist_seat is not aligned with hist_action")
        if any(s not in (0, 1) for s in self.hist_seat):
            raise ValueError("hist_seat holds 0 (decider) or 1 (opponent)")
        if any(not 0 <= a < N_ACTIONS["two_handed"] for a in self.hist_action):
            raise ValueError("hist_action is not an action id")
        if self.hand & self.played:
            raise ValueError("a card is both in hand and played")
        return self


class Infoset4H(_Row):
    """What the decider sees in four-handed euchre, seats relative to the decider.

    Built by :func:`cardsim.data.replay.infoset_from_state`. Relative seats: 0 the
    decider, 1 the left opponent, 2 the partner, 3 the right opponent; sides: 0 the
    decider's, 1 the other.

    Attributes
    ----------
    dealer : int
        The dealer (relative seat).
    phase : int
        0 bidding round 1, 1 the dealer's discard, 2 bidding round 2, 3 play.
    upcard : int
        The turned-up card.
    picked_up : bool
        The dealer picked it up.
    trump : int
        Trump suit (0-3) or -1.
    maker : int
        Maker (relative seat) or -1.
    alone : bool
        The maker goes alone.
    out : int
        The seat sitting out (relative) or -1.
    hand : int
        Bitmask of the decider's hand.
    discard : int
        The decider's own discard when they dealt and picked up, else -1.
    hand_sizes : list of int
        Cards in each seat's hand (relative seats).
    trick : list of int
        Cards played to the current trick, in order.
    leader : int
        Who leads the current trick (relative; -1 before play).
    tricks_won : list of int
        [the decider's side, the other side].
    played : int
        Bitmask of every card played so far.
    shown_out : list of int
        4-bit masks of effective suits each seat failed to follow (relative seats).
    hist_seat, hist_action : list of int
        Every public action so far, who (relative) and the action id; another seat's
        discard is -1.
    """

    dealer: int = Field(ge=0, le=3)
    phase: int = Field(ge=0, le=3)
    upcard: int = Field(ge=0, le=23)
    picked_up: bool
    trump: int = Field(ge=-1, le=3)
    maker: int = Field(ge=-1, le=3)
    alone: bool
    out: int = Field(ge=-1, le=3)
    hand: int = Field(ge=0, lt=1 << 24)
    discard: int = Field(ge=-1, le=23)
    hand_sizes: list[int] = Field(min_length=4, max_length=4)
    trick: list[int] = Field(max_length=3)
    leader: int = Field(ge=-1, le=3)
    tricks_won: list[int] = Field(min_length=2, max_length=2)
    played: int = Field(ge=0, lt=1 << 24)
    shown_out: list[int] = Field(min_length=4, max_length=4)
    hist_seat: list[int]
    hist_action: list[int]


INFOSETS: dict[str, type[_Row]] = {"two_handed": Infoset2H, "four_handed": Infoset4H}
"""dict: Variant -> its ``infoset`` model."""


class DecisionRow(_Row):
    """One decision: who decided what, from what view, and the solver's labels.

    Attributes
    ----------
    decision_id : str
        :func:`make_decision_id` of (``deal_id``, ``line``, ``line_no``, ``at``).
    variant, deal_id, deal_seed : str, str, int or None
        The deal (``deal_seed`` copied from it for filtering).
    at : int
        Index of the decision in the line's actions (the deal's ``actions`` for
        ``selfplay`` and ``final`` lines).
    seat : int
        Seat to act.
    kind : str
        ``"bid"``, ``"discard"`` or ``"play"``.
    round : int or None
        Bidding round (1 or 2) for bids.
    trick : int or None
        Trick number (0-based) for plays.
    line : str
        ``"selfplay"`` (generated), or ``"final"``, ``"first"`` or ``"undone"`` (human:
        the hand as it ended, a first choice later undone, a line discarded by an undo).
    line_no : int
        Which line of that kind (several undone lines in one hand); 0 otherwise.
    split : str or None
        The deal's split (``None`` for human rows).
    source : str
        ``"solver"``, ``"bot"`` or ``"human"``.
    policy : str
        Policy of the seat to act (``"human"`` for a person).
    actor : str or None
        Player id (the hand log's ``player``) for human rows.
    infoset : dict
        The decider's view only, seats relative to the decider (:class:`Infoset2H`
        for two-handed).
    infoset_key : str
        :func:`infoset_key` of ``infoset``.
    legal : list of int
        Legal action ids, sorted.
    legal_names : list of str
        Their names, aligned with ``legal``.
    action : int
        The move made.
    action_name : str
        Its name.
    forced : bool
        Only one legal move.
    ev, ev_se, ev_std, tricks, p_make : list of float or None
        Labels per legal move, aligned with ``legal``: mean net points for the decider,
        its standard error and standard deviation over worlds, expected tricks, chance
        the caller makes it. ``None`` when unlabelled.
    label_engine, n_worlds, world_mode, worlds, pass_mode, suit_rule, label_seed, \
label_git_sha, label_version
        Provenance of the labels.
    pimc_action : int or None
        The labelled best move (argmax ``ev``; ties as ``PIMCAgent``).
    value : float or None
        ``max(ev)``.
    ev_lost : float or None
        ``value - ev[action]``.
    grade : str or None
        The review's grade of ``action``.
    close_call : bool or None
        The review's close-call flag.
    seat_role : str or None
        Bids: the decider's role (``non_dealer``, ``dealer``...), as the player stats.
    point_count : int or None
        Bids: the point count of the best suit, as the player stats.
    alone : bool or None
        Bids: the move goes alone (four-handed).
    play_type : str or None
        Plays: the kind of play (lead, follow, trump in...), as the player stats.
    cardsim_version, git_sha, environment, created_at : str
        What wrote the row and when.
    advice_action : int or None
        Four-handed only: the move the advice recommends when another policy picks it
        (the CFR bidder's most likely bid), which can differ from ``pimc_action``.
    advice_p : list of float or None
        Four-handed only: that policy's probability of each legal move, aligned with
        ``legal`` (rounded to 4 places by the bidder).
    """

    decision_id: str
    variant: Variant
    deal_id: str
    deal_seed: int | None
    at: int = Field(ge=0)
    seat: int = Field(ge=0, le=3)
    kind: Kind
    round: int | None
    trick: int | None
    line: Line
    line_no: int = Field(ge=0)
    split: Split | None
    source: Source
    policy: str
    actor: str | None
    infoset: dict[str, Any]
    infoset_key: str
    legal: list[int] = Field(min_length=1)
    legal_names: list[str]
    action: int
    action_name: str
    forced: bool
    ev: list[float] | None = None
    ev_se: list[float] | None = None
    ev_std: list[float] | None = None
    tricks: list[float] | None = None
    p_make: list[float] | None = None
    label_engine: Literal["pimc"] | None = None
    n_worlds: int | None = Field(default=None, ge=1)
    world_mode: Literal["sample", "exhaustive"] | None = None
    worlds: Literal["bid", "uniform"] | None = None
    pass_mode: str | None = None
    suit_rule: str | None = None
    label_seed: int | None = None
    label_git_sha: str | None = None
    label_version: str | None = None
    pimc_action: int | None = None
    value: float | None = None
    ev_lost: float | None = None
    grade: str | None = None
    close_call: bool | None = None
    seat_role: str | None = None
    point_count: int | None = None
    alone: bool | None = None
    play_type: str | None = None
    cardsim_version: str
    git_sha: str | None
    environment: str | None
    created_at: str
    advice_action: int | None = None
    advice_p: list[float] | None = None

    @model_validator(mode="after")
    def _check(self) -> DecisionRow:
        if self.seat >= N_SEATS[self.variant]:
            raise ValueError("seat out of range for the variant")
        if self.variant not in INFOSETS:
            raise ValueError(f"schema {SCHEMA_VERSION} has no {self.variant} decisions yet")
        INFOSETS[self.variant].model_validate(self.infoset)
        if self.decision_id != make_decision_id(self.deal_id, self.line, self.line_no, self.at):
            raise ValueError("decision_id is not make_decision_id(deal_id, line, line_no, at)")
        if self.infoset_key != infoset_key(self.infoset):
            raise ValueError("infoset_key does not match infoset")
        self._check_keys()
        self._check_moves()
        self._check_advice()
        if self.ev is None:
            labels = ("ev_se", "ev_std", "tricks", "p_make", "pimc_action", "value", "ev_lost",
                      "label_engine", "n_worlds")  # fmt: skip
            if any(getattr(self, k) is not None for k in labels):
                raise ValueError("label fields without ev")
        else:
            self._check_labels()
        return self

    def _check_keys(self) -> None:
        if self.source == "human":
            if self.line not in _HUMAN_LINES:
                raise ValueError(f"a human row's line is one of {_HUMAN_LINES}")
            if not self.actor:
                raise ValueError("a human row needs its actor")
            if self.split is not None or self.deal_seed is not None:
                raise ValueError("a human row has no split or deal_seed")
        else:
            if self.line != "selfplay" or self.line_no != 0:
                raise ValueError("a generated row's line is selfplay, line_no 0")
            if self.actor is not None:
                raise ValueError("only human rows have an actor")
            if self.split is None or self.deal_seed is None:
                raise ValueError("a generated row needs its split and deal_seed")
        if self.kind == "bid" and self.round not in (1, 2):
            raise ValueError("a bid needs its round (1 or 2)")
        if self.kind != "bid" and self.round is not None:
            raise ValueError("only bids have a round")
        if self.kind == "play" and (self.trick is None or self.trick < 0):
            raise ValueError("a play needs its trick")
        if self.kind != "play" and self.trick is not None:
            raise ValueError("only plays have a trick")

    def _check_moves(self) -> None:
        if any(b <= a for a, b in zip(self.legal, self.legal[1:], strict=False)):
            raise ValueError("legal is not sorted and unique")
        if len(self.legal_names) != len(self.legal):
            raise ValueError("legal_names is not aligned with legal")
        if self.action not in self.legal:
            raise ValueError("action is not legal")
        if self.legal[-1] >= N_ACTIONS[self.variant] or self.legal[0] < 0:
            raise ValueError("a legal move is not an action id")
        if self.action_name != self.legal_names[self.legal.index(self.action)]:
            raise ValueError("action_name is not the action's name in legal_names")
        if self.forced != (len(self.legal) == 1):
            raise ValueError("forced must mean exactly one legal move")

    def _check_advice(self) -> None:
        if self.advice_action is None and self.advice_p is None:
            return
        if self.variant != "four_handed":
            raise ValueError("advice_action and advice_p are four-handed columns")
        if self.advice_action is not None and self.advice_action not in self.legal:
            raise ValueError("advice_action is not legal")
        if self.advice_p is not None:
            if len(self.advice_p) != len(self.legal):
                raise ValueError("advice_p is not aligned with legal")
            _finite("advice_p", self.advice_p)
            if any(not 0 <= x <= 1 + _TOL for x in self.advice_p):
                raise ValueError("advice_p is outside [0, 1]")

    def _check_labels(self) -> None:
        assert self.ev is not None
        n = len(self.legal)
        for name in ("ev", "ev_se", "ev_std", "tricks", "p_make"):
            xs = getattr(self, name)
            if xs is None:
                continue
            if len(xs) != n:
                raise ValueError(f"{name} is not aligned with legal")
            _finite(name, xs)
        bound = EV_BOUND[self.variant] + _TOL
        if any(abs(x) > bound for x in self.ev):
            raise ValueError(f"an ev is outside +-{EV_BOUND[self.variant]}")
        for name in ("ev_se", "ev_std", "tricks"):
            xs = getattr(self, name)
            if xs is not None and any(x < 0 for x in xs):
                raise ValueError(f"{name} is negative")
        if self.p_make is not None and any(not 0 <= x <= 1 for x in self.p_make):
            raise ValueError("p_make is outside [0, 1]")
        needed = ("label_engine", "n_worlds", "world_mode", "worlds", "label_version",
                  "pimc_action", "value")  # fmt: skip
        missing = [k for k in needed if getattr(self, k) is None]
        if missing:
            raise ValueError(f"a labelled row needs {', '.join(missing)}")
        best = max(self.ev)
        if not math.isclose(self.value, best, abs_tol=_TOL):  # type: ignore[arg-type]
            raise ValueError("value is not max(ev)")
        if self.pimc_action not in self.legal:
            raise ValueError("pimc_action is not legal")
        if not math.isclose(self.ev[self.legal.index(self.pimc_action)], best, abs_tol=_TOL):  # type: ignore[arg-type]
            raise ValueError("pimc_action does not have the best ev")
        if self.ev_lost is not None:
            lost = best - self.ev[self.legal.index(self.action)]
            if not math.isclose(self.ev_lost, lost, abs_tol=1e-6):
                raise ValueError("ev_lost is not value - ev[action]")


class ReferenceRow(_Row):
    """Independent labels of one test decision, joined by ``decision_id``.

    Attributes
    ----------
    decision_id : str
        The decision.
    ref_ev, ref_ev_se : list of float
        Mean net points and standard error per legal move (aligned with the decision's
        ``legal``).
    ref_n_worlds : int
        Worlds per move.
    ref_worlds : str
        ``"bid"`` or ``"uniform"`` world weighting.
    ref_seed : int
        Seed of the reference stream (not the label's).
    label_git_sha, label_version : str or None
        What computed them.
    created_at : str
        When.
    """

    decision_id: str
    ref_ev: list[float] = Field(min_length=1)
    ref_ev_se: list[float]
    ref_n_worlds: int = Field(ge=1)
    ref_worlds: Literal["bid", "uniform"]
    ref_seed: int
    label_git_sha: str | None
    label_version: str | None
    created_at: str

    @model_validator(mode="after")
    def _check(self) -> ReferenceRow:
        if len(self.ref_ev_se) != len(self.ref_ev):
            raise ValueError("ref_ev_se is not aligned with ref_ev")
        _finite("ref_ev", self.ref_ev)
        _finite("ref_ev_se", self.ref_ev_se)
        if any(x < 0 for x in self.ref_ev_se):
            raise ValueError("ref_ev_se is negative")
        return self


# ---------------------------------------------------------------------- dataset card
class CardCounts(_Row):
    """Row counts of a dataset.

    Attributes
    ----------
    deals : dict
        Split -> deals.
    decisions : dict
        Split -> kind -> decisions (forced ones included).
    unforced : dict
        Split -> kind -> decisions with more than one legal move.
    reference : int
        Reference rows.
    """

    deals: dict[Split, int]
    decisions: dict[Split, dict[Kind, int]]
    unforced: dict[Split, dict[Kind, int]]
    reference: int = 0


class DatasetCard(_Row):
    """``card.json`` of a generated dataset version.

    Attributes
    ----------
    dataset : str
        Name, e.g. ``"2h-mix"``.
    version : str
        ``v1``, ``v2``... (immutable once written).
    schema_version : str
        :data:`SCHEMA_VERSION` of its tables.
    infoset_version : str
        Version of the ``infoset`` layout.
    created : str
        When it was finished (ISO 8601).
    git_sha, cardsim_version : str
        The code that made it.
    variant : str
        Variant.
    rules : dict
        The game's config fields.
    labels : dict
        Label config per kind (engine, worlds, world weighting, ``pass_mode``...).
    reference : dict or None
        Reference label config (worlds, weighting, seed stream).
    policy_mix : dict
        Policy pairing -> share of deals (sums to 1).
    epsilon : float
        Chance of a random move in generation.
    seed_ranges : list of [int, int]
        Deal seeds used (inclusive).
    split_rule : str
        How splits are assigned.
    gate : list of str
        Frozen decision ids of the evaluation gate (unforced test decisions).
    counts : CardCounts
        Rows per split and kind.
    label_stats : dict
        Summary of the labels (mean ``ev_se``, exhaustive share...).
    timings : dict
        Cost (core-seconds per kind, wall time, workers, machine).
    known_biases : list of str
        Caveats every user of the data should know.
    parent : str or None
        The version this one extends (``<dataset>/<version>``).
    files : dict
        Path (relative to the version folder) -> SHA-256, for every Parquet file.
    provenance : dict or None
        The code and environment (:func:`cardsim.data.provenance.code_provenance`):
        ``assemble`` (at assembly), ``generate`` (each distinct one the chunks
        recorded; older chunks recorded none) and ``row_git_sha`` (the distinct
        ``git_sha`` of the deal rows). ``None`` on cards written before it was added.
    """

    dataset: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    version: str = Field(pattern=r"^v\d+$")
    schema_version: str
    infoset_version: str
    created: str
    git_sha: str | None
    cardsim_version: str
    variant: Variant
    rules: dict[str, Any]
    labels: dict[str, Any]
    reference: dict[str, Any] | None
    policy_mix: dict[str, float]
    epsilon: float = Field(ge=0, le=1)
    seed_ranges: list[tuple[int, int]] = Field(min_length=1)
    split_rule: str
    gate: list[str]
    counts: CardCounts
    label_stats: dict[str, Any]
    timings: dict[str, Any]
    known_biases: list[str]
    parent: str | None
    files: dict[str, str]
    provenance: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check(self) -> DatasetCard:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version {self.schema_version} is not {SCHEMA_VERSION}")
        for a, b in self.seed_ranges:
            if a > b:
                raise ValueError(f"seed range {a}-{b} is empty")
            if any(a <= hi and lo <= b for lo, hi in FORBIDDEN_SEEDS):
                raise ValueError(f"seed range {a}-{b} overlaps a reserved range")
        if self.policy_mix and not math.isclose(sum(self.policy_mix.values()), 1.0, abs_tol=1e-6):
            raise ValueError("policy_mix shares do not sum to 1")
        if len(set(self.gate)) != len(self.gate):
            raise ValueError("gate has a repeated decision id")
        bad = [p for p, h in self.files.items() if not _SHA256.match(h)]
        if bad:
            raise ValueError(f"files has a hash that is not SHA-256: {bad[0]}")
        return self


# ---------------------------------------------------------------------- raw hand records
class _Loose(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Move(_Loose):
    at: int = Field(ge=0)
    move: str
    t: str


class _Help(_Loose):
    at: int = Field(ge=0)
    t: str


class _Undo(_Loose):
    to: int = Field(ge=0)
    at: int = Field(ge=0)
    t: str
    events: list[dict[str, Any]]


class RawHandRecord(_Loose):
    """One hand record of a web hand log (:mod:`cardsim.web.hand_log`).

    Schema 1 (0.9.0) has no ``coach_reviews`` and may lack ``environment``; schema 2
    has both. Whether the record replays is checked by
    :func:`cardsim.analysis.hand_logs.rebuild`, not here.
    """

    schema_: Literal[1, 2] = Field(alias="schema")
    kind: Literal["hand"]
    status: Literal["finished", "abandoned"]
    variant: Variant
    player: str
    cardsim: str
    git_sha: str | None
    environment: str | None = None
    hand_id: str = Field(min_length=1)
    match_id: str
    hand_no: int = Field(ge=1)
    started: str
    seq: int = Field(ge=1)
    ended: str
    seat: int = Field(ge=0, le=3)
    settings: dict[str, Any]
    scores_before: dict[str, float]
    scores_after: dict[str, float]
    target: float
    result: dict[str, Any] | None
    match_over: bool
    tracker: dict[str, Any]
    deal: dict[str, Any]
    actions: list[tuple[int, int]]
    moves: list[_Move]
    undos: list[_Undo]
    hints: list[_Help]
    reviews: list[_Help]
    coach: list[_Help]
    coach_reviews: list[_Help] = []

    @model_validator(mode="after")
    def _check(self) -> RawHandRecord:
        if self.seat >= N_SEATS[self.variant]:
            raise ValueError("seat out of range for the variant")
        if self.schema_ >= 2 and "coach_reviews" not in self.model_fields_set:
            raise ValueError("schema 2 records have coach_reviews")
        if self.match_over and self.status != "finished":
            raise ValueError("an abandoned hand cannot end the match")
        return self


# ---------------------------------------------------------------------- Arrow schemas
_FLOATS = pa.list_(pa.float64())
_STR = pa.string()

DEALS_SCHEMA = pa.schema([
    ("deal_id", _STR), ("variant", _STR), ("source", _STR), ("rules", _STR),
    ("rules_hash", _STR), ("deal_seed", pa.int64()), ("dealer", pa.int8()), ("deal", _STR),
    ("actions", pa.list_(pa.list_(pa.int16()))), ("complete", pa.bool_()),
    ("policy", pa.list_(_STR)), ("points", _FLOATS), ("tricks", pa.list_(pa.int16())),
    ("split", _STR), ("cardsim_version", _STR), ("git_sha", _STR), ("environment", _STR),
    ("created_at", _STR), ("raw_sha256", _STR),
])  # fmt: skip
"""pyarrow.Schema: Columns of ``deals`` (:class:`DealRow`). ``raw_sha256`` came after
schema 1 shipped: files without it read as ``None`` (:data:`OPTIONAL_COLUMNS`)."""

OPTIONAL_COLUMNS: dict[str, tuple[str, ...]] = {"deals": ("raw_sha256",)}
"""dict: Table name -> columns added after schema 1 shipped, which older files lack."""

_I8, _I16, _I32 = pa.int8(), pa.int16(), pa.int32()

INFOSET_TYPES: dict[str, pa.DataType] = {
    "two_handed": pa.struct([
        ("am_dealer", pa.bool_()), ("phase", _I8), ("trump", _I8), ("caller", _I8),
        ("hand", _I32), ("my_up", pa.list_(_I8, 4)), ("opp_up", pa.list_(_I8, 4)),
        ("my_covered", pa.list_(pa.bool_(), 4)), ("opp_covered", pa.list_(pa.bool_(), 4)),
        ("opp_hand_size", _I8), ("trick_lead", _I8), ("leader", _I8),
        ("tricks_won", pa.list_(_I8, 2)), ("played", _I32), ("shown_out", pa.list_(_I8, 2)),
        ("hist_seat", pa.list_(_I8)), ("hist_action", pa.list_(_I8)),
    ]),
    "four_handed": pa.struct([
        ("dealer", _I8), ("phase", _I8), ("upcard", _I8), ("picked_up", pa.bool_()),
        ("trump", _I8), ("maker", _I8), ("alone", pa.bool_()), ("out", _I8), ("hand", _I32),
        ("discard", _I8), ("hand_sizes", pa.list_(_I8, 4)), ("trick", pa.list_(_I8)),
        ("leader", _I8), ("tricks_won", pa.list_(_I8, 2)), ("played", _I32),
        ("shown_out", pa.list_(_I8, 4)), ("hist_seat", pa.list_(_I8)),
        ("hist_action", pa.list_(_I8)),
    ]),
}  # fmt: skip
"""dict: Variant -> Arrow type of its ``infoset`` column (fixed-size lists where the
shape is fixed, so a batch converts to a dense array)."""


def decisions_schema(variant: str) -> pa.Schema:
    """Return the Arrow schema of a variant's ``decisions`` table.

    Parameters
    ----------
    variant : str
        Variant name (one of :data:`INFOSET_TYPES`).

    Returns
    -------
    pyarrow.Schema
        :data:`DECISIONS_SCHEMA` with that variant's ``infoset`` struct and its own
        columns (:data:`VARIANT_COLUMNS`) at the end.
    """
    i = DECISIONS_SCHEMA.get_field_index("infoset")
    schema = DECISIONS_SCHEMA.set(i, pa.field("infoset", INFOSET_TYPES[variant]))
    for name, typ in VARIANT_COLUMNS.get(variant, ()):
        schema = schema.append(pa.field(name, typ))
    return schema


VARIANT_COLUMNS: dict[str, tuple[tuple[str, pa.DataType], ...]] = {
    "four_handed": (("advice_action", pa.int16()), ("advice_p", _FLOATS)),
}
"""dict: Variant -> extra ``decisions`` columns only it has (two-handed has none)."""


DECISIONS_SCHEMA = pa.schema([
    ("decision_id", _STR), ("variant", _STR), ("deal_id", _STR), ("deal_seed", pa.int64()),
    ("at", pa.int16()), ("seat", pa.int8()), ("kind", _STR), ("round", pa.int8()),
    ("trick", pa.int8()), ("line", _STR), ("line_no", pa.int16()), ("split", _STR),
    ("source", _STR), ("policy", _STR), ("actor", _STR),
    ("infoset", INFOSET_TYPES["two_handed"]), ("infoset_key", _STR),
    ("legal", pa.list_(pa.int16())), ("legal_names", pa.list_(_STR)), ("action", pa.int16()),
    ("action_name", _STR), ("forced", pa.bool_()), ("ev", _FLOATS), ("ev_se", _FLOATS),
    ("ev_std", _FLOATS), ("tricks", _FLOATS), ("p_make", _FLOATS), ("label_engine", _STR),
    ("n_worlds", pa.int32()), ("world_mode", _STR), ("worlds", _STR), ("pass_mode", _STR),
    ("suit_rule", _STR), ("label_seed", pa.int64()), ("label_git_sha", _STR),
    ("label_version", _STR), ("pimc_action", pa.int16()), ("value", pa.float64()),
    ("ev_lost", pa.float64()), ("grade", _STR), ("close_call", pa.bool_()),
    ("seat_role", _STR), ("point_count", pa.int8()), ("alone", pa.bool_()),
    ("play_type", _STR), ("cardsim_version", _STR), ("git_sha", _STR),
    ("environment", _STR), ("created_at", _STR),
])  # fmt: skip
"""pyarrow.Schema: Columns of two-handed ``decisions`` (:class:`DecisionRow`); see
:func:`decisions_schema` for other variants."""

REFERENCE_SCHEMA = pa.schema([
    ("decision_id", _STR), ("ref_ev", _FLOATS), ("ref_ev_se", _FLOATS),
    ("ref_n_worlds", pa.int32()), ("ref_worlds", _STR), ("ref_seed", pa.int64()),
    ("label_git_sha", _STR), ("label_version", _STR), ("created_at", _STR),
])  # fmt: skip
"""pyarrow.Schema: Columns of ``reference`` (:class:`ReferenceRow`)."""

TABLES: dict[str, tuple[type[_Row], pa.Schema]] = {
    "deals": (DealRow, DEALS_SCHEMA),
    "decisions": (DecisionRow, DECISIONS_SCHEMA),
    "reference": (ReferenceRow, REFERENCE_SCHEMA),
}
"""dict: Table name -> (row model, Arrow schema)."""

JSON_COLUMNS: dict[str, tuple[str, ...]] = {
    "deals": ("rules", "deal"),
    "decisions": (),
    "reference": (),
}
"""dict: Table name -> columns stored as canonical JSON text."""


def to_arrow_row(table: str, row: BaseModel) -> dict[str, Any]:
    """Return a row as a dict of Arrow column values (JSON columns as text).

    Parameters
    ----------
    table : str
        ``"deals"``, ``"decisions"`` or ``"reference"``.
    row : BaseModel
        A row of that table.

    Returns
    -------
    dict
        Column -> value, for ``pyarrow.Table.from_pylist(..., schema=...)``.
    """
    out = row.model_dump()
    for col in JSON_COLUMNS[table]:
        if out[col] is not None:
            out[col] = canonical_json(out[col])
    if table == "deals":
        out["actions"] = [list(a) for a in out["actions"]]
    return out


def from_arrow_row(table: str, values: dict[str, Any]) -> Any:
    """Validate one row read from Parquet and return it as its model.

    Parameters
    ----------
    table : str
        ``"deals"``, ``"decisions"`` or ``"reference"``.
    values : dict
        Column -> value (``pyarrow.Table.to_pylist`` gives these).

    Returns
    -------
    DealRow, DecisionRow or ReferenceRow
        The row.

    Raises
    ------
    pydantic.ValidationError
        If the row breaks the schema or an invariant.
    ValueError
        If a JSON column does not parse.
    """
    model, _ = TABLES[table]
    values = dict(values)
    for col in JSON_COLUMNS[table]:
        if isinstance(values.get(col), str):
            values[col] = json.loads(values[col])
    return model.model_validate(values)
