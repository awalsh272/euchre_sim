"""Tools the assistant agent can call, and the session state they act on.

Each tool is a plain function over a :class:`TableSession` that returns a
JSON-serializable dict. :data:`TOOL_SPECS` describes them in a provider-neutral
form (name, description, JSON-schema parameters); the backends translate it.
A tool that fails returns ``{"error": ...}`` instead of raising, so the model
can read the message and correct itself.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cardsim.analysis.query import DEFAULT_RESULTS, call_success_rate, list_runs, load_manifest
from cardsim.analysis.two_handed.advice import advise, position_seed
from cardsim.analysis.two_handed.features import hand_features
from cardsim.analysis.two_handed.review import review_hand as _review_hand
from cardsim.assistant.two_handed.explain import cost_in_words, explain_bid
from cardsim.assistant.two_handed.explain_play import contrast_cards, equal_cards, explain_play
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.games.euchre.two_handed.game import Phase, TwoHandedEuchre
from cardsim.games.euchre.two_handed.tracker import TableTracker, parse_card

__all__ = [
    "RULES_TEXT",
    "TOOL_SPECS",
    "TableSession",
    "ToolError",
    "hand_review",
    "run_tool",
    "tool_specs",
]


class ToolError(ValueError):
    """A tool was called with bad arguments or at the wrong time."""


@dataclass
class TableSession:
    """State shared by the tools: the tracked hand and analysis settings.

    Parameters
    ----------
    tracker : TableTracker or None
        The hand being tracked, if any.
    path : Path or None
        File the tracker is saved to after every change (``None``: not saved).
    game : TwoHandedEuchre
        Rules used for a new hand.
    samples : int
        Worlds per advice call, when the model does not ask for a number.
    max_samples : int
        Most worlds one advice call may sample.
    fixed_samples : bool
        If true, every advice call samples ``samples`` worlds and a number the model
        asks for is ignored. The web game sets it so the coach analyzes with the same
        worlds as the Hint panel and gives the same figures.
    pass_mode : str
        Dealer model for valuing a pass.
    results_dir : str
        Folder of study results for :func:`lookup_study_stats`.
    read_only : bool
        If true, tools that change the hand are not offered (the web game owns it).
    player_message : str or None
        The player's current message, set by the assistant when its coach version has
        ``bid_guard``: then :func:`record_bid` accepts only a bid this message names.
        ``None`` (the default) turns the guard off.
    explain : bool
        Add plain-words reasons (:func:`cardsim.assistant.two_handed.explain.explain_bid`) to bid
        analyses; set by the assistant when its coach version has ``explain``.
    explain_play : bool
        Add plain-words reasons (:func:`cardsim.assistant.two_handed.explain_play.explain_play`) to
        play analyses; set by the assistant when its coach version has ``explain_play``.
    """

    tracker: TableTracker | None = None
    path: Path | None = None
    game: TwoHandedEuchre = field(default_factory=TwoHandedEuchre)
    samples: int = 200
    max_samples: int = 2000
    fixed_samples: bool = False
    pass_mode: str = "heuristic"
    results_dir: str = DEFAULT_RESULTS
    read_only: bool = False
    player_message: str | None = None
    explain: bool = False
    explain_play: bool = False
    _review: tuple[tuple[Any, ...], Any] | None = field(default=None, repr=False)

    line = "two_handed"
    """str: the coach line whose tools this session runs."""

    def tool_specs(self, read_only: bool | None = None) -> list[dict[str, Any]]:
        """Return this line's tool specs offered to the model (see :func:`tool_specs`).

        Parameters
        ----------
        read_only : bool, optional
            Leave out tools that change the hand (default :attr:`read_only`).

        Returns
        -------
        list of dict
            The specs.
        """
        return tool_specs(self.read_only if read_only is None else read_only)

    def run_tool(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Run one tool call on this session (see :func:`run_tool`).

        Parameters
        ----------
        name : str
            Tool name.
        args : dict or None
            Arguments from the model.

        Returns
        -------
        dict
            The result, or ``{"error": ...}``.
        """
        return run_tool(self, name, args)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> TableSession:
        """Open a session on a table file, loading it if it exists.

        Parameters
        ----------
        path : str or Path
            Table JSON written by ``cardsim table`` or by this session.
        **kwargs
            Other :class:`TableSession` fields.

        Returns
        -------
        TableSession
            Session whose tracker is the saved hand, or ``None`` if the file is absent.
        """
        p = Path(path)
        tracker = TableTracker.from_dict(json.loads(p.read_text())) if p.exists() else None
        return cls(tracker=tracker, path=p, **kwargs)

    def need_tracker(self) -> TableTracker:
        """Return the tracker, or raise :class:`ToolError` if no hand is tracked."""
        if self.tracker is None:
            raise ToolError("no hand is being tracked yet; call start_hand first")
        return self.tracker

    def save(self) -> None:
        """Write the tracker to :attr:`path` (no-op without a path or tracker)."""
        if self.path is not None and self.tracker is not None:
            self.path.write_text(json.dumps(self.tracker.to_dict(), indent=2) + "\n")


# ------------------------------------------------------------------- tools
def show_table(session: TableSession) -> dict[str, Any]:
    """Return the tracked hand from the player's seat."""
    return session.need_tracker().summary()


def start_hand(
    session: TableSession, seat: int, dealer: int, hand: str, up: str, opp_up: str
) -> dict[str, Any]:
    """Start tracking a new hand, replacing any current one."""
    t = TableTracker.new(int(seat), int(dealer), hand, up, opp_up, game=session.game)
    session.tracker = t
    session.save()
    return t.summary()


_SUIT_LETTERS = {"c": "clubs", "d": "diamonds", "h": "hearts", "s": "spades"}
_SUIT_SYMBOLS = {"clubs": "\u2663", "diamonds": "\u2666", "hearts": "\u2665", "spades": "\u2660"}


def bid_named(bid: str, message: str) -> bool:
    """Whether a player's message names a bid (a suit or a pass).

    Parameters
    ----------
    bid : str
        ``"pass"``, a suit name or its letter.
    message : str
        The player's message.

    Returns
    -------
    bool
        True if the message mentions the suit (singular, plural or symbol) or a pass
        (pass, passed, passes, passing).
    """
    b = bid.strip().lower()
    b = _SUIT_LETTERS.get(b, b)
    if b == "pass":
        return re.search(r"\bpass(ed|es|ing)?\b", message, re.I) is not None
    if b not in _SUIT_SYMBOLS:
        return True  # not a bid: let the tracker report the error
    return (re.search(rf"\b{b[:-1]}s?\b", message, re.I) is not None
            or _SUIT_SYMBOLS[b] in message)  # fmt: skip


def record_bid(session: TableSession, bid: str) -> dict[str, Any]:
    """Record the bid of whoever is to act.

    With ``session.player_message`` set (the bid guard), only a bid the player's
    current message names is recorded: the coach recording its own advice as if the
    player had bid was its most common slip.
    """
    if session.player_message is not None and not bid_named(bid, session.player_message):
        raise ToolError(
            f"the player's message does not mention {bid!r}, so it was not recorded. "
            "Record only a bid the player says was made, never your own advice; if they "
            "did bid, ask them which."
        )
    t = session.need_tracker()
    t.bid(bid)
    session.save()
    return t.summary()


def record_play(session: TableSession, card: str) -> dict[str, Any]:
    """Record the card played by whoever is to act."""
    t = session.need_tracker()
    t.play(card)
    session.save()
    return t.summary()


def reveal_card(session: TableSession, owner: str, stack: int, card: str) -> dict[str, Any]:
    """Record the identity of a face-down card that just turned up."""
    t = session.need_tracker()
    if owner not in ("you", "opponent"):
        raise ToolError("owner must be 'you' or 'opponent'")
    seat = t.seat if owner == "you" else t.opponent
    t.reveal(seat, int(stack), card)
    session.save()
    return t.summary()


def undo(session: TableSession) -> dict[str, Any]:
    """Remove the last recorded event."""
    t = session.need_tracker()
    data = t.to_dict()
    if not data["events"]:
        raise ToolError("nothing to undo")
    removed = data["events"].pop()
    session.tracker = TableTracker.from_dict(data)
    session.save()
    return {"removed": removed, "table": session.tracker.summary()}


def _n_samples(session: TableSession, samples: int | None) -> int:
    n = int(samples) if samples and not session.fixed_samples else session.samples
    return max(10, min(n, session.max_samples))


def _analyze(session: TableSession, tracker: TableTracker, n: int) -> dict[str, Any]:
    """Run :func:`advise` and add ``close_call`` and, where it helps, ``strong_dealer``.

    ``strong_dealer`` is added for a non-dealer bid valued with the default heuristic
    dealer when passing is best or within two standard errors of the best call (the
    call-or-pass choice is close): the same analysis with
    ``pass_mode="omniscient"`` (a dealer who picks the best suit seeing every card).
    The two pass values bracket a real dealer's: the heuristic flatters passing, the
    omniscient dealer is harsher than any real one.
    """
    a = advise(tracker, n_samples=n, pass_mode=session.pass_mode)
    margin = a["margin_in_se"]
    a["close_call"] = margin is not None and margin < 2
    opts = a["options"]
    pass_in_play = False
    if tracker.state.phase == Phase.BID_NON_DEALER and "pass" in opts:
        best = opts[a["best"]]
        pass_in_play = best["ev"] - opts["pass"]["ev"] < 2 * best["ev_se"]
    if pass_in_play and session.pass_mode == "heuristic":
        o = advise(tracker, n_samples=n, pass_mode="omniscient")
        a["strong_dealer"] = {
            "pass": o["options"]["pass"],
            "best": o["best"],
            "ranked": o["ranked"],
            "meaning": "the same worlds, but after a pass the dealer picks the best suit "
            "seeing every card: harsher on passing than any real dealer. The default "
            "(dealer picks the suit with the highest suit value from its visible cards, "
            "as the bots do) flatters passing, so a real dealer's "
            "pass value lies between the two.",
        }
    return a


def _add_explain(session: TableSession, tracker: TableTracker, a: dict[str, Any]) -> None:
    """Add ``explain`` (plain-words reasons) to an analysis if the session asks for it."""
    if session.explain and a["decision"] == "bid":
        a["explain"] = explain_bid(tracker, a)
    elif session.explain_play and a["decision"] == "play":
        a["explain"] = explain_play(tracker, a)


def get_advice(session: TableSession, samples: int | None = None) -> dict[str, Any]:
    """Analyze the player's current decision."""
    t = session.need_tracker()
    a = _analyze(session, t, _n_samples(session, samples))
    _add_explain(session, t, a)
    return a


def _replays(t: TableTracker) -> Iterator[tuple[dict[str, Any], TableTracker]]:
    """Replay the tracked events one at a time.

    Yields
    ------
    tuple
        ``(event, before)`` for every event in order, where ``before`` is a new
        tracker holding only the events before it (safe to analyze).
    """
    data = t.to_dict()
    events = data["events"]
    for i, e in enumerate(events):
        yield e, TableTracker.from_dict({**data, "events": events[:i]})


def review_bid(session: TableSession, samples: int | None = None) -> dict[str, Any]:
    """Re-run the bid analysis for the player's own bid, as the hand stood then.

    The tracked hand is replayed up to just before the player's bid, so the analysis
    sees only what was visible at that moment (no cards turned up later). The tracked
    hand itself is not changed.
    """
    t = session.need_tracker()
    found = None
    for e, before in _replays(t):
        if e["type"] != "bid":
            break
        if before.state.to_act == t.seat:
            found = before, e["bid"]
            break
    if found is None:
        s = t.state
        if s.phase in (Phase.BID_NON_DEALER, Phase.BID_DEALER):
            raise ToolError("you have not bid yet; use get_advice for the current decision")
        raise ToolError("you did not bid this hand: the opponent called before your turn")
    before, your_bid = found
    a = _analyze(session, before, _n_samples(session, samples))
    _add_explain(session, before, a)
    opts = a["options"]
    a["your_bid"] = your_bid
    a["your_bid_was_best"] = your_bid == a["best"]
    a["ev_lost"] = round(opts[a["best"]]["ev"] - opts[your_bid]["ev"], 3)
    if "explain" in a:
        a["explain"]["cost_in_words"] = cost_in_words(a["ev_lost"])
    a["seen_at_bid"] = before.summary()
    return a


def review_play(
    session: TableSession,
    trick: int | None = None,
    card: str | None = None,
    samples: int | None = None,
) -> dict[str, Any]:
    """Re-run the play analysis for a card the player played, as the hand stood then.

    Names the play by ``trick`` (1-12) or ``card``; with neither, the player's most
    recent play. The tracked hand is replayed up to just before that play, so the
    analysis sees only what was visible then (no cards turned up or played later).
    The tracked hand itself is not changed.
    """
    t = session.need_tracker()
    if trick is not None and card is not None:
        raise ToolError("give trick or card, not both")
    plays = []  # (trick number, card, led?, tracker before the play)
    for e, before in _replays(t):
        s = before.state
        if e["type"] == "play" and s.to_act == t.seat:
            plays.append((sum(s.tricks_won) + 1, e["card"], not s.trick, before))
    if not plays:
        raise ToolError("you have not played a card yet this hand")
    if trick is not None:
        chosen = [p for p in plays if p[0] == int(trick)]
        if not chosen:
            raise ToolError(f"you have played in tricks {[p[0] for p in plays]}, not {trick}")
    elif card is not None:
        name = EUCHRE_SPEC.name(parse_card(card))
        chosen = [p for p in plays if p[1] == name]
        if not chosen:
            raise ToolError(f"you have not played {name}; you played {[p[1] for p in plays]}")
    else:
        chosen = plays[-1:]
    number, your_card, led, before = chosen[0]
    a = _analyze(session, before, _n_samples(session, samples))
    _add_explain(session, before, a)
    opts = a["options"]
    a["trick"] = number
    a["you_led"] = led
    a["your_card"] = your_card
    a["forced"] = len(opts) == 1
    a["your_play_was_best"] = opts[your_card]["ev"] >= opts[a["best"]]["ev"]
    a["ev_lost"] = round(opts[a["best"]]["ev"] - opts[your_card]["ev"], 3)
    a["seen_at_play"] = before.summary()
    if "explain" in a:
        e = a["explain"]
        e["cost_in_words"] = cost_in_words(a["ev_lost"])
        e["your_card_was_guide"] = your_card == e["guide"]["says"]
        e["your_card_facts"] = e["cards"].get(your_card, [])
        best = a["best"]
        if your_card != best and not equal_cards(
            before.state, parse_card(your_card), parse_card(best)
        ):
            e["your_card_vs_best"] = contrast_cards(e["cards"], your_card, best)
    return a


def hand_review(session: TableSession) -> dict[str, Any]:
    """Return :func:`~cardsim.analysis.two_handed.review.review_hand` of the tracked hand, cached.

    The review (with the win-chance ``timeline``) is kept for the last position and
    settings, so the web game's chart and the coach's ``review_hand`` tool, asked about
    the same hand, run the analysis once and give the same figures.

    Parameters
    ----------
    session : TableSession
        The session; analyzes with ``samples`` worlds per decision.

    Returns
    -------
    dict
        The review (JSON-serializable).

    Raises
    ------
    ValueError
        If the player has made no decision yet this hand.
    """
    return _cached_review(session)[0]


def _cached_review(
    session: TableSession,
) -> tuple[dict[str, Any], dict[int, tuple[TableTracker, dict[str, Any]]]]:
    """Return the review and, per decision index, the tracker before it and its analysis."""
    t = session.need_tracker()
    n = _n_samples(session, None)
    key = (position_seed(t), n, session.pass_mode)
    if session._review is not None and session._review[0] == key:
        return session._review[1]
    kept: dict[int, tuple[TableTracker, dict[str, Any]]] = {}

    def keep(d: dict[str, Any], before: TableTracker, a: dict[str, Any]) -> None:
        kept[d["index"]] = (before, a)

    r = _review_hand(t, n_samples=n, pass_mode=session.pass_mode, on_decision=keep)
    session._review = (key, (r, kept))
    return r, kept


def _swings(timeline: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    """Return the ``k`` moves that changed the player's win chance the most."""
    out = []
    for prev, p in itertools.pairwise(timeline):
        out.append({"move": p["label"], "trick": p["trick"], "before": prev["win"],
                    "after": p["win"], "change": round(p["win"] - prev["win"], 3)})  # fmt: skip
    return sorted(out, key=lambda x: -abs(x["change"]))[:k]


def review_hand(session: TableSession) -> dict[str, Any]:
    """Look back over every decision the player made this hand (the coach's tool).

    Gives each decision's grade and cost, the worst and best moves with plain-words
    reasons (``explain``, when the coach version has it), the moves that swung the
    player's chance of winning the hand most, and the result.
    """
    t = session.need_tracker()
    r, kept = _cached_review(session)
    picked = set(r["summary"]["worst"]) | set(r["summary"]["best_moves"])
    decisions = []
    for d in r["decisions"]:
        out = dict(d)
        if d["index"] in picked and not d["forced"]:
            before, a = kept[d["index"]]
            a = dict(a)
            _add_explain(session, before, a)
            if "explain" in a:
                e = a["explain"]
                e["cost_in_words"] = cost_in_words(d["ev_lost"])
                if d["kind"] == "play" and d["move"] != d["best"]:
                    s = before.state
                    if not equal_cards(s, parse_card(d["move"]), parse_card(d["best"])):
                        e["your_card_vs_best"] = contrast_cards(e["cards"], d["move"], d["best"])
                out["explain"] = e
        decisions.append(out)
    return {
        "hand_over": r["hand_over"],
        "result": r["result"],
        "summary": r["summary"],
        "decisions": decisions,
        "biggest_swings": _swings(r["timeline"]),
        "final_table": t.summary() if r["hand_over"] else None,
        "notes": r["notes"],
    }


def current_hand_features(session: TableSession) -> dict[str, Any]:
    """Return the study-record features of the tracked hand's visible cards."""
    t = session.need_tracker()
    s = t.state
    role = "non_dealer" if t.seat != s.dealer else "dealer_stuck"
    feats = hand_features(s, t.seat)
    return {"decision_role": role, **feats}


def _filter(value: Any) -> Any:
    if isinstance(value, dict):
        unknown = set(value) - {"min", "max"}
        if unknown:
            raise ToolError(f"range filters take 'min'/'max', not {sorted(unknown)}")
        return (value.get("min"), value.get("max"))
    return value


def lookup_study_stats(
    session: TableSession,
    run_id: str | None = None,
    option: str = "best_call",
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize stored study results for decisions matching ``filters``."""
    runs = list_runs(session.results_dir, game="two_handed_euchre")
    if not runs.empty:
        # Only study runs hold decision records; playout runs (playouts.csv) do not.
        has_records = runs["run_id"].map(
            lambda r: (Path(session.results_dir) / str(r) / "records.csv").is_file()
        )
        runs = runs[has_records]
    if runs.empty:
        raise ToolError("no study results found; run `cardsim study` first")
    if run_id is None:
        run_id = str(runs.sort_values("created_at", na_position="first").iloc[-1]["run_id"])
    elif run_id not in set(runs["run_id"]):
        raise ToolError(f"no study run {run_id!r}; available: {sorted(runs['run_id'])}")
    try:
        stats = call_success_rate(
            run_id,
            option,
            results_dir=session.results_dir,
            **{k: _filter(v) for k, v in (filters or {}).items()},
        )
    except KeyError as exc:
        raise ToolError(f"unknown column: {exc}") from exc
    m = load_manifest(run_id, session.results_dir)
    stats["run"] = {
        "run_id": run_id,
        "n_deals": m.get("n_deals"),
        "n_samples": m.get("n_samples"),
        "pass_mode": m.get("pass_mode"),
    }
    return stats


RULES_TEXT = {
    "rules": (
        "Two-handed euchre, 24 cards (9 T J Q K A of C D H S). Each player has 4 face-down "
        "cards, a face-up card on each (4 stacks), and 4 in hand. A player sees their hand "
        "and every face-up card, but not the opponent's hand or ANY face-down card, their "
        "own included. Bidding is one round: the non-dealer calls a suit or passes; on a "
        "pass the dealer must call (stick the dealer). The non-dealer leads first; then the "
        "trick winner leads. Play from hand or any face-up top, following the led suit if "
        "possible (the left bower counts as trump). When a face-up card is played, the card "
        "under it turns face up after the trick."
    ),
    "ranking": (
        "Trump: right bower (J of trump) > left bower (J of the same colour) > A K Q T 9. "
        "Off-suits: A K Q J T 9."
    ),
    "scoring": (
        "The caller needs 7 of the 12 tricks: 7-11 tricks score 1 point, all 12 (a march) "
        "score 2. If the caller takes 6 or fewer they are euchred and the defender scores "
        "2. Game is to 10."
    ),
    "advice": (
        "get_advice values each option by sampling the unseen cards (worlds) and solving "
        "each world with perfect play (double-dummy). ev = your expected net points for the "
        "hand; ev_se its standard error; p_make/p_march/p_euchred describe the caller; "
        "caller_tricks = mean tricks of the caller. margin_in_se = EV gap between the best "
        "two options in standard errors; under 2 is a close call. strong_dealer (bids "
        "only) values a pass against a dealer who sees every card; the default dealer "
        "picks by the bots' visible-card suit value, so the two pass values bracket a real "
        "dealer's."
    ),
    "biases": (
        "Known biases: (1) strategy fusion - the solver assumes both players play as if "
        "they could see all cards afterwards, so values are optimistic, most early in the "
        "hand; (2) for 'pass', the dealer's choice is modelled (default: the bots' "
        "visible-card suit value, which flatters passing); (3) for card play, worlds "
        "weight the opponent's trumps by how they bid (a caller holds about 0.3 more "
        "trumps than an even spread), with weights fitted on the bots' bidding, so a "
        "person who bids more loosely or tightly is read less well; no other inference "
        "from bids or plays beyond suits a player has shown out of; bids use an even "
        "spread; (4) values are per hand, ignoring the match score."
    ),
}


def explain_rules(session: TableSession, topic: str = "all") -> dict[str, Any]:
    """Return rule and method text for ``topic``."""
    if topic == "all":
        return dict(RULES_TEXT)
    if topic not in RULES_TEXT:
        raise ToolError(f"topic must be one of {['all', *RULES_TEXT]}")
    return {topic: RULES_TEXT[topic]}


# ------------------------------------------------------------------- specs
_CARDS = "Cards are rank+suit, e.g. JH, TS (ten of spades), 9C; '10S' is also accepted."

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "show_table",
        "description": "Show the tracked hand from the player's seat: phase, trump, your "
        "hand, both tables (??: face-down), the trick, tricks won, who acts, legal moves, "
        "and face-down cards waiting to be revealed.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "mutates": False,
    },
    {
        "name": "get_advice",
        "description": "Analyze the player's current decision (bid or card) and return every "
        "option's expected points and odds, best first. Only works when it is the player's "
        "turn and no reveal is pending. For the non-dealer, when passing is best or close "
        "to the best call, it adds strong_dealer: the same analysis with a "
        "dealer who picks the best suit seeing every card. Takes a few seconds.",
        "parameters": {
            "type": "object",
            "properties": {
                "samples": {
                    "type": "integer",
                    "description": "Worlds to sample (default from settings; more is slower "
                    "but more precise). Use 400+ only for a close call.",
                }
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
    {
        "name": "review_bid",
        "description": "Look back at the player's own bid this hand (e.g. 'did I call the "
        "right suit?', 'should I have passed?'). Re-analyzes the bid using only what was "
        "visible when they bid, and returns every option's expected points, best first, "
        "plus your_bid, your_bid_was_best and ev_lost (expected points given up vs the "
        "best option), and strong_dealer as in get_advice. Works any time after the player "
        "has bid. Takes a few seconds.",
        "parameters": {
            "type": "object",
            "properties": {
                "samples": {
                    "type": "integer",
                    "description": "Worlds to sample (default from settings).",
                }
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
    {
        "name": "review_play",
        "description": "Look back at a card the player already played this hand (e.g. "
        "'should I have led trump there?', 'was my last card right?'). Re-analyzes that "
        "play using only what was visible just before it, and returns every legal card's "
        "expected points, best first, plus trick, you_led, your_card, your_play_was_best, "
        "ev_lost (expected points given up vs the best card), forced (only one legal card) "
        "and close_call. Name the play by trick number (1-12) or by card; with neither, "
        "the player's most recent play. Takes a few seconds.",
        "parameters": {
            "type": "object",
            "properties": {
                "trick": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 12,
                    "description": "Trick the player played in (1 = first trick).",
                },
                "card": {"type": "string", "description": "The card they played. " + _CARDS},
                "samples": {
                    "type": "integer",
                    "description": "Worlds to sample (default from settings).",
                },
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
    {
        "name": "review_hand",
        "description": "Look back over the whole hand (e.g. 'review the hand I just played', "
        "'what were my best and worst moves?'). Re-analyzes every bid and card the player "
        "chose, each using only what was visible then, and returns per decision: kind, "
        "trick, move, best, ev_lost and grade (best, good = within the analysis's noise, "
        "inaccuracy, mistake, blunder, forced); summary (counts, ev_lost_total, worst and "
        "best_moves as decision indices); explain blocks for those worst and best moves; "
        "biggest_swings (the moves that changed the player's chance of winning the hand "
        "most); and the result. Works mid-hand too (hand_over false). Takes several seconds.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "mutates": False,
    },
    {
        "name": "start_hand",
        "description": "Start tracking a new hand from the player's seat. Replaces any "
        "current hand. " + _CARDS,
        "parameters": {
            "type": "object",
            "properties": {
                "seat": {"type": "integer", "enum": [0, 1], "description": "Player's seat."},
                "dealer": {"type": "integer", "enum": [0, 1], "description": "Dealer's seat."},
                "hand": {
                    "type": "string",
                    "description": "Player's 4 hand cards, e.g. 'JH JD AH 9C'.",
                },
                "up": {
                    "type": "string",
                    "description": "Player's 4 face-up cards in stack order 0-3.",
                },
                "opp_up": {
                    "type": "string",
                    "description": "Opponent's 4 face-up cards in stack order 0-3.",
                },
            },
            "required": ["seat", "dealer", "hand", "up", "opp_up"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "record_bid",
        "description": "Record a bid the player says was made, by whoever is to act (player "
        "or opponent): a suit (clubs/diamonds/hearts/spades or C/D/H/S) or 'pass'. Never "
        "record a bid you recommended or one the player only asked about.",
        "parameters": {
            "type": "object",
            "properties": {"bid": {"type": "string"}},
            "required": ["bid"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "record_play",
        "description": "Record a card the player says was played, by whoever is to act "
        "(player or opponent). Never record a card you recommended or one the player only "
        "asked about. " + _CARDS,
        "parameters": {
            "type": "object",
            "properties": {"card": {"type": "string"}},
            "required": ["card"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "reveal_card",
        "description": "Record the face-down card that turned up under a played face-up card, "
        "exactly as the player reported it. Never guess the card: if the player has not "
        "said it, ask them. show_table lists pending reveals by seat and stack.",
        "parameters": {
            "type": "object",
            "properties": {
                "owner": {"type": "string", "enum": ["you", "opponent"]},
                "stack": {"type": "integer", "enum": [0, 1, 2, 3]},
                "card": {"type": "string"},
            },
            "required": ["owner", "stack", "card"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "undo",
        "description": "Remove the last recorded bid, play or reveal.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "mutates": True,
    },
    {
        "name": "current_hand_features",
        "description": "Features of the tracked hand's visible cards (trumps_<suit>, "
        "right_<suit>, left_<suit>, off_aces_<suit>, opp_trumps_<suit>, strength_<suit>, "
        "decision_role), named like the study columns, for building lookup_study_stats "
        "filters.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "mutates": False,
    },
    {
        "name": "lookup_study_stats",
        "description": "Aggregate stored simulation results (one row per bidding decision) "
        "for hands like a given description: n, mean p_make/p_march/p_euchred/ev of the "
        "scored option, call_rate. Filter columns include decision_role "
        "('non_dealer'|'dealer_stuck'), trumps_<suit>, right_<suit>, left_<suit>, "
        "off_aces_<suit>, opp_trumps_<suit>, best_strength_suit, best_action, best_call.",
        "parameters": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Study run (default: latest)."},
                "option": {
                    "type": "string",
                    "description": "Option scored per row: a suit name, 'pass', 'best_call', "
                    "'best_action' or 'best_strength'. Default 'best_call'.",
                },
                "filters": {
                    "type": "object",
                    "description": "Column -> value. A value is a scalar (equal), a list "
                    "(any of), or {'min': a, 'max': b} (inclusive range).",
                },
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
    {
        "name": "explain_rules",
        "description": "Rules and method notes: 'rules', 'ranking', 'scoring', 'advice' (how "
        "to read get_advice), 'biases', or 'all'.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["all", "rules", "ranking", "scoring", "advice", "biases"],
                }
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
]

_FUNCS: dict[str, Callable[..., dict[str, Any]]] = {
    "show_table": show_table,
    "get_advice": get_advice,
    "review_bid": review_bid,
    "review_play": review_play,
    "review_hand": review_hand,
    "start_hand": start_hand,
    "record_bid": record_bid,
    "record_play": record_play,
    "reveal_card": reveal_card,
    "undo": undo,
    "current_hand_features": current_hand_features,
    "lookup_study_stats": lookup_study_stats,
    "explain_rules": explain_rules,
}


def tool_specs(read_only: bool = False) -> list[dict[str, Any]]:
    """Return the tool specs offered to the model.

    Parameters
    ----------
    read_only : bool, default False
        Leave out tools that change the hand.

    Returns
    -------
    list of dict
        ``name``, ``description`` and ``parameters`` (JSON schema) per tool.
    """
    return [
        {k: v for k, v in s.items() if k != "mutates"}
        for s in TOOL_SPECS
        if not (read_only and s["mutates"])
    ]


def run_tool(session: TableSession, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Run one tool call and return its result, or ``{"error": ...}``.

    Parameters
    ----------
    session : TableSession
        Shared state.
    name : str
        Tool name.
    args : dict or None
        Arguments from the model.

    Returns
    -------
    dict
        The tool's result; on failure ``{"error": message}``.
    """
    allowed = {s["name"] for s in tool_specs(session.read_only)}
    if name not in allowed:
        return {"error": f"unknown or unavailable tool {name!r}"}
    try:
        return _FUNCS[name](session, **(args or {}))
    except (ToolError, ValueError, KeyError, TypeError) as exc:
        return {"error": str(exc)}
