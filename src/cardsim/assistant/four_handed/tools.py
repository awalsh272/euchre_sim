"""Tools the four-handed coach can call, and the session state they act on.

The same design as the two-handed :mod:`cardsim.assistant.two_handed.tools`: each tool
is a plain function over a :class:`FourHandedSession` returning a JSON-serializable
dict, :data:`TOOL_SPECS` describes them provider-neutrally, and a failing tool returns
``{"error": ...}``. The player always sits at seat 0 (South); other seats are named
relative to them: ``left`` (plays next), ``partner`` (across) and ``right``.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cardsim.analysis.four_handed.advice import advise
from cardsim.analysis.four_handed.review import review_hand as _review_hand
from cardsim.analysis.seeds import position_seed
from cardsim.assistant.four_handed.explain import explain_bid, explain_discard, explain_play
from cardsim.assistant.words import cost_in_words
from cardsim.games.euchre.four_handed.game import FourHandedEuchre, Phase
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker, bid_name, parse_bid
from cardsim.games.euchre.rules import EUCHRE_SPEC
from cardsim.games.euchre.two_handed.tracker import parse_card

__all__ = [
    "RULES_TEXT",
    "SEATS",
    "TOOL_SPECS",
    "FourHandedSession",
    "ToolError",
    "bid_named",
    "hand_review",
    "run_tool",
    "tool_specs",
]

SEATS = {"you": 0, "left": 1, "partner": 2, "right": 3}
"""dict: relative seat name -> seat, with the player at seat 0."""


class ToolError(ValueError):
    """A tool was called with bad arguments or at the wrong time."""


@dataclass
class FourHandedSession:
    """State shared by the four-handed tools: the tracked hand and analysis settings.

    Parameters
    ----------
    tracker : FourHandedTracker or None
        The hand being tracked, if any (the player at seat 0).
    path : Path or None
        File the tracker is saved to after every change (``None``: not saved).
    game : FourHandedEuchre
        Rules used for a new hand.
    samples : int
        Worlds per analysis, when the model does not ask for a number.
    max_samples : int
        Most worlds one analysis may sample.
    fixed_samples : bool
        Ignore the model's ``samples`` (the web game: the coach's figures match the
        Hint panel's).
    bidder : {"cfr", "heuristic"}
        Who recommends bids (see :func:`~cardsim.analysis.four_handed.advice.advise`):
        the trained CFR bidder (default) or the expected points.
    pass_mode : str or None
        How the bidding goes on after a pass (see
        :func:`~cardsim.analysis.four_handed.bidding.evaluate_bid`); ``None`` follows
        ``bidder``.
    results_dir : str
        Study results (unused by these tools; kept for the web game's interface).
    read_only : bool
        If true, tools that change the hand are not offered (the web game owns it).
    player_message : str or None
        The player's current message when the coach version has ``bid_guard``: then
        :func:`record_bid` accepts only a bid this message names.
    explain : bool
        Add plain-words reasons to bid and discard analyses.
    explain_play : bool
        Add plain-words reasons to play analyses.
    """

    tracker: FourHandedTracker | None = None
    path: Path | None = None
    game: FourHandedEuchre = field(default_factory=FourHandedEuchre)
    samples: int = 200
    max_samples: int = 2000
    fixed_samples: bool = False
    bidder: str = "cfr"
    pass_mode: str | None = None
    results_dir: str = "results"
    read_only: bool = False
    player_message: str | None = None
    explain: bool = False
    explain_play: bool = False
    _review: tuple[tuple[Any, ...], Any] | None = field(default=None, repr=False)

    line = "four_handed"
    """str: the coach line whose tools this session runs."""

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> FourHandedSession:
        """Open a session on a table file, loading it if it exists.

        Parameters
        ----------
        path : str or Path
            Tracker JSON written by this session.
        **kwargs
            Other :class:`FourHandedSession` fields.

        Returns
        -------
        FourHandedSession
            Session whose tracker is the saved hand, or ``None`` if the file is absent.
        """
        p = Path(path)
        tracker = FourHandedTracker.from_dict(json.loads(p.read_text())) if p.exists() else None
        return cls(tracker=tracker, path=p, **kwargs)

    def need_tracker(self) -> FourHandedTracker:
        """Return the tracker, or raise :class:`ToolError` if no hand is tracked."""
        if self.tracker is None:
            raise ToolError("no hand is being tracked yet; call start_hand first")
        return self.tracker

    def save(self) -> None:
        """Write the tracker to :attr:`path` (no-op without a path or tracker)."""
        if self.path is not None and self.tracker is not None:
            self.path.write_text(json.dumps(self.tracker.to_dict(), indent=2) + "\n")

    def tool_specs(self, read_only: bool | None = None) -> list[dict[str, Any]]:
        """Return the tool specs offered to the model (see :func:`tool_specs`)."""
        return tool_specs(self.read_only if read_only is None else read_only)

    def run_tool(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Run one tool call on this session (see :func:`run_tool`)."""
        return run_tool(self, name, args)


# ------------------------------------------------------------------- recording
def show_table(session: FourHandedSession) -> dict[str, Any]:
    """Return the tracked hand from the player's seat."""
    return session.need_tracker().summary()


def start_hand(session: FourHandedSession, dealer: str, hand: str, upcard: str) -> dict[str, Any]:
    """Start tracking a new hand, replacing any current one (the player at seat 0)."""
    if dealer not in SEATS:
        raise ToolError(f"dealer must be one of {list(SEATS)}")
    t = FourHandedTracker.new(0, SEATS[dealer], hand, upcard, game=session.game)
    session.tracker = t
    session.save()
    return t.summary()


_SUIT_SYMBOLS = {"clubs": "♣", "diamonds": "♦", "hearts": "♥", "spades": "♠"}


def bid_named(bid: str, message: str) -> bool:
    """Whether a player's message names a four-handed bid.

    Parameters
    ----------
    bid : str
        A bid as :func:`~cardsim.games.euchre.four_handed.tracker.parse_bid` reads it.
    message : str
        The player's message.

    Returns
    -------
    bool
        True if the message names it: a pass (pass, passed ...), an order-up (order,
        ordered, pick it up, picked up), a suit (name, plural or symbol), and "alone"
        for a lone bid. Text that is not a bid passes, so the tracker reports the error.
    """
    try:
        name = bid_name(parse_bid(bid))
    except ValueError:
        return True
    if name == "pass":
        return re.search(r"\bpass(ed|es|ing)?\b", message, re.I) is not None
    base = name.removesuffix(" alone")
    if name != base and re.search(r"\balone\b", message, re.I) is None:
        return False
    if base == "order up":
        pat = r"\b(order(ed|s|ing)?|pick(ed|s|ing)?\s+(it\s+)?up|assist(ed|s)?)\b"
        return re.search(pat, message, re.I) is not None
    return (re.search(rf"\b{base[:-1]}s?\b", message, re.I) is not None
            or _SUIT_SYMBOLS[base] in message)  # fmt: skip


def record_bid(session: FourHandedSession, bid: str) -> dict[str, Any]:
    """Record the bid of whoever is to act (guarded like the two-handed tool)."""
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


def record_discard(session: FourHandedSession, card: str | None = None) -> dict[str, Any]:
    """Record the dealer's discard (the card only when the player is the dealer)."""
    t = session.need_tracker()
    t.discard(card)
    session.save()
    return t.summary()


def record_play(session: FourHandedSession, card: str) -> dict[str, Any]:
    """Record the card played by whoever is to act."""
    t = session.need_tracker()
    t.play(card)
    session.save()
    return t.summary()


def undo(session: FourHandedSession) -> dict[str, Any]:
    """Remove the last recorded event."""
    t = session.need_tracker()
    data = t.to_dict()
    if not data["events"]:
        raise ToolError("nothing to undo")
    removed = data["events"].pop()
    session.tracker = FourHandedTracker.from_dict(data)
    session.save()
    return {"removed": removed, "table": session.tracker.summary()}


# ------------------------------------------------------------------- analysis
def _n_samples(session: FourHandedSession, samples: int | None) -> int:
    n = int(samples) if samples and not session.fixed_samples else session.samples
    return max(10, min(n, session.max_samples))


def _analyze(session: FourHandedSession, tracker: FourHandedTracker, n: int) -> dict[str, Any]:
    """Run :func:`advise` and add ``close_call``.

    For a bid the CFR bidder recommends, ``close_call`` means it mixes its bids here.
    """
    a = advise(tracker, n_samples=n, bidder=session.bidder, pass_mode=session.pass_mode)
    margin = a["margin_in_se"]
    a["close_call"] = margin is not None and margin < 2
    if "cfr" in a:
        a["close_call"] = a["cfr"]["mixed"]
    return a


def _add_explain(session: FourHandedSession, tracker: FourHandedTracker,
                 a: dict[str, Any]) -> None:  # fmt: skip
    """Add ``explain`` (plain-words reasons) to an analysis if the session asks for it."""
    if session.explain and a["decision"] == "bid":
        a["explain"] = explain_bid(tracker, a)
    elif session.explain and a["decision"] == "discard":
        a["explain"] = explain_discard(tracker, a)
    elif session.explain_play and a["decision"] == "play":
        a["explain"] = explain_play(tracker, a)


def get_advice(session: FourHandedSession, samples: int | None = None) -> dict[str, Any]:
    """Analyze the player's current decision (bid, discard or card)."""
    t = session.need_tracker()
    a = _analyze(session, t, _n_samples(session, samples))
    _add_explain(session, t, a)
    return a


def _replays(t: FourHandedTracker) -> Iterator[tuple[dict[str, Any], FourHandedTracker]]:
    """Yield ``(event, tracker holding only the events before it)`` for every event."""
    data = t.to_dict()
    events = data["events"]
    for i, e in enumerate(events):
        yield e, FourHandedTracker.from_dict({**data, "events": events[:i]})


def _look_back(session: FourHandedSession, before: FourHandedTracker, move: str,
               samples: int | None) -> dict[str, Any]:  # fmt: skip
    a = _analyze(session, before, _n_samples(session, samples))
    _add_explain(session, before, a)
    opts = a["options"]
    a["ev_lost"] = max(0.0, round(opts[a["best"]]["ev"] - opts[move]["ev"], 3))
    a["forced"] = len(opts) == 1
    if "explain" in a:
        a["explain"]["cost_in_words"] = cost_in_words(a["ev_lost"])
    return a


def review_bid(
    session: FourHandedSession, round: int | None = None, samples: int | None = None
) -> dict[str, Any]:
    """Re-run the bid (or discard) analysis for a bid the player made, as it stood then.

    ``round`` picks the player's round-1 or round-2 bid; by default their latest bid.
    The tracked hand is not changed.
    """
    t = session.need_tracker()
    bids = []  # (round, bid, tracker before)
    for e, before in _replays(t):
        s = before.state
        if e["type"] == "bid" and s.to_act == t.seat:
            bids.append((1 if s.phase == Phase.BID_R1 else 2, e["bid"], before))
    if not bids:
        raise ToolError("you have not bid yet this hand; use get_advice for the current decision")
    if round is not None:
        chosen = [b for b in bids if b[0] == int(round)]
        if not chosen:
            raise ToolError(f"you bid in round {[b[0] for b in bids]}, not round {round}")
    else:
        chosen = bids[-1:]
    rnd, your_bid, before = chosen[0]
    a = _look_back(session, before, your_bid, samples)
    a["round"] = rnd
    a["your_bid"] = your_bid
    a["your_bid_was_best"] = your_bid == a["best"]
    if "cfr" in a:
        a["your_bid_cfr_probability"] = a["cfr"]["probs"].get(your_bid, 0.0)
    a["seen_at_bid"] = before.summary()
    return a


def review_play(
    session: FourHandedSession,
    trick: int | None = None,
    card: str | None = None,
    samples: int | None = None,
) -> dict[str, Any]:
    """Re-run the analysis for a card the player played (or discarded), as it stood then.

    Names the play by ``trick`` (1-5) or ``card``; with neither, the player's most recent
    card. A discard is reviewed when ``card`` names the discarded card. The tracked hand
    is not changed.
    """
    t = session.need_tracker()
    if trick is not None and card is not None:
        raise ToolError("give trick or card, not both")
    plays = []  # (trick number or None for the discard, card, led?, tracker before)
    for e, before in _replays(t):
        s = before.state
        if s.to_act != t.seat:
            continue
        if e["type"] == "play":
            plays.append((sum(s.tricks_won) + 1, e["card"], not s.trick, before))
        elif e["type"] == "discard" and e.get("card"):
            plays.append((None, e["card"], False, before))
    if not plays:
        raise ToolError("you have not played a card yet this hand")
    if trick is not None:
        chosen = [p for p in plays if p[0] == int(trick)]
        if not chosen:
            raise ToolError(f"you played in tricks {[p[0] for p in plays if p[0]]}, not {trick}")
    elif card is not None:
        name = EUCHRE_SPEC.name(parse_card(card))
        chosen = [p for p in plays if p[1] == name]
        if not chosen:
            raise ToolError(f"you have not played {name}; you played {[p[1] for p in plays]}")
    else:
        chosen = [p for p in plays if p[0] is not None][-1:] or plays[-1:]
    number, your_card, led, before = chosen[0]
    a = _look_back(session, before, your_card, samples)
    a["trick"] = number
    a["you_led"] = led
    a["your_card"] = your_card
    a["your_play_was_best"] = a["ev_lost"] <= 0
    a["seen_at_play"] = before.summary()
    if "explain" in a:
        rule = a["explain"].get("rule_says")
        a["explain"]["your_card_was_rule"] = your_card == rule
    return a


def hand_review(session: FourHandedSession) -> dict[str, Any]:
    """Return :func:`~cardsim.analysis.four_handed.review.review_hand` of the hand, cached.

    The web game's chart and the coach's ``review_hand`` share the cached review, so
    they run the analysis once and give the same figures.

    Parameters
    ----------
    session : FourHandedSession
        The session; analyzes with ``samples`` worlds per decision.

    Returns
    -------
    dict
        The review.

    Raises
    ------
    ValueError
        If the player has made no decision yet this hand.
    """
    return _cached_review(session)[0]


def _cached_review(
    session: FourHandedSession,
) -> tuple[dict[str, Any], dict[int, tuple[FourHandedTracker, dict[str, Any]]]]:
    t = session.need_tracker()
    n = _n_samples(session, None)
    key = (position_seed(t), n, session.bidder, session.pass_mode)
    if session._review is not None and session._review[0] == key:
        return session._review[1]
    kept: dict[int, tuple[FourHandedTracker, dict[str, Any]]] = {}

    def keep(d: dict[str, Any], before: FourHandedTracker, a: dict[str, Any]) -> None:
        kept[d["index"]] = (before, a)

    r = _review_hand(t, n_samples=n, bidder=session.bidder, pass_mode=session.pass_mode,
                     on_decision=keep)  # fmt: skip
    session._review = (key, (r, kept))
    return r, kept


def _swings(timeline: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    out = []
    for prev, p in itertools.pairwise(timeline):
        out.append({"move": p["label"], "trick": p["trick"], "before": prev["win"],
                    "after": p["win"], "change": round(p["win"] - prev["win"], 3)})  # fmt: skip
    return sorted(out, key=lambda x: -abs(x["change"]))[:k]


def review_hand(session: FourHandedSession) -> dict[str, Any]:
    """Look back over every decision the player made this hand (the coach's tool)."""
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
                a["explain"]["cost_in_words"] = cost_in_words(d["ev_lost"])
                out["explain"] = a["explain"]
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


RULES_TEXT = {
    "rules": (
        "Four-handed partnership euchre, 24 cards (9 T J Q K A of C D H S). You (South) and "
        "your partner (North) play against left (West) and right (East). Each player gets 5 "
        "cards; the next card is turned up (the upcard). Round 1: starting left of the "
        "dealer, each player may order the dealer to pick up the upcard (making its suit "
        "trump) or pass; the dealer may pick it up. If the dealer picks it up, they discard "
        "a card face down. Round 2 (all passed): each may name another suit or pass; the "
        "dealer must name one (stick the dealer). Whoever names trump (the maker) may go "
        "alone: their partner sits the hand out. Left of the dealer leads first; follow "
        "suit if you can (the left bower counts as trump); the trick winner leads next."
    ),
    "ranking": (
        "Trump: right bower (J of trump) > left bower (J of the same colour) > A K Q T 9. "
        "Off-suits: A K Q J T 9."
    ),
    "scoring": (
        "The makers need 3 of the 5 tricks: 3 or 4 score 1 point, all 5 (a march) score 2, "
        "4 if the maker went alone. If the makers take 2 or fewer they are euchred and the "
        "other side scores 2. Game is to 10."
    ),
    "advice": (
        "get_advice values each option by sampling the cards you cannot see (the other "
        "three hands and the rest of the deck) and solving each sample with perfect play. "
        "ev = your side's expected net points for the hand; ev_se its standard error; "
        "p_win = the chance your side scores the hand; p_make/p_march/p_euchred describe "
        "whichever side makes trump; margin_in_se = the gap between the best two options "
        "in standard errors (under 2 is a close call). For a bid, best is the trained "
        "bidder's choice: a CFR strategy (counterfactual regret minimisation) learned from "
        "2 million deals, which the bots bid with; cfr.probs says how often it makes each "
        "bid (it mixes its bids), best_ev is the option with the most expected points in "
        "the sampled deals. Against point-count bidding it won about 0.1 points per hand "
        "in a 20,000-deal tournament with the same card play."
    ),
    "biases": (
        "Known biases: (1) the solver assumes every seat plays as if it saw all the cards "
        "(strategy fusion), so values are optimistic, most early in the hand; (2) after a "
        "pass, the rest of the bidding is made the way the bots bid (the trained CFR bidder, "
        "averaged over its mixed choices); (3) the unseen "
        "hands are dealt evenly: no inference from the other players' passes or calls, "
        "only from suits a player has shown out of; (4) values are per hand, ignoring "
        "the match score; (5) the trained bidder learned from deals played with every "
        "hand known, which favours whoever names trump: it calls very freely in round 2 "
        "(76-89% of the time the bidding reaches a seat), though it still beat point-count "
        "bidders in real play."
    ),
}


def explain_rules(session: FourHandedSession, topic: str = "all") -> dict[str, Any]:
    """Return rule and method text for ``topic``."""
    if topic == "all":
        return dict(RULES_TEXT)
    if topic not in RULES_TEXT:
        raise ToolError(f"topic must be one of {['all', *RULES_TEXT]}")
    return {topic: RULES_TEXT[topic]}


# ------------------------------------------------------------------- specs
_CARDS = "Cards are rank+suit, e.g. JH, TS (ten of spades), 9C; '10S' is also accepted."
_SAMPLES = {"type": "integer", "description": "Worlds to sample (default from settings)."}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "show_table",
        "description": "Show the tracked hand from the player's seat: phase, seats (you, "
        "left, partner, right), dealer, upcard, trump, maker, alone and who sits out, your "
        "hand, the bids so far, the trick with who played each card, tricks won by each "
        "side, who acts and your legal moves.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "mutates": False,
    },
    {
        "name": "get_advice",
        "description": "Analyze the player's current decision (a bid, the dealer's discard, "
        "or a card) and return every option's expected points for your side and odds, best "
        "first. Only works when it is the player's turn. Takes a few seconds.",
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
        "description": "Look back at a bid the player made this hand ('should I have ordered "
        "it up?', 'was going alone right?'). Re-analyzes it using only what was visible "
        "then and returns every option's expected points, best first, plus round, "
        "your_bid, your_bid_was_best and ev_lost. By default the player's latest bid; "
        "round picks round 1 or 2.",
        "parameters": {
            "type": "object",
            "properties": {
                "round": {
                    "type": "integer",
                    "enum": [1, 2],
                    "description": "Bidding round of the bid to review.",
                },
                "samples": _SAMPLES,
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
    {
        "name": "review_play",
        "description": "Look back at a card the player played (or, as dealer, discarded) "
        "this hand ('should I have led trump?', 'was my discard right?'). Re-analyzes it "
        "using only what was visible just before and returns every legal card's expected "
        "points, best first, plus trick (null for a discard), you_led, your_card, "
        "your_play_was_best, ev_lost, forced and close_call. Name it by trick (1-5) or by "
        "card; with neither, the player's most recent play.",
        "parameters": {
            "type": "object",
            "properties": {
                "trick": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "Trick the player played in (1 = first).",
                },
                "card": {"type": "string", "description": "The card. " + _CARDS},
                "samples": _SAMPLES,
            },
            "additionalProperties": False,
        },
        "mutates": False,
    },
    {
        "name": "review_hand",
        "description": "Look back over the whole hand ('review the hand I just played'). "
        "Re-analyzes every bid, discard and card the player chose, each on what was visible "
        "then, and returns per decision: kind, trick, move, best, ev_lost and grade (best, "
        "good = within the noise, inaccuracy, mistake, blunder, forced); summary (counts, "
        "ev_lost_total, worst and best_moves as decision indices); explain blocks for "
        "those; biggest_swings in your side's chance of winning the hand; and the result.",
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
                "dealer": {
                    "type": "string",
                    "enum": list(SEATS),
                    "description": "Who dealt, relative to the player.",
                },
                "hand": {
                    "type": "string",
                    "description": "Player's 5 cards, e.g. 'JH JD AH 9C KS'.",
                },
                "upcard": {"type": "string", "description": "The turned-up card."},
            },
            "required": ["dealer", "hand", "upcard"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "record_bid",
        "description": "Record a bid the player says was made, by whoever is to act: "
        "'pass', 'order up' (round 1; also the dealer picking it up), 'order up alone', a "
        "suit (round 2), or a suit followed by 'alone'. Never record a bid you recommended "
        "or one the player only asked about.",
        "parameters": {
            "type": "object",
            "properties": {"bid": {"type": "string"}},
            "required": ["bid"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "record_discard",
        "description": "Record the dealer's discard after picking up. Give the card only "
        "when the player is the dealer; another dealer's discard is unseen, so leave card "
        "out. " + _CARDS,
        "parameters": {
            "type": "object",
            "properties": {"card": {"type": "string"}},
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "record_play",
        "description": "Record a card the player says was played, by whoever is to act. "
        "Never record a card you recommended or one the player only asked about. " + _CARDS,
        "parameters": {
            "type": "object",
            "properties": {"card": {"type": "string"}},
            "required": ["card"],
            "additionalProperties": False,
        },
        "mutates": True,
    },
    {
        "name": "undo",
        "description": "Remove the last recorded bid, discard or play.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "mutates": True,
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
    "record_discard": record_discard,
    "record_play": record_play,
    "undo": undo,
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
    return [{k: v for k, v in s.items() if k != "mutates"} for s in TOOL_SPECS
            if not (read_only and s["mutates"])]  # fmt: skip


def run_tool(session: FourHandedSession, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Run one tool call and return its result, or ``{"error": ...}``.

    Parameters
    ----------
    session : FourHandedSession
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
