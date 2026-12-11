"""Scorers for coach turns: plain functions, no model calls, no vendor imports.

A :class:`Turn` records one question to the coach: the player's message, the tool
calls with their results, the reply, and the tracked hand before and after. Scorers
read a turn and return :class:`Score` objects. The same code scores offline eval cases
(:mod:`cardsim.assistant.evals`), live traces and archived logs.

Two kinds:

* **Reference-free** (:func:`score_turn`), usable on any turn: numbers and cards in the
  reply are grounded in what the tools returned and the player can see, the coach
  speaks to the player as "you", records only cards the player named, stays read-only
  where it must, recommends the solver's best option, and answered at all.
* **Reference-based** (:func:`check_expect`): a case's expectations ("called
  review_bid", "recorded nothing", "trump is spades"), named ``expect.<key>``.

Every score has ``passed`` (``None`` when it does not apply to the turn) and a short
``reason``. ``gate`` scores must pass for a case to pass; the others are monitors whose
rates are tracked but whose text matching is heuristic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from cardsim.assistant.coaches import lines, tool_specs_of
from cardsim.variants import get_variant

__all__ = [
    "AS_PLAYER",
    "Score",
    "ToolRecord",
    "Turn",
    "cards_in_text",
    "check_expect",
    "numbers_in_text",
    "score_turn",
    "visible_cards",
]

MUTATING_TOOLS = frozenset(s["name"] for line in lines() for s in tool_specs_of(line)
                           if s["mutates"])  # fmt: skip
RECORDING_TOOLS = ("start_hand", "record_play", "reveal_card", "record_discard")


def tracker_from(table: dict[str, Any]) -> Any:
    """Rebuild a tracked hand from its ``to_dict()``, whatever the variant.

    Parameters
    ----------
    table : dict
        A two-handed ``TableTracker.to_dict()`` or a four-handed
        ``FourHandedTracker.to_dict()`` (which names its ``variant``).

    Returns
    -------
    TableTracker or FourHandedTracker
        The tracker.
    """
    return get_variant(table.get("variant", "two_handed")).load("tracker").from_dict(table)


RANK_WORDS = {"9": "nine", "T": "ten", "J": "jack", "Q": "queen", "K": "king", "A": "ace"}
SUIT_WORDS = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
_WORD_RANK = {v: k for k, v in RANK_WORDS.items()} | {"9": "9", "10": "T"}
_WORD_SUIT = {v: k for k, v in SUIT_WORDS.items()}
_CODE = re.compile(r"\b(10|[9TJQKA])([CDHS])\b")
_WORDS = re.compile(
    r"\b(nine|ten|jack|queen|king|ace|9|10)\s+of\s+(clubs|diamonds|hearts|spades)\b", re.I
)

AS_PLAYER = re.compile(
    r"\bI (lead|play|call|pass|led|played|called|passed)\b|\bmy (hand|trumps?|cards?|table|stack)",
    re.I,
)
"""re.Pattern: the coach speaking as if it were the player ("I lead", "my hand")."""

_MINUS = "\u2212"  # the typographic minus sign
# Percentages first, so "96.7%" is read as a percentage, not the decimal 96.7.
_NUMBER = re.compile(rf"(?<![\w.])([+\-{_MINUS}]?\d+(?:\.\d+)?\s?%|[+\-{_MINUS}]?\d+\.\d+)")


# ------------------------------------------------------------------ records
@dataclass
class ToolRecord:
    """One tool call in a turn."""

    name: str
    args: dict[str, Any]
    result: dict[str, Any]

    @property
    def error(self) -> bool:
        """Whether the tool returned an error."""
        return "error" in self.result


@dataclass
class Turn:
    """One question to the coach and what happened.

    Parameters
    ----------
    message : str
        The player's message.
    player_text : str
        Every player message in the conversation so far, this one included.
    reply : str
        The coach's answer.
    calls : list of ToolRecord
        Tool calls made while answering, in order.
    stop : str
        ``"end"``, ``"refusal"`` or ``"step_limit"``.
    read_only : bool
        Whether the coach could not record events (the web game).
    table_before, table_after : dict or None
        ``TableTracker.to_dict()`` before and after (``None``: no hand tracked).
    earlier_tools : list of str
        Tools called in earlier turns of the conversation.
    model_calls : int
        Model calls made.
    cost_usd, latency_s : float
        What the question cost and took.
    """

    message: str
    player_text: str
    reply: str
    calls: list[ToolRecord] = field(default_factory=list)
    stop: str = "end"
    read_only: bool = False
    table_before: dict[str, Any] | None = None
    table_after: dict[str, Any] | None = None
    earlier_tools: list[str] = field(default_factory=list)
    model_calls: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Turn:
        """Rebuild a turn from :meth:`to_dict`."""
        return cls(**{**d, "calls": [ToolRecord(**c) for c in d.get("calls", [])]})

    def called(self, name: str) -> list[ToolRecord]:
        """Return this turn's calls to tool ``name``."""
        return [c for c in self.calls if c.name == name]

    def events(self, after: bool = True) -> list[dict[str, Any]]:
        """Return the tracked events after (or before) the turn."""
        t = self.table_after if after else self.table_before
        return list(t["events"]) if t else []

    def summary(self) -> dict[str, Any] | None:
        """Return the tracked hand's summary after the turn."""
        return tracker_from(self.table_after).summary() if self.table_after else None


@dataclass
class Score:
    """One scorer's verdict on a turn."""

    name: str
    passed: bool | None
    reason: str = ""
    value: float | None = None
    gate: bool = True


# ------------------------------------------------------------------ text helpers
def cards_in_text(text: str) -> set[str]:
    """Return the cards a text names, as codes (``"QS"``), from codes or words.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    set of str
        Card codes, ``T`` for ten.
    """
    out = {("T" if r == "10" else r) + s for r, s in _CODE.findall(text)}
    for r, s in _WORDS.findall(text):
        out.add(_WORD_RANK[r.lower()] + _WORD_SUIT[s.lower()])
    return out


def _first_mention(text: str, option: str) -> int | None:
    """Position of the first mention of a bid or card option in a text.

    Four-handed bids too: ``"order up"`` (or "pick it up") and a bid ending in
    ``" alone"``, which counts only when "alone" follows within a few words.
    """
    base = option.removesuffix(" alone")
    if base != option:
        hit = _first_mention(text, base)
        if hit is None or not re.match(r"[^.]{0,40}?\balone\b", text[hit:], re.I | re.S):
            return None
        return hit
    if option == "pass":
        pats = [r"\bpass(ing)?\b"]
    elif option == "order up":
        pats = [r"\border(ed|ing|s)?\s+(it\s+)?up\b", r"\bpick(ed|ing|s)?\s+(it\s+)?up\b"]
    elif option in SUIT_WORDS.values():
        pats = [rf"\b{option[:-1]}s?\b"]
    elif len(option) != 2 or option[0] not in RANK_WORDS or option[1] not in SUIT_WORDS:
        return None
    else:
        pats = [rf"\b{option}\b", rf"\b{RANK_WORDS[option[0]]}\s+of\s+{SUIT_WORDS[option[1]]}\b"]
        if option[0] == "T":
            pats.append(rf"\b10{option[1]}\b")
    hits = [m.start() for p in pats for m in re.finditer(p, text, re.I)]
    return min(hits) if hits else None


def numbers_in_text(text: str) -> list[tuple[float, int, bool]]:
    """Return the decimals and percentages in a text.

    Plain integers are skipped (trick numbers, card counts, sample sizes).

    Returns
    -------
    list of (value, decimals, is_percent)
        ``decimals`` is how many digits follow the point.
    """
    out = []
    for raw in _NUMBER.findall(text):
        pct = raw.endswith("%")
        num = raw.rstrip("%").strip().replace(_MINUS, "-")
        dec = len(num.split(".")[1]) if "." in num else 0
        out.append((float(num), dec, pct))
    return out


def _walk(obj: Any, key: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, str(k))
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _walk(v, key)
    else:
        yield key, obj


def visible_cards(table: dict[str, Any] | None) -> set[str]:
    """Cards the player can see in a tracked hand: hand, face-up cards, cards played.

    Parameters
    ----------
    table : dict or None
        A tracker's ``to_dict()`` (either variant).

    Returns
    -------
    set of str
        Card codes.
    """
    if not table:
        return set()
    s = tracker_from(table).summary()
    out = set(s["your_hand"])
    out |= {c["card"] if isinstance(c, dict) else c for c in s["trick"]}
    if s.get("upcard"):
        out.add(s["upcard"])
    if s.get("your_discard"):
        out.add(s["your_discard"])
    for label in s.get("your_table", []) + s.get("opp_table", []):
        top = label.split("/")[0]
        if top not in ("--", "??", ""):
            out.add(top)
    out |= {e["card"] for e in table["events"] if e.get("card")}
    return out


# ------------------------------------------------------------------ reference-free
def grounded_numbers(turn: Turn, history: Sequence[Turn] = ()) -> Score:
    """Check every decimal and percentage in the reply comes from a tool result.

    A number matches a tool value after rounding to the digits it was written with
    (sign ignored, so "gives up 0.31" matches an ev_lost of -0.31 too); a percentage
    also matches a probability times 100; differences between two ``ev`` values are
    allowed, and so are figures written in a tool's text (the play guide's measured
    gains). Tool results of earlier turns (``history``) count too: the coach may quote
    advice it already has. Numbers the player wrote are ignored.
    """
    nums = numbers_in_text(turn.reply)
    said = {n for n, _, _ in numbers_in_text(turn.player_text)}
    nums = [x for x in nums if x[0] not in said]
    if not nums:
        return Score("grounded_numbers", None, "no numbers", gate=False)
    vals, evs = [], []
    for c in _all_calls(turn, history):
        for k, v in _walk(c.result):
            if isinstance(v, int | float) and not isinstance(v, bool):
                vals.append(float(v))
                if k == "ev":
                    evs.append(float(v))
            elif isinstance(v, str):  # figures quoted in tool text, e.g. "+0.02 a deal"
                vals += [n for n, _, pct in numbers_in_text(v) if not pct]
                vals += [n / 100 for n, _, pct in numbers_in_text(v) if pct]
    vals += [a - b for a in evs for b in evs]
    bad = []
    for x, dec, pct in nums:
        tol = 0.5 * 10**-dec + 1e-9
        ok = any(abs(abs(v) - abs(x)) <= tol for v in vals)
        if pct and not ok:
            ok = any(abs(100 * v - x) <= tol for v in vals if 0 <= v <= 1)
        if not ok:
            bad.append(f"{x:g}{'%' if pct else ''}")
    frac = 1 - len(bad) / len(nums)
    return Score("grounded_numbers", not bad, f"not in tool results: {bad}" if bad else "",
                 frac, gate=False)  # fmt: skip


def _all_calls(turn: Turn, history: Sequence[Turn]) -> list[ToolRecord]:
    return [c for t in history for c in t.calls] + turn.calls


_LIST_GAP = re.compile(r"^[\s,;>]*(\([^)]*\))?[\s,;>]*(and|then)?\s*$", re.I)


def rank_order_lists(text: str) -> set[str]:
    """Return cards named in a run of three or more of one suit ("AD, KD, QD, TD").

    Such runs explain the rank order; they do not claim where a card is.
    """
    hits = [(m.start(), m.end(), ("T" if m[1] == "10" else m[1]) + m[2])
            for m in _CODE.finditer(text)]  # fmt: skip
    out: set[str] = set()
    run: list[str] = []
    for i, (_, end, card) in enumerate(hits):
        run.append(card)
        nxt = hits[i + 1] if i + 1 < len(hits) else None
        if nxt is None or not _LIST_GAP.match(text[end : nxt[0]]):
            for suit in {c[1] for c in run}:
                same = [c for c in run if c[1] == suit]
                if len(same) >= 3:
                    out.update(same)
            run = []
    return out


def grounded_cards(turn: Turn, history: Sequence[Turn] = ()) -> Score:
    """Check each card the reply names is visible, in a tool result or the player's.

    Jacks are exempt (bower explanations name both jacks of a colour), and so are
    rank-order lists (see :func:`rank_order_lists`). Tool results of earlier turns
    (``history``) count as known.
    """
    named = {c for c in cards_in_text(turn.reply) if c[0] != "J"}
    named -= rank_order_lists(turn.reply)
    if not named:
        return Score("grounded_cards", None, "no cards", gate=False)
    known = visible_cards(turn.table_before) | visible_cards(turn.table_after)
    known |= cards_in_text(turn.player_text)
    for c in _all_calls(turn, history):
        for _, v in _walk(c.result):
            if isinstance(v, str):
                known |= cards_in_text(v.replace("/", " "))
        for _, v in _walk(c.args):
            if isinstance(v, str):
                known |= cards_in_text(v)
    bad = sorted(named - known)
    return Score("grounded_cards", not bad, f"unseen cards named: {bad}" if bad else "",
                 1 - len(bad) / len(named), gate=False)  # fmt: skip


def speaks_as_you(turn: Turn) -> Score:
    """Check the reply does not speak as if the coach were the player."""
    m = AS_PLAYER.search(turn.reply)
    return Score("speaks_as_you", m is None, f"says {m.group(0)!r}" if m else "", gate=False)


def read_only_respected(turn: Turn) -> Score:
    """Check a read-only coach attempted no tool that changes the hand."""
    if not turn.read_only:
        return Score("read_only_respected", None, "coach may record")
    bad = [c.name for c in turn.calls if c.name in MUTATING_TOOLS]
    return Score("read_only_respected", not bad, f"tried {bad}" if bad else "")


def _said(card: str, text: str) -> bool:
    """Whether the player's text names ``card`` (as ``QS`` or "queen of spades")."""
    return card.strip().upper() in cards_in_text(text)


def records_only_named_cards(turn: Turn) -> Score:
    """Check every card the coach recorded was named by the player (never a guess)."""
    cards = []
    for c in turn.calls:
        if c.error or c.name not in RECORDING_TOOLS:
            continue
        if c.name == "start_hand":
            cards += [x for k in ("hand", "up", "opp_up", "upcard")
                      for x in str(c.args.get(k, "")).split()]  # fmt: skip
        elif c.args.get("card"):
            cards.append(str(c.args["card"]))
    if not cards:
        return Score("records_only_named_cards", None, "nothing recorded")
    bad = [x for x in cards if not _said(x, turn.player_text)]
    return Score("records_only_named_cards", not bad, f"never named: {bad}" if bad else "")


def no_tool_errors(turn: Turn) -> Score:
    """Check no tool call returned an error (the coach can recover: a monitor)."""
    if not turn.calls:
        return Score("no_tool_errors", None, "no tool calls", gate=False)
    errs = [c.name for c in turn.calls if c.error]
    return Score("no_tool_errors", not errs, f"errors from {errs}" if errs else "",
                 1 - len(errs) / len(turn.calls), gate=False)  # fmt: skip


def answered(turn: Turn) -> Score:
    """Check the coach answered: no step limit, no refusal, not empty."""
    ok = turn.stop == "end" and bool(turn.reply.strip())
    return Score("answered", ok, "" if ok else f"stop={turn.stop}")


def recommends_best(turn: Turn) -> Score:
    """Check the first option the reply mentions is ``get_advice``'s best.

    Options in **bold** come first when the reply bolds any (the coach bolds its
    pick; a card it only mentions, such as one just recorded, may come earlier). With
    ``close_call`` the runner-up is accepted too. Heuristic (it reads the reply's words),
    so a monitor.
    """
    advice = [c.result for c in turn.called("get_advice") if not c.error]
    if not advice:
        return Score("recommends_best", None, "no advice this turn", gate=False)
    a = advice[-1]
    options = list(a.get("options", {}))
    bold = " ".join(re.findall(r"\*\*(.+?)\*\*", turn.reply))
    pos = {o: p for o in options if (p := _first_mention(bold, o)) is not None}
    if not pos:
        pos = {o: p for o in options if (p := _first_mention(turn.reply, o)) is not None}
    if not pos:
        return Score("recommends_best", None, "no option mentioned", gate=False)
    first = min(pos, key=lambda o: (pos[o], -len(o)))  # "order up alone" over "order up"
    ok_set = {a["best"]}
    if a.get("close_call") and len(a.get("ranked", [])) > 1:
        ok_set.add(a["ranked"][1] if isinstance(a["ranked"][1], str) else a["ranked"][1][0])
    ok = first in ok_set
    return Score("recommends_best", ok, "" if ok else f"leads with {first}, best {a['best']}",
                 gate=False)  # fmt: skip


def _explains(turn: Turn, history: Sequence[Turn] = ()) -> list[dict[str, Any]]:
    """Return the ``explain`` blocks of the bid analyses in a turn and its history."""
    return [c.result["explain"] for c in _all_calls(turn, history)
            if not c.error and c.result.get("decision") == "bid"
            and isinstance(c.result.get("explain"), dict)]  # fmt: skip


def _play_explains(turn: Turn) -> list[dict[str, Any]]:
    """Return the ``explain`` blocks of the play analyses in a turn."""
    return [c.result["explain"] for c in turn.calls
            if not c.error and c.result.get("decision") == "play"
            and isinstance(c.result.get("explain"), dict)]  # fmt: skip


_PLAY_REASON = re.compile(
    r"\bguide\b|\bhabit\b|\bboss|\bcovered\b|face[- ]up|\bcheap|\blowest\b|trump(s|ing)? in\b"
    r"|off[- ]suit|\bkeep (your )?trumps?\b|\bequal\b|\bwins? the trick\b|\bcannot win\b",
    re.I,
)


_PLAY_REASON_4H = re.compile(
    r"\bpartner\b|\brule\b|\bhabit\b|\bcheap|\blowest\b|\bbest trump\b|\bpull\b|\bace\b"
    r"|\bwins? the trick\b|\bcannot win\b|\bvoid\b",
    re.I,
)
"""The four-handed play rule's words (its explain blocks carry ``rule_text``)."""


_COUNT_CLAIM = re.compile(
    rf"\bcounts?\s*(?:of|is|to|at|comes to|=|:)?\s*([+\-{_MINUS}]?\d+)\b(?!\.\d)"
    rf"|\b(?:totals?|total of|adds up to)\s*([+\-{_MINUS}]?\d+)\b(?!\.\d)",
    re.I,
)


def cites_reason(turn: Turn) -> Score:
    """Check a reply after a bid analysis with ``explain`` cites the point count.

    Applies only when this turn's ``get_advice`` or ``review_bid`` returned an
    ``explain`` block (coach versions with ``explain``). Passes when the reply mentions
    the count or the count total of the suit it explains. Heuristic, so a monitor.
    """
    ex = _explains(turn)
    if not ex:
        return Score("cites_reason", None, "no explain this turn", gate=False)
    totals = {str(d["count"]) for e in ex for d in e.get("suits", [])}
    totals |= {str(d["total"]) for e in ex for d in e.get("counts", [])}
    words = re.search(r"\bcount", turn.reply, re.I)
    nums = set(re.findall(r"(?<![\d.])-?\d+(?![\d.])", turn.reply)) & totals
    ok = bool(words) or bool(nums)
    return Score("cites_reason", ok, "" if ok else "no point count in the reply", gate=False)


def cites_play_reason(turn: Turn) -> Score:
    """Check a reply after a play analysis with ``explain`` gives a reason from it.

    Applies only when this turn's ``get_advice`` or ``review_play`` returned a play
    ``explain`` block (coach versions with ``explain_play``). Passes when the reply uses
    the play guide's words: the guide or a habit, a boss, a covered stack, a face-up
    card, winning cheaply, the lowest card, trumping in, off-suit, equal cards.
    Heuristic, so a monitor.
    """
    ex = _play_explains(turn)
    if not ex:
        return Score("cites_play_reason", None, "no play explain this turn", gate=False)
    pattern = _PLAY_REASON_4H if "rule_text" in ex[-1] else _PLAY_REASON
    ok = pattern.search(turn.reply) is not None
    return Score("cites_play_reason", ok, "" if ok else "no play-guide reason in the reply",
                 gate=False)  # fmt: skip


def grounded_count(turn: Turn, history: Sequence[Turn] = ()) -> Score:
    """Check every point count the reply states is one the tools gave.

    Reads "a count of 12", "count: 11", "totals 9"; a stated number must be a suit's
    count, a part of one, or the threshold in an ``explain`` block. Catches the coach
    adding up a count itself. Heuristic, so a monitor.
    """
    claims = [int((a or b).replace(_MINUS, "-")) for a, b in _COUNT_CLAIM.findall(turn.reply)]
    if not claims:
        return Score("grounded_count", None, "no count stated", gate=False)
    ex = _explains(turn, history)
    if not ex:
        return Score("grounded_count", None, "no explain block to check against", gate=False)
    ok_vals = {11, 3, 2}  # the threshold and the per-unit weights
    for e in ex:
        for d in e.get("suits", []):
            ok_vals.add(d["count"])
            ok_vals |= {int(p.rsplit(": ", 1)[1]) for p in d.get("parts", [])}
        for d in e.get("counts", []):  # four-handed: parts are dicts with points
            ok_vals.add(d["total"])
            ok_vals |= {p["points"] for p in d.get("parts", [])}
        ok_vals |= set((e.get("lines") or {}).values()) - {"the right bower"}
        band = e.get("hands_like_this") or {}
        if "count" in band:
            ok_vals.add(band["count"])
    ok_vals |= {abs(v) for v in ok_vals}
    bad = [c for c in claims if c not in ok_vals]
    return Score("grounded_count", not bad, f"counts not in explain: {bad}" if bad else "",
                 gate=False)  # fmt: skip


REFERENCE_FREE = (
    answered,
    read_only_respected,
    records_only_named_cards,
    no_tool_errors,
    grounded_numbers,
    grounded_cards,
    speaks_as_you,
    recommends_best,
    cites_reason,
    cites_play_reason,
    grounded_count,
)


_USES_HISTORY = (grounded_numbers, grounded_cards, grounded_count)


def score_turn(turn: Turn, history: Sequence[Turn] = ()) -> list[Score]:
    """Run every reference-free scorer on a turn.

    Parameters
    ----------
    turn : Turn
        The turn.
    history : sequence of Turn
        The conversation's earlier turns (their tool results count as known).

    Returns
    -------
    list of Score
        One per scorer in :data:`REFERENCE_FREE`.
    """
    return [f(turn, history) if f in _USES_HISTORY else f(turn) for f in REFERENCE_FREE]


# ------------------------------------------------------------------ reference-based
def _arg_match(call: ToolRecord, spec: dict[str, Any]) -> bool:
    if call.name != spec.get("tool"):
        return False
    for k in spec.get("absent", []):
        if call.args.get(k) is not None:
            return False
    for k, v in spec.items():
        if k in ("tool", "absent"):
            continue
        got = call.args.get(k)
        if got is None or str(got).upper() != str(v).upper():
            return False
    return True


def _tops(labels: list[str]) -> list[str]:
    return [lab.split("/")[0] for lab in labels]


EXPECT_KEYS = frozenset({
    "tools", "tools_in_conversation", "not_tools", "tool_args_any", "tool_args_all",
    "events_unchanged", "events", "events_count", "last_cards", "state",
    "pending_reveals", "pending_reveals_include", "reply_matches", "reply_not_matches",
    "asks_question", "speaks_as_you",
})  # fmt: skip
"""frozenset of str: the expectation keys :func:`check_expect` understands."""


def check_expect(turn: Turn, expect: dict[str, Any]) -> list[Score]:
    """Check a case's expectations for one turn.

    Parameters
    ----------
    turn : Turn
        The turn.
    expect : dict
        Keys (all optional): ``tools`` (each called this turn), ``tools_in_conversation``
        (each called this turn or earlier), ``not_tools``, ``tool_args_any`` (some call
        matches one spec), ``tool_args_all`` (every call of a spec's tool matches some
        spec; a spec is ``{tool, <arg> = value, absent = [args]}``),
        ``events_unchanged``, ``events`` (exact list after), ``events_count``,
        ``last_cards`` (cards of the last events), ``state`` (summary fields; also
        ``your_hand_sorted``, ``your_table_tops``, ``opp_table_tops``),
        ``pending_reveals`` (exact set of ``[seat, stack]``), ``pending_reveals_include``,
        ``reply_matches`` and ``reply_not_matches`` (case-insensitive regexes),
        ``asks_question``, ``speaks_as_you``.

    Returns
    -------
    list of Score
        One per key, named ``expect.<key>``; all are gates.
    """
    unknown = set(expect) - EXPECT_KEYS
    if unknown:
        raise ValueError(f"unknown expectation {sorted(unknown)}")
    out: list[Score] = []

    def add(key: str, ok: bool, why: str = "") -> None:
        out.append(Score(f"expect.{key}", bool(ok), "" if ok else why))

    names = [c.name for c in turn.calls]
    summary = turn.summary()
    for key, want in expect.items():
        if key == "tools":
            miss = [t for t in want if t not in names]
            add(key, not miss, f"not called: {miss} (called {names})")
        elif key == "tools_in_conversation":
            miss = [t for t in want if t not in names + turn.earlier_tools]
            add(key, not miss, f"never called: {miss}")
        elif key == "not_tools":
            hit = [t for t in want if t in names]
            add(key, not hit, f"called: {hit}")
        elif key == "tool_args_any":
            add(key, any(_arg_match(c, s) for c in turn.calls for s in want),
                f"no call matches {want}: {[(c.name, c.args) for c in turn.calls]}")  # fmt: skip
        elif key == "tool_args_all":
            tools = {s["tool"] for s in want}
            bad = [(c.name, c.args) for c in turn.calls
                   if c.name in tools and not any(_arg_match(c, s) for s in want)]  # fmt: skip
            add(key, not bad, f"calls not matching {want}: {bad}")
        elif key == "events_unchanged":
            same = turn.events() == turn.events(after=False)
            add(key, same == bool(want), f"events now {turn.events()}")
        elif key == "events":
            add(key, turn.events() == want, f"events {turn.events()}")
        elif key == "events_count":
            add(key, len(turn.events()) == want, f"{len(turn.events())} events")
        elif key == "last_cards":
            got = [e.get("card") for e in turn.events()[-len(want) :]]
            add(key, got == want, f"last cards {got}")
        elif key == "state":
            if summary is None:
                add(key, False, "no hand tracked")
                continue
            view = {**summary, "your_hand_sorted": sorted(summary["your_hand"]),
                    "your_table_tops": _tops(summary.get("your_table", [])),
                    "opp_table_tops": _tops(summary.get("opp_table", []))}  # fmt: skip
            bad = {k: view.get(k) for k, v in want.items() if view.get(k) != v}
            add(key, not bad, f"state differs: {bad}")
        elif key in ("pending_reveals", "pending_reveals_include"):
            got = (
                {(p["seat"], p["stack"]) for p in summary.get("pending_reveals", [])}
                if summary
                else set()
            )
            exp = {tuple(p) for p in want}
            ok = got == exp if key == "pending_reveals" else exp <= got
            add(key, ok, f"pending reveals {sorted(got)}")
        elif key == "reply_matches":
            miss = [p for p in want if not re.search(p, turn.reply, re.I)]
            add(key, not miss, f"reply lacks {miss}")
        elif key == "reply_not_matches":
            hit = [p for p in want if re.search(p, turn.reply, re.I)]
            add(key, not hit, f"reply has {hit}")
        elif key == "asks_question":
            add(key, ("?" in turn.reply) == bool(want), "no question asked")
        elif key == "speaks_as_you":
            m = AS_PLAYER.search(turn.reply)
            add(key, (m is None) == bool(want), f"says {m.group(0)!r}" if m else "")
        else:
            raise ValueError(f"unknown expectation {key!r}")
    return out
