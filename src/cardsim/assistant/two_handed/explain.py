"""Reasons a player can learn from, for the coach's bid advice.

The analysis says *what* is best (expected points over sampled deals). This module adds
*why*, in terms a player can use at the table without a computer:

- which suit the bots pick and why: the suit-value table, the linear suit rule of
  :data:`~cardsim.games.euchre.two_handed.agents.SUIT_RULE_WEIGHTS` (since 2026-12-06,
  ``docs/findings/suit_rule_playouts.md``);
- the point count of that suit, part by part (``docs/findings/bid_10k_w200.md``,
  section c), and where hands with that count usually land;
- the facts the count leaves out (off-suit aces, the left bower, low trumps, the
  opponent's face-up bowers), sized with the suit-value table of section b;
- the odds in words ("about 3 times in 4"), the scoring behind the 2-in-3 break-even,
  and what passing is worth (the stuck dealer can be euchred).

Everything here is computed from the visible cards and the analysis result, so the
coach can quote it instead of inventing reasons. :func:`explain_bid` is added to a bid
analysis by :func:`cardsim.assistant.two_handed.tools.get_advice` and ``review_bid`` when the coach
version has ``explain = true``.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from cardsim.core.cards import iter_bits
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.agents import (
    COUNT_WEIGHTS,
    SUIT_RULE_WEIGHTS,
    call_count,
    pick_suit,
    suit_features,
    suit_value,
)
from cardsim.games.euchre.two_handed.game import Phase, TwoHandedState
from cardsim.games.euchre.two_handed.tracker import TableTracker

__all__ = [
    "COUNT_BANDS",
    "COUNT_RULE",
    "COUNT_THRESHOLD",
    "SUIT_RULE",
    "SUIT_VALUE_WEIGHTS",
    "cost_in_words",
    "count_parts",
    "explain_bid",
    "odds_in_words",
]

COUNT_THRESHOLD = 11
"""int: the non-dealer calls at this count or more."""

COUNT_RULE = (
    "Point count, in the suit with the highest suit value: 3 per trump you can see "
    "(bowers included), +2 for the right bower, +2 per other suit you have no card in (a "
    "void), -2 per trump on the opponent's face-up cards. As the non-dealer, call at "
    f"{COUNT_THRESHOLD} or more."
)
"""str: the count in one sentence, for the player."""

COUNT_BANDS: dict[int, tuple[float, int, str]] = {
    4: (0.01, 141, "pass"),
    5: (0.01, 110, "pass"),
    6: (0.08, 445, "pass"),
    7: (0.14, 1041, "pass"),
    8: (0.24, 322, "pass"),
    9: (0.34, 1962, "close"),
    10: (0.44, 613, "close"),
    11: (0.55, 1244, "close"),
    12: (0.68, 1342, "call"),
    13: (0.73, 280, "call"),
    14: (0.86, 1271, "call"),
    15: (0.91, 161, "call"),
    16: (0.90, 424, "call"),
    17: (0.96, 308, "call"),
    19: (0.97, 242, "call"),
}
"""dict: count total -> (share of non-dealer hands where calling was best, hands, verdict),
from ``docs/findings/bid_10k_w200.md`` section c (totals with at least 30 hands)."""

SUIT_VALUE_WEIGHTS = {
    k: round(v, 2) for k, v in SUIT_RULE_WEIGHTS["non_dealer"].items() if k != "hand_trumps"
}
"""dict: expected points per unit of each feature of a suit as trump: the bots' suit rule
(:data:`~cardsim.games.euchre.two_handed.agents.SUIT_RULE_WEIGHTS`, non-dealer fit) rounded, without
the near-zero ``hand_trumps`` term."""

SUIT_RULE = (
    "Which suit: the bots call the suit with the highest suit value. For each suit as "
    f"trump, add about +{SUIT_VALUE_WEIGHTS['trumps']:.2f} per trump you can see, "
    f"+{SUIT_VALUE_WEIGHTS['right']:.2f} more for the right bower, "
    f"+{SUIT_VALUE_WEIGHTS['left']:.2f} for the left, "
    f"+{SUIT_VALUE_WEIGHTS['off_aces']:.2f} per ace of another suit, "
    f"+{SUIT_VALUE_WEIGHTS['voids']:.2f} per void, "
    f"{SUIT_VALUE_WEIGHTS['opp_trumps']:.2f} per trump on the opponent's face-up cards "
    f"({SUIT_VALUE_WEIGHTS['opp_bowers']:.2f} more for a bower), and small amounts for the "
    "other trump cards. An off-suit ace counts for every suit but its own, so aces steer "
    "the choice away from their suit. The stuck dealer uses the same table with slightly "
    "different weights."
)
"""str: the suit-choice rule in words, for the player."""

_ACE, _KING = 5, 4
_LEFT_OUT = ("off_aces", "left", "trump_ace", "low_trumps", "opp_bowers")
"""Features of the suit-value table that the count does not use."""

_SCORING = (
    "Calling: +1 when you make it (7+ tricks; +2 for all 12), -2 when euchred, so a call "
    "made 2 times in 3 only breaks even. Passing as the non-dealer: the dealer must call, "
    "and you score +2 when they are euchred, -1 when they make it."
)


# ------------------------------------------------------------------ words
def odds_in_words(p: float) -> str:
    """Say a probability as a simple frequency, e.g. ``"about 3 times in 4"``.

    Parameters
    ----------
    p : float
        Probability in [0, 1].

    Returns
    -------
    str
        The nearest fraction with a small denominator (2-6, or 10 when nothing closer).
    """
    if p >= 0.985:
        return "almost always"
    if p <= 0.015:
        return "almost never"
    if p < 0.09:
        return f"about 1 time in {round(1 / p)}"
    if p > 0.91:
        n = round(1 / (1 - p))
        return f"about {n - 1} times in {n}"
    best = min(
        (Fraction(n, d) for d in (2, 3, 4, 5, 6, 10) for n in range(1, d)),
        key=lambda f: (round(abs(float(f) - p), 3), f.denominator),
    )
    if best == Fraction(1, 2):
        return "about half the time"
    return f"about {best.numerator} time{'s' if best.numerator > 1 else ''} in {best.denominator}"


def cost_in_words(ev_lost: float) -> str:
    """Say an expected-points loss as "about a point every N hands like this".

    Parameters
    ----------
    ev_lost : float
        Expected points given up per hand (0 or more).

    Returns
    -------
    str
        Plain-words size of the loss.
    """
    if ev_lost < 0.02:
        return "next to nothing"
    if ev_lost >= 0.75:
        return f"about {round(ev_lost)} point{'s' if round(ev_lost) > 1 else ''} a hand"
    if ev_lost >= 0.4:
        f = Fraction(ev_lost).limit_denominator(4)
        return (f"about {f.numerator} point{'s' if f.numerator > 1 else ''} every "
                f"{f.denominator} hands like this")  # fmt: skip
    return f"about 1 point every {round(1 / ev_lost)} hands like this"


# ------------------------------------------------------------------ the count
def _features(state: TwoHandedState, player: int, trump: int) -> dict[str, Any]:
    """Visible-card features of ``trump`` for ``player``, with the cards behind them."""
    t = trump_tables(trump)
    mine = list(iter_bits(state.available(player)))
    opp_up = list(iter_bits(state.up_mask(1 - player)))
    trumps = [c for c in mine if t.eff_suit[c] == trump]
    present = {int(t.eff_suit[c]) for c in mine}
    low = [
        c
        for c in trumps
        if c not in (t.right_bower, t.left_bower) and EUCHRE_SPEC.rank(c) not in (_ACE, _KING)
    ]
    return {
        "trumps": trumps,
        "right": [c for c in trumps if c == t.right_bower],
        "left": [c for c in trumps if c == t.left_bower],
        "trump_ace": [c for c in trumps if c != t.left_bower and EUCHRE_SPEC.rank(c) == _ACE],
        "trump_king": [c for c in trumps if c != t.left_bower and EUCHRE_SPEC.rank(c) == _KING],
        "low_trumps": low,
        "off_aces": [c for c in mine if t.eff_suit[c] != trump and EUCHRE_SPEC.rank(c) == _ACE],
        "voids": [s for s in range(4) if s != trump and s not in present],
        "opp_trumps": [c for c in opp_up if t.eff_suit[c] == trump],
        "opp_bowers": [c for c in opp_up if c in (t.right_bower, t.left_bower)],
    }


def _names(cards: list[int]) -> str:
    return " ".join(EUCHRE_SPEC.name(c) for c in cards)


def count_parts(state: TwoHandedState, player: int, trump: int) -> dict[str, Any]:
    """Return a suit's point count with each part spelled out.

    Parameters
    ----------
    state : TwoHandedState
        Bidding-phase state.
    player : int
        Bidder seat.
    trump : int
        Candidate trump suit.

    Returns
    -------
    dict
        ``suit``, ``count`` (equal to :func:`~cardsim.games.euchre.two_handed.agents.call_count`),
        ``parts`` (one line per part of the count) and ``left_out`` (facts the count
        does not use, each with ``fact``, ``direction`` and ``value``: the
        suit-value table's expected points, see :data:`SUIT_VALUE_WEIGHTS`).
    """
    f = _features(state, player, trump)
    w = COUNT_WEIGHTS
    parts = []
    n = len(f["trumps"])
    if n:
        parts.append(f"{n} trump{'s' if n > 1 else ''} ({_names(f['trumps'])}): +{w['trumps'] * n}")
    if f["right"]:
        parts.append(f"right bower ({_names(f['right'])}): +{w['right']}")
    for s in f["voids"]:
        parts.append(f"void in {SUIT_NAMES[s]}: +{w['voids']}")
    if f["opp_trumps"]:
        k = len(f["opp_trumps"])
        parts.append(
            f"opponent's face-up trump{'s' if k > 1 else ''} "
            f"({_names(f['opp_trumps'])}): {w['opp_trumps'] * k}"
        )
    count = call_count(state, player, trump)
    left_out = []
    sv = SUIT_VALUE_WEIGHTS
    if f["off_aces"]:
        k = len(f["off_aces"])
        left_out.append(
            {
                "fact": f"{k} off-suit ace{'s' if k > 1 else ''} ({_names(f['off_aces'])})",
                "direction": "helps this suit, but helps passing almost as much: an ace wins a "
                "trick whichever suit is trump, so aces decide which suit, not whether to call",
                "value": round(sv["off_aces"] * k, 2),
            }
        )
    if f["left"]:
        left_out.append(
            {
                "fact": f"the left bower ({_names(f['left'])})",
                "direction": "helps: the second-highest trump, counted only as a plain trump",
                "value": sv["left"],
            }
        )
    if f["trump_ace"]:
        left_out.append(
            {
                "fact": f"the ace of trump ({_names(f['trump_ace'])})",
                "direction": "helps a little",
                "value": sv["trump_ace"],
            }
        )
    if len(f["low_trumps"]) >= 2 and not (f["right"] or f["left"] or f["trump_ace"]):
        k = len(f["low_trumps"])
        left_out.append(
            {
                "fact": f"your trumps are low ({_names(f['low_trumps'])}), no bower or ace",
                "direction": "hurts: low trumps are beaten by the high ones you cannot see",
                "value": round(sv["low_trumps"] * k, 2),
            }
        )
    if f["opp_bowers"]:
        k = len(f["opp_bowers"])
        left_out.append(
            {
                "fact": f"the opponent shows a bower face up ({_names(f['opp_bowers'])})",
                "direction": "hurts more than an ordinary face-up trump",
                "value": round(sv["opp_bowers"] * k, 2),
            }
        )
    return {"suit": SUIT_NAMES[trump], "count": count, "parts": parts, "left_out": left_out}


def _band(count: int) -> dict[str, Any] | None:
    """Where non-dealer hands with this count usually land (nearest tabulated total)."""
    key = min(COUNT_BANDS, key=lambda k: (abs(k - count), k))
    if abs(key - count) > 1:
        key = 4 if count < 4 else 19
    share, n, verdict = COUNT_BANDS[key]
    return {
        "count": key,
        "calling_was_best": share,
        "in_words": odds_in_words(share),
        "hands": n,
        "verdict": verdict,
    }


# ------------------------------------------------------------------ explain
def _suit_value(state: TwoHandedState, player: int, trump: int, role: str) -> dict[str, float]:
    """Each feature's part of the bots' suit value of ``trump`` (role's weights)."""
    w = SUIT_RULE_WEIGHTS[role]
    return {k: w[k] * v for k, v in suit_features(state, player, trump).items()}


def _value_reasons(va: dict[str, float], vb: dict[str, float], a: str, b: str) -> list[str]:
    """Return the biggest feature differences between two suits' values, in words."""
    diffs = sorted(((va[k] - vb[k], k) for k in va), key=lambda x: -abs(x[0]))
    out = []
    for d, k in diffs[:3]:
        if abs(d) >= 0.1:
            out.append(f"{_FEATURE_WORDS[k]}: points to {a if d > 0 else b} (worth about "
                       f"{abs(d):.2f} expected points in the suit-value table)")  # fmt: skip
    return out


def explain_bid(tracker: TableTracker, analysis: dict[str, Any]) -> dict[str, Any]:
    """Return plain-words reasons for a bid analysis.

    Parameters
    ----------
    tracker : TableTracker
        The hand as it stood at the bid (the player is to bid).
    analysis : dict
        The bid analysis of :func:`cardsim.analysis.two_handed.advice.advise` for that position.

    Returns
    -------
    dict
        ``suit_rule`` (how the bots pick the suit) and ``count_rule``; ``suits``
        (:func:`count_parts` per suit with its suit ``value``, highest value first: the
        first is the suit the rule picks); ``count_says`` (what the rules do: call that
        suit, or pass when its count is under the line) and ``count_suit`` (the rule's
        suit); ``suit_choice`` when another suit has a higher count (why the suit value
        prefers the rule's suit); for the non-dealer, ``hands_like_this`` (how often
        calling was best at this count in the 10,000-deal study); ``analysis_says``;
        ``agree``; when they disagree, ``beyond_the_count`` (why the analysis differs,
        biggest first); ``odds`` (the best call's chance of making it and of being
        euchred, in words); for the non-dealer, ``pass`` (how often the stuck dealer is
        euchred) and ``call_needs`` (the chance of making it that calling must beat to be
        worth more than passing); and ``scoring``.
    """
    s = tracker.state
    me = tracker.seat
    non_dealer = s.phase == Phase.BID_NON_DEALER
    role = "non_dealer" if non_dealer else "dealer"
    pick = pick_suit(s, me, role)
    values = {t: suit_value(s, me, t, role) for t in range(4)}
    order = sorted(range(4), key=lambda t: (t != pick, -values[t], t))
    suits = [count_parts(s, me, t) | {"value": round(values[t], 2)} for t in order]
    top = suits[0]
    count_says = "pass" if non_dealer and top["count"] < COUNT_THRESHOLD else top["suit"]
    opts = analysis["options"]
    best = analysis["best"]
    calls = [o for o in analysis["ranked"] if o != "pass"]
    best_call = calls[0]
    out: dict[str, Any] = {
        "suit_rule": SUIT_RULE,
        "count_rule": COUNT_RULE
        if non_dealer
        else COUNT_RULE.split(" As the")[0]
        + " The dealer must call: the suit value picks the suit, and the count only shows "
        "how strong it is.",
        "suits": suits,
        "count_suit": top["suit"],
        "count_says": count_says,
        "analysis_says": best,
        "agree": count_says == best,
    }
    most = max(suits, key=lambda d: d["count"])
    if most["count"] > top["count"]:
        reasons = _value_reasons(
            _suit_value(s, me, pick, role),
            _suit_value(s, me, SUIT_NAMES.index(most["suit"]), role),
            top["suit"],
            most["suit"],
        )
        out["suit_choice"] = (
            f"{most['suit']} has the higher count ({most['count']} against "
            f"{top['count']}), but {top['suit']} has the higher suit value "
            f"({top['value']:.2f} against {most['value']:.2f}), so the bots pick "
            f"{top['suit']}" + (": " + "; ".join(reasons) if reasons else "")
        )
    if non_dealer:
        out["hands_like_this"] = _band(top["count"])
    if not out["agree"]:
        out["beyond_the_count"] = _beyond(s, me, role, count_says, best, top, suits)
    o = opts[best_call]
    out["odds"] = {
        "call": best_call,
        "p_make": o["p_make"],
        "make_in_words": odds_in_words(o["p_make"]),
        "p_euchred": o["p_euchred"],
        "euchred_in_words": odds_in_words(o["p_euchred"]),
    }
    if non_dealer and "pass" in opts:
        q = opts["pass"]["p_euchred"]
        out["pass"] = {
            "dealer_euchred": q,
            "in_words": odds_in_words(q),
            "meaning": "if you pass, the dealer must call; this is how often they are "
            "euchred (+2 to you)",
        }
        need = min(1.0, q + 1 / 3)
        out["call_needs"] = {
            "p_make": round(need, 3),
            "in_words": odds_in_words(need),
            "meaning": "calling beats passing about when your chance of making it is more "
            "than the dealer's chance of being euchred plus 1 in 3 (ignoring marches)",
        }
    out["scoring"] = _SCORING
    return out


def _beyond(
    s: TwoHandedState,
    me: int,
    role: str,
    count_says: str,
    best: str,
    top: dict[str, Any],
    suits: list[dict[str, Any]],
) -> list[str]:
    """Reasons the analysis differs from the rules (suit value, then count), biggest first."""
    by_suit = {d["suit"]: d for d in suits}
    out = []
    if count_says != "pass" and best != "pass":
        # Which suit: the rule picked the highest suit value, the analysis another suit.
        a, b = SUIT_NAMES.index(best), SUIT_NAMES.index(count_says)
        out += [r for r in _value_reasons(_suit_value(s, me, a, role),
                                          _suit_value(s, me, b, role), best, count_says)
                if f"points to {best}" in r]  # fmt: skip
        va, vb = top["value"], by_suit[best]["value"]
        if va - vb < 0.1:
            out.append(
                f"{count_says} and {best} are nearly level in the suit-value table ({va:.2f} "
                f"against {vb:.2f}), so it is close: the analysis, which plays the hand out, "
                f"prefers {best}"
            )
        else:
            out.append(
                f"the suit-value table prefers {count_says} ({va:.2f} against {vb:.2f} for "
                f"{best}): the analysis, which plays the hand out, sees something the table "
                f"misses, so trust it on {best}"
            )
        return out
    suit = count_says if count_says != "pass" else best
    band = _band(by_suit[suit]["count"])
    if band and band["verdict"] == "close":
        out.append(
            f"a count of {by_suit[suit]['count']} is in the close zone: calling was "
            f"best in {band['in_words'].removeprefix('about ')} such hands"
        )
    for lo in sorted(by_suit[suit]["left_out"], key=lambda d: -abs(d["value"])):
        if "off-suit ace" in lo["fact"]:
            if best == "pass":
                out.append(f"{lo['fact']}: they would win tricks for you after a pass too")
            continue
        out.append(f"{lo['fact']}: {lo['direction']}")
    return out


_FEATURE_WORDS = {
    "trumps": "the number of trumps",
    "right": "the right bower",
    "left": "the left bower",
    "trump_ace": "the ace of trump",
    "trump_king": "the king of trump",
    "low_trumps": "low trumps",
    "off_aces": "off-suit aces",
    "voids": "voids",
    "opp_trumps": "the opponent's face-up trumps",
    "opp_bowers": "the opponent's face-up bowers",
    "hand_trumps": "trumps in your hand rather than face up",
}
