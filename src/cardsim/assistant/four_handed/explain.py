"""Plain-words reasons for four-handed advice: the point count, the discard and the card.

The four-handed coach teaches from the same simple rules the bots use, so a player can
make the call alone next time:

* bids: the point count (:data:`~cardsim.games.euchre.four_handed.agents.COUNT_WEIGHTS`,
  :func:`~cardsim.games.euchre.four_handed.agents.bid_count`) part by part, against the
  lines of the point-count rule (order up at 12, name a suit at 11, alone at 17 with the
  right bower), what the rule would bid and whether the recommended bid agrees; when
  the trained CFR bidder recommends the bid, also how often it makes each bid
  (:func:`explain_bid`);
* the dealer's discard: the bot's rule
  (:func:`~cardsim.games.euchre.four_handed.agents.choose_discard`) and why it
  picks that card (:func:`explain_discard`);
* card play: the bot's partner-aware rule
  (:func:`~cardsim.games.euchre.four_handed.agents.heuristic_play`), which branch of it
  applies, and the trick and score facts behind it (:func:`explain_play`).

Odds and costs are said in words (:mod:`cardsim.assistant.words`). Every fact comes from
the player's own cards, the upcard and the cards already played.
"""

from __future__ import annotations

from typing import Any

from cardsim.assistant.words import odds_in_words
from cardsim.core.cards import iter_bits, popcount
from cardsim.games.euchre.four_handed.agents import (
    COUNT_WEIGHTS,
    HeuristicAgent,
    bid_count,
    choose_discard,
    heuristic_play,
)
from cardsim.games.euchre.four_handed.game import (
    CALL_ALONE_BASE,
    CALL_BASE,
    FourHandedState,
    Phase,
    trick_seats,
)
from cardsim.games.euchre.four_handed.tracker import FourHandedTracker, bid_name
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables

__all__ = [
    "ALONE_THRESHOLD",
    "CALL_THRESHOLD",
    "COUNT_RULE",
    "ORDER_THRESHOLD",
    "count_parts",
    "explain_bid",
    "explain_discard",
    "explain_play",
]

_ACE = 5
_JACK = 2

_BOT = HeuristicAgent()
ORDER_THRESHOLD = _BOT.order_threshold
"""int: round 1, order up (or, as dealer, pick it up) at this count or more."""
CALL_THRESHOLD = _BOT.call_threshold
"""int: round 2, name the suit with the highest count at this count or more."""
ALONE_THRESHOLD = _BOT.alone_threshold
"""int: go alone at this count or more when holding the right bower."""

COUNT_RULE = (
    "Point count for a trump suit: 3 per trump, +2 more for the right bower and +1 more "
    "for the left, +2 per off-suit ace, +1 per off-suit void when you hold 2 or more "
    "trumps. In round 1 the upcard counts too: +2 when it goes to your side (your partner "
    "deals), -2 when it goes to the other side, 2 more either way when it is the right "
    "bower; as dealer, count the hand you keep after picking up and discarding. Order up "
    f"at {ORDER_THRESHOLD}, name a suit in round 2 at {CALL_THRESHOLD} (the stuck dealer "
    f"always names one), go alone at {ALONE_THRESHOLD} with the right bower."
)
"""str: the bots' bidding rule in words."""

_SCORING = (
    "Making trump scores 1 point (3 or 4 tricks), 2 for all 5 (a march), 4 for a march "
    "alone; being euchred gives the other side 2. So a call is worth making when your "
    "side makes it well over 2 times in 3 against what passing gives."
)


def _names(cards: list[int]) -> str:
    return " ".join(EUCHRE_SPEC.name(c) for c in cards)


def _role(state: FourHandedState, seat: int) -> str:
    if seat == state.dealer:
        return "dealer"
    if (seat & 1) == (state.dealer & 1):
        return "dealer's partner"
    return "opponent of the dealer"


def count_parts(state: FourHandedState, seat: int, trump: int) -> dict[str, Any]:
    """Return ``seat``'s point count for naming ``trump`` now, part by part.

    Parameters
    ----------
    state : FourHandedState
        A bidding-phase state.
    seat : int
        The bidder.
    trump : int
        The suit.

    Returns
    -------
    dict
        ``suit``, ``total`` (equal to :func:`bid_count`) and ``parts`` (each ``what``,
        ``cards`` and ``points``, in the count's order); for the dealer in round 1 also
        ``discard``, the card the count assumes they throw away.
    """
    w = COUNT_WEIGHTS
    t = trump_tables(trump)
    hand = state.hands[seat]
    out: dict[str, Any] = {"suit": SUIT_NAMES[trump]}
    round1 = state.phase == Phase.BID_R1
    if round1 and seat == state.dealer:
        six = hand | 1 << state.upcard
        d = choose_discard(six, trump, state.upcard)
        hand = six & ~(1 << d)
        out["discard"] = EUCHRE_SPEC.name(d)
    trumps = [c for c in iter_bits(hand) if t.eff_suit[c] == trump]
    parts: list[dict[str, Any]] = []
    if trumps:
        parts.append({"what": f"{len(trumps)} trump{'s' if len(trumps) > 1 else ''}",
                      "cards": _names(trumps), "points": w["trump"] * len(trumps)})  # fmt: skip
    if t.right_bower in trumps:
        parts.append({"what": "right bower", "cards": EUCHRE_SPEC.name(t.right_bower),
                      "points": w["right_bower"]})  # fmt: skip
    if t.left_bower in trumps:
        parts.append({"what": "left bower", "cards": EUCHRE_SPEC.name(t.left_bower),
                      "points": w["left_bower"]})  # fmt: skip
    aces = [EUCHRE_SPEC.card(s, _ACE) for s in range(4) if s != trump]
    aces = [c for c in aces if hand >> c & 1]
    if aces:
        parts.append({"what": f"off-suit ace{'s' if len(aces) > 1 else ''}",
                      "cards": _names(aces), "points": w["off_ace"] * len(aces)})  # fmt: skip
    if len(trumps) >= 2:
        voids = [SUIT_NAMES[s] for s in range(4) if s != trump and not hand & t.suit_masks[s]]
        if voids:
            parts.append({"what": f"void{'s' if len(voids) > 1 else ''} in {', '.join(voids)}",
                          "cards": "", "points": w["void"] * len(voids)})  # fmt: skip
    if round1 and seat != state.dealer:
        bower = EUCHRE_SPEC.rank(state.upcard) == _JACK
        up = EUCHRE_SPEC.name(state.upcard)
        if (seat & 1) == (state.dealer & 1):
            pts = w["upcard_ours"] + (w["upcard_bower"] if bower else 0)
            what = f"upcard {up} goes to your partner"
        else:
            pts = w["upcard_theirs"] - (w["upcard_bower"] if bower else 0)
            what = f"upcard {up} goes to the other side"
        parts.append({"what": what, "cards": up, "points": pts})
    out["parts"] = parts
    out["total"] = sum(p["points"] for p in parts)
    assert out["total"] == bid_count(state, seat, trump)
    return out


def _odds(o: dict[str, Any], ours: bool) -> dict[str, str]:
    """Odds of one option in words: who makes it, and your side's chance to score."""
    out = {"win_in_words": odds_in_words(o["p_win"])}
    if ours:
        out["make_in_words"] = odds_in_words(o["p_make"])
    return out


def explain_bid(tracker: FourHandedTracker, analysis: dict[str, Any]) -> dict[str, Any]:
    """Reasons for a four-handed bid the player can learn from.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand, at the player's bid.
    analysis : dict
        :func:`~cardsim.analysis.four_handed.advice.advise` output for that bid.

    Returns
    -------
    dict
        ``round`` (1 or 2), ``role`` (dealer, dealer's partner, opponent of the dealer),
        ``upcard``, ``counts`` (the point count of each suit the player may name, part by
        part, highest first; in round 1 only the upcard's suit), ``lines`` (the count's
        thresholds), ``count_says`` (what the point-count rule would bid),
        ``analysis_says`` (the recommended bid, ``analysis["best"]``), ``agree``,
        ``stuck`` (the dealer must name a suit), ``odds`` (per the recommended bid and
        the runner-up, in words), ``alone`` (when going alone is an option: its value
        against the same bid with a partner), ``rule``, ``scoring`` and, when the CFR
        bidder recommends the bid, ``cfr``: ``pick``, ``percent`` (how often it makes
        each bid), ``call_percent``, ``mixed``, ``from_count`` (a rare hand type: the
        point count decided), ``figures_prefer`` (the option with the most expected
        points in the sampled worlds) and ``round2_caveat`` (a round-2 bid before the
        stuck dealer, where it calls very freely).
    """
    s = tracker.state
    seat = tracker.seat
    game = tracker.game
    legal = game.legal_actions(s)
    if s.phase == Phase.BID_R1:
        suits = [EUCHRE_SPEC.suit(s.upcard)]
    else:
        suits = sorted({a - CALL_BASE for a in legal if CALL_BASE <= a < CALL_ALONE_BASE})
    counts = sorted((count_parts(s, seat, x) for x in suits), key=lambda c: -c["total"])
    says = bid_name(_BOT.bid(game, s))
    best = analysis["best"]
    opts = analysis["options"]
    ranked = analysis["ranked"]
    odds = {}
    for name in [best, *(n for n in ranked if n != best)][:2]:
        odds[name] = _odds(opts[name], name != "pass")
    out: dict[str, Any] = {
        "round": 1 if s.phase == Phase.BID_R1 else 2,
        "role": _role(s, seat),
        "upcard": EUCHRE_SPEC.name(s.upcard),
        "counts": counts,
        "lines": {
            "order_up": ORDER_THRESHOLD,
            "call": CALL_THRESHOLD,
            "alone": ALONE_THRESHOLD,
            "alone_needs": "the right bower",
        },
        "count_says": says,
        "analysis_says": best,
        "agree": says == best,
        "stuck": s.phase == Phase.BID_R2 and "pass" not in opts,
        "odds": odds,
        "rule": COUNT_RULE,
        "scoring": _SCORING,
    }
    cfr = analysis.get("cfr")
    if cfr is not None:
        out["cfr"] = {
            "pick": cfr["pick"],
            "percent": {n: round(100 * p) for n, p in cfr["probs"].items()},
            "call_percent": round(100 * cfr["call_probability"]),
            "mixed": cfr["mixed"],
            "from_count": cfr["fallback"],
            "figures_prefer": analysis["best_ev"],
            "round2_caveat": out["round"] == 2 and not out["stuck"],
        }
    lone = [n for n in opts if n.endswith(" alone")]
    if lone:
        top = max(lone, key=lambda n: opts[n]["ev"])
        partnered = top.removesuffix(" alone")
        if partnered in opts:
            out["alone"] = {
                "option": top,
                "ev": opts[top]["ev"],
                "with_partner": partnered,
                "ev_with_partner": opts[partnered]["ev"],
                "march_alone_in_words": odds_in_words(opts[top]["p_march"]),
            }
    return out


def _discard_reason(hand: int, trump: int, card: int) -> str:
    t = trump_tables(trump)
    if t.eff_suit[card] == trump:
        return "every card is trump, so throw the lowest trump"
    suit = SUIT_NAMES[t.eff_suit[card]]
    if popcount(hand & t.suit_masks[t.eff_suit[card]]) == 1 and EUCHRE_SPEC.rank(card) != _ACE:
        return (
            f"it is your only {suit[:-1]}: throwing it leaves you void in {suit}, "
            "so you can trump them"
        )
    if EUCHRE_SPEC.rank(card) != _ACE:
        return "it is your lowest off-suit card that is not an ace"
    return "only aces are left off-suit: throw the lowest"


def explain_discard(tracker: FourHandedTracker, analysis: dict[str, Any]) -> dict[str, Any]:
    """Reasons for the dealer's discard.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand, at the player's discard (they are the dealer and picked up).
    analysis : dict
        :func:`~cardsim.analysis.four_handed.advice.advise` output for the discard.

    Returns
    -------
    dict
        ``rule_says`` (the bots' discard), ``rule_reason``, ``rule_text``,
        ``analysis_says``, ``agree``, ``trump`` and ``odds`` of the best discard in words.
    """
    s = tracker.state
    hand = s.hands[tracker.seat]
    pick = choose_discard(hand, s.trump, s.upcard)
    best = analysis["best"]
    o = analysis["options"][best]
    ours = (s.maker & 1) == (tracker.seat & 1)
    return {
        "rule_says": EUCHRE_SPEC.name(pick),
        "rule_reason": _discard_reason(hand & ~(1 << s.upcard), s.trump, pick),
        "rule_text": "Throw a lone off-suit card that is not an ace (it makes a void), else "
        "the lowest off-suit card that is not an ace, else the lowest off-suit card; a "
        "trump only when you hold nothing else. You keep the upcard.",
        "analysis_says": best,
        "agree": EUCHRE_SPEC.name(pick) == best,
        "trump": SUIT_NAMES[s.trump],
        "odds": _odds(o, ours),
    }


def _play_rule(state: FourHandedState, card: int) -> tuple[str, str]:
    """Which branch of :func:`heuristic_play` chose ``card``: (rule, plain words)."""
    t = trump_tables(state.trump)
    p = state.to_act
    trump_card = t.eff_suit[card] == state.trump
    if not state.trick:
        if trump_card and (p & 1) == state.maker_side:
            return ("lead_trump", "your side made trump: lead your best trump to pull theirs")
        if EUCHRE_SPEC.rank(card) == _ACE and not trump_card:
            return ("lead_ace", "lead an off-suit ace: it wins unless someone is void and trumps")
        return ("lead_low", "with no ace to lead, lead your lowest off-suit card")
    seats = trick_seats(state.leader, state.out)
    best = 0
    for i in range(1, len(state.trick)):
        if t.beats(state.trick[best], state.trick[i]):
            best = i
    if (seats[best] & 1) == (p & 1):
        return ("partner_winning", "your partner is winning the trick: play your lowest card")
    if t.beats(state.trick[best], card):
        return ("win_cheaply", "take the trick with the cheapest card that wins it")
    return ("throw_low", "you cannot win the trick: play your lowest card")


def explain_play(tracker: FourHandedTracker, analysis: dict[str, Any]) -> dict[str, Any]:
    """Reasons for a card the player is about to play.

    Parameters
    ----------
    tracker : FourHandedTracker
        The hand, at the player's turn to play.
    analysis : dict
        :func:`~cardsim.analysis.four_handed.advice.advise` output for the play.

    Returns
    -------
    dict
        ``rule_says`` (the bots' partner-aware card), ``rule`` (its branch) and
        ``rule_text``, ``analysis_says``, ``agree``, ``trick`` (cards so far, with who
        played them, and who is winning), ``partner_winning``, ``tricks`` (``us``,
        ``them``, ``need``: what the makers need), ``your_side_made_trump`` and ``odds``
        of the best card in words.
    """
    s = tracker.state
    pick = heuristic_play(s)
    rule, words = _play_rule(s, pick)
    best = analysis["best"]
    t = trump_tables(s.trump)
    seats = trick_seats(s.leader, s.out)
    trick = [{"who": tracker.rel(q), "card": EUCHRE_SPEC.name(c)}
             for q, c in zip(seats, s.trick, strict=False)]  # fmt: skip
    winning = None
    if s.trick:
        b = 0
        for i in range(1, len(s.trick)):
            if t.beats(s.trick[b], s.trick[i]):
                b = i
        winning = tracker.rel(seats[b])
    us = tracker.seat & 1
    ours = s.maker_side == us
    o = analysis["options"][best]
    return {
        "rule_says": EUCHRE_SPEC.name(pick),
        "rule": rule,
        "rule_text": words,
        "analysis_says": best,
        "agree": EUCHRE_SPEC.name(pick) == best,
        "trump": SUIT_NAMES[s.trump],
        "trick": trick,
        "winning_now": winning,
        "partner_winning": winning == "partner",
        "tricks": {
            "us": s.tricks_won[us],
            "them": s.tricks_won[1 - us],
            "need": tracker.game.config.tricks_to_make,
        },
        "your_side_made_trump": ours,
        "odds": _odds(o, ours),
    }
