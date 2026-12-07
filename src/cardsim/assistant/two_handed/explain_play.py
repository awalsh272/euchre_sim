"""Reasons a player can learn from, for the coach's card-play advice.

The play analysis says *which* card is best (expected points over sampled deals). This
module adds *why*, from the measured card-play guide (``docs/play_guide.md``):

- the guide's rule or habit that applies to this decision and the card it picks
  (:class:`~cardsim.games.euchre.two_handed.agents.RulePlayAgent` names the rule), with what the
  rule was measured to gain;
- facts about each legal card, all from visible cards: trump or not, whether it is a
  boss, which stack it comes from, whether it leads into a higher face-up card of the
  opponent's, whether it wins the trick;
- the opponent reading: the chance the opponent's hand holds a trump, corrected for how
  they bid (``docs/findings/play_rules.md``, section e);
- where the guide and the analysis differ, how the two cards differ and what following
  the guide costs here, in words.

Nothing here looks at a card the player cannot see, so the coach can quote it without
claiming where hidden cards lie. :func:`explain_play` is added to a play analysis by
:func:`cardsim.assistant.two_handed.tools.get_advice` and ``review_play`` when the coach version has
``explain_play = true``.
"""

from __future__ import annotations

from typing import Any

from cardsim.analysis.two_handed.play_features import (
    TRUMP_WEIGHTS,
    card_source,
    opponent_bid,
    opponent_trump_odds,
    weighted_trump_odds,
)
from cardsim.assistant.two_handed.explain import cost_in_words, odds_in_words
from cardsim.core.cards import iter_bits
from cardsim.games.euchre.rules import EUCHRE_SPEC, SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.agents import PlayView, RulePlayAgent
from cardsim.games.euchre.two_handed.game import TwoHandedState
from cardsim.games.euchre.two_handed.tracker import TableTracker, parse_card

__all__ = [
    "GUIDE_RULES",
    "card_facts",
    "contrast_cards",
    "equal_cards",
    "explain_play",
    "guide_pick",
    "read_opponent",
]

GUIDE_RULES: dict[str, dict[str, str]] = {
    "pull_trump": {
        "rule": "Lead trump when you hold two boss trumps (trumps nothing you cannot see "
        "beats), while the opponent's hand may still hold a trump. Lead the highest.",
        "measured": "+0.008 points a deal on its own; it pays as an exception to leading off-suit",
    },
    "caller_leads_trump": {
        "rule": "As caller, lead trump when you hold the highest trump left and at least one "
        "more trump. Lead the highest.",
        "measured": "+0.024 points a deal; it pays as an exception to leading off-suit",
    },
    "lead_off_suit": {
        "rule": "Otherwise lead off-suit and keep your trumps: first a suit where the "
        "opponent shows no higher face-up card, then a card from a covered stack, then "
        "the lowest. Your off-suit bosses can wait.",
        "measured": "not leading into a higher face-up card is worth +0.25 points a deal, "
        "a covered stack first +0.02; the three lead rules together +0.35 a deal over the "
        "simple bot's play",
    },
    "lead_trumps_only": {
        "rule": "Only trumps to lead: lead your top trump if it is a boss, else your lowest.",
        "measured": "no choice of suit to make",
    },
    "follow_win_cheaply": {
        "rule": "Follow suit and win as cheaply as you can.",
        "measured": "the analysis agrees 97% of the time when you can win",
    },
    "trump_in": {
        "rule": "Out of the suit led: trump in with your cheapest winning trump.",
        "measured": "holding a lone trump back, or throwing off to make a void, both "
        "measured worse",
    },
    "throw_lowest": {
        "rule": "You cannot win the trick: throw your lowest card, keeping trumps and bosses.",
        "measured": "every other throw-away habit tried measured worse",
    },
}
"""dict: The play guide's rules and following habits, by name: ``rule`` (its wording for
the player) and ``measured`` (what it was measured to gain, from
``docs/findings/play_rules.md``)."""

_LEAD_AGREEMENT = (
    "The guide is a habit, not a solution: in the study the analysis led a different card "
    "from the guide's in about half of all leads, and the guide still keeps about half of "
    "the analysis's edge over the simple bot."
)
_FOLLOW_AGREEMENT = (
    "The following habits match the analysis in most hands (97% when you can win the "
    "trick); a difference here is the exception."
)
_SOURCE_WORDS = {
    "hand": "from your hand",
    "covered": "from a covered stack: playing it turns up the card under it",
    "bare": "from a stack with nothing left under it",
}


def _name(card: int) -> str:
    return EUCHRE_SPEC.name(card)


def _view(state: TwoHandedState, legal: list[int]) -> PlayView:
    return PlayView(state, state.to_act, tuple(legal))


def guide_pick(state: TwoHandedState, legal: list[int]) -> tuple[int, str]:
    """Return the guide's card and the name of the rule or habit that picks it.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state, the player to act.
    legal : list of int
        Legal cards.

    Returns
    -------
    tuple of (int, str)
        The card :class:`RulePlayAgent` plays and a key of :data:`GUIDE_RULES`: a lead
        rule, or for its fallback, the following habit (or ``"lead_trumps_only"``).
    """
    card, rule = RulePlayAgent().choose(state, legal)
    if rule != "fallback":
        return card, rule
    v = _view(state, legal)
    if v.lead is None:
        return card, "lead_trumps_only"
    t = v.tables
    if not t.beats(v.lead, card):
        return card, "throw_lowest"
    if v.is_trump(card) and not v.is_trump(v.lead):
        return card, "trump_in"
    return card, "follow_win_cheaply"


def card_facts(state: TwoHandedState, legal: list[int]) -> dict[str, list[str]]:
    """Return visible facts about each legal card, in words.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state, the player to act.
    legal : list of int
        Legal cards.

    Returns
    -------
    dict
        Card name -> facts: trump or which off-suit, boss or how many unplayed cards of
        its suit you cannot play beat it (and which of those the opponent shows face
        up), its source, and for a lead whether the opponent shows a higher face-up
        card of its suit, for a follow whether it wins the trick (and is your cheapest
        winner).
    """
    v = _view(state, legal)
    t, me, opp = v.tables, v.player, 1 - v.player
    winners = [c for c in legal if v.lead is not None and t.beats(v.lead, c)]
    cheapest = v.lowest(winners) if winners else None
    out: dict[str, list[str]] = {}
    for c in legal:
        suit = t.eff_suit[c]
        facts = ["trump" if suit == t.trump else f"off-suit ({SUIT_NAMES[suit]})"]
        others = t.suit_masks[suit] & ~state.played & ~state.available(me)
        higher = [x for x in iter_bits(others) if t.strength[x] > t.strength[c]]
        if not higher:
            facts.append("a boss: no card left outside your own beats it")
        else:
            shown = [x for x in higher if state.up_mask(opp) >> x & 1]
            n = len(higher)
            line = ("1 unplayed card of its suit beats it" if n == 1
                    else f"{n} unplayed cards of its suit beat it")  # fmt: skip
            if shown:
                line += f" ({' '.join(_name(x) for x in shown)} face up on the opponent's side"
                line += ")" if len(shown) == n else ", the rest unseen)"
            else:
                line += " (all unseen: you cannot tell which or where)"
            facts.append(line)
        facts.append(_SOURCE_WORDS[card_source(state, me, c)])
        if v.lead is None:
            if v.opp_shows_higher(c):
                facts.append("leads into a higher face-up card of the opponent's")
        elif c in winners:
            facts.append(
                "wins the trick"
                + (", your cheapest winner" if c == cheapest else "")
                + (" (trumps in)" if suit == t.trump and not v.is_trump(v.lead) else "")
            )
        else:
            facts.append("cannot win the trick")
        out[_name(c)] = facts
    return out


def read_opponent(state: TwoHandedState, player: int) -> dict[str, Any]:
    """Return what the visible cards and the bid say about the opponent's hand.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state.
    player : int
        Observing seat.

    Returns
    -------
    dict
        ``their_bid`` (see :func:`~cardsim.analysis.two_handed.play_features.opponent_bid`),
        ``cards_in_hand``, ``could_hold`` (unseen cards their hand could hold: every card
        you cannot see, face-down cards included, minus suits they showed out of),
        ``unseen_trumps`` among those, ``shown_out_of`` (suits they failed to follow),
        ``face_up_trumps`` (on their side), ``p_trump_in_hand`` (at least one trump,
        corrected for the bid), ``in_words``, ``expected_trumps``, ``uniform`` (the same
        chance if the bid told you nothing) and ``habit`` (the player's version of the
        correction).
    """
    t = trump_tables(state.trump)
    opp = 1 - player
    u = opponent_trump_odds(state, player)
    bid = opponent_bid(state, player)
    p, exp = weighted_trump_odds(
        u["opp_hand"], u["opp_allowed"], u["opp_allowed_trumps"], TRUMP_WEIGHTS[bid]
    )
    habit = {
        "called": "after they call, assume one more unseen trump in their hand than the "
        "plain odds give",
        "stuck": "they were stuck with the call, but still hold about one more trump than "
        "the plain odds give",
        "passed": "they passed: read the plain odds as slightly low",
        "never bid": "they never bid: read the plain odds as slightly high",
    }[bid]
    return {
        "their_bid": bid,
        "cards_in_hand": u["opp_hand"],
        "could_hold": u["opp_allowed"],
        "unseen_trumps": u["opp_allowed_trumps"],
        "shown_out_of": [SUIT_NAMES[s] for s in range(4) if state.shown_out[opp] >> s & 1],
        "face_up_trumps": [_name(c) for c in iter_bits(state.up_mask(opp) & t.trump_mask)],
        "p_trump_in_hand": round(p, 3),
        "in_words": odds_in_words(p) if u["opp_allowed_trumps"] and u["opp_hand"] else "never",
        "expected_trumps": round(exp, 2),
        "uniform": round(u["p_opp_trump"], 3),
        "habit": habit,
    }


def equal_cards(state: TwoHandedState, a: int, b: int) -> bool:
    """Whether two of the player's cards do the same job.

    True when both are of one effective suit and every card ranked between them is the
    player's own or already played, so whichever is played, the other is then as good.

    Parameters
    ----------
    state : TwoHandedState
        Play-phase state, the player to act.
    a, b : int
        Two cards the player can play.

    Returns
    -------
    bool
        Whether they are equal.
    """
    t = trump_tables(state.trump)
    if t.eff_suit[a] != t.eff_suit[b]:
        return False
    lo, hi = sorted((t.strength[a], t.strength[b]))
    others = t.suit_masks[t.eff_suit[a]] & ~state.played & ~state.available(state.to_act)
    return not any(lo < t.strength[c] < hi for c in iter_bits(others))


def contrast_cards(facts: dict[str, list[str]], a: str, b: str) -> list[str]:
    """Return how card ``a`` differs from card ``b``, fact by fact.

    Parameters
    ----------
    facts : dict
        :func:`card_facts` of the decision.
    a, b : str
        Two card names in ``facts``.

    Returns
    -------
    list of str
        ``"<card>: <fact>"`` for each fact one card has and the other lacks, ``a``'s
        first.
    """
    fa, fb = set(facts[a]), set(facts[b])
    return [f"{a}: {f}" for f in facts[a] if f not in fb] + [
        f"{b}: {f}" for f in facts[b] if f not in fa
    ]


def explain_play(tracker: TableTracker, analysis: dict[str, Any]) -> dict[str, Any]:
    """Return plain-words reasons for a play analysis.

    Parameters
    ----------
    tracker : TableTracker
        The hand as it stood at the play (the player is to play).
    analysis : dict
        The play analysis of :func:`cardsim.analysis.two_handed.advice.advise` for that position.

    Returns
    -------
    dict
        ``you_lead``; ``tricks`` (who called, tricks won, what each side still needs);
        ``guide`` (``says``: the guide's card, ``rule``, ``rule_text``, ``measured``);
        ``analysis_says``; ``agree`` (also true when the two cards are equal, see
        :func:`equal_cards`, and then ``equal_cards`` says so); ``cards``
        (:func:`card_facts`, best first by the analysis); ``opponent``
        (:func:`read_opponent`); when the guide and the analysis differ,
        ``beyond_the_guide`` (how the two cards differ), ``guide_costs`` (the expected
        points the guide's card gives up, in words) and ``how_often`` (how often the two
        differ in the study); and ``odds`` (the caller's chance of making it after the
        best card, in words).
    """
    s = tracker.state
    me = tracker.seat
    opts = analysis["options"]
    legal = [parse_card(n) for n in opts]
    card, rule = guide_pick(s, legal)
    says = _name(card)
    best = analysis["best"]
    facts = card_facts(s, legal)
    you_lead = not s.trick
    won = s.tricks_won
    caller_is_you = s.caller == me
    cfg = tracker.game.config
    to_make = max(0, cfg.tricks_to_make - won[s.caller])
    to_euchre = max(0, cfg.total_tricks - cfg.tricks_to_make + 1 - won[1 - s.caller])
    out: dict[str, Any] = {
        "you_lead": you_lead,
        "tricks": {
            "caller": "you" if caller_is_you else "the opponent",
            "you_have": won[me],
            "opponent_has": won[1 - me],
            "caller_needs": to_make,
            "defender_needs": to_euchre,
        },
        "guide": {
            "says": says,
            "rule": rule,
            "rule_text": GUIDE_RULES[rule]["rule"],
            "measured": GUIDE_RULES[rule]["measured"],
        },
        "analysis_says": best,
        "agree": says == best or equal_cards(s, card, parse_card(best)),
        "cards": {n: facts[n] for n in analysis["ranked"]},
        "opponent": read_opponent(s, me),
    }
    if says != best and out["agree"]:
        out["equal_cards"] = (
            f"{says} and {best} are equal: no card you cannot see ranks between them, so "
            "either does the same job"
        )
    elif says != best:
        gap = opts[best]["ev"] - opts[says]["ev"]
        noise = gap < 2 * opts[best]["ev_se"]
        out["beyond_the_guide"] = contrast_cards(facts, best, says)
        out["guide_costs"] = f"{cost_in_words(gap)}" + (
            ", within the analysis's margin of error" if noise else ""
        )
        out["how_often"] = _LEAD_AGREEMENT if you_lead else _FOLLOW_AGREEMENT
    o = opts[best]
    who = "you" if caller_is_you else "the opponent"
    out["odds"] = {
        "card": best,
        "caller": who,
        "p_make": o["p_make"],
        "make_in_words": odds_in_words(o["p_make"]),
        "meaning": f"after {best}, how often {who} (the caller) "
        f"still make{'s' if who != 'you' else ''} the bid",
    }
    return out
