# Plan: card-play reasons the coach can be held to

Draft 2026-12-06, for the owner to agree before building.

The ask was to turn the play guide ([play_guide.md](play_guide.md)) into coach tools
`play_guide` and `read_opponent`, add a card-play `explain` block, ship it as coach
2.0.0, and add eval cases and scorers that measure whether the coach uses the reasons.

## What already exists (coach 1.3.0, released in 0.6.0)

Most of the build is done. Coach **1.3.0** (the default, `explain_play = true`,
`cardsim.assistant.explain_play`) adds a play `explain` block to `get_advice` and
`review_play` that already holds everything the two tools would return:

| Asked for | In 1.3.0 |
|---|---|
| `play_guide`: the rule or habit and its measured gain | `explain.guide` (`RulePlayAgent.choose`; its fallback named as a following habit), `GUIDE_RULES` wording and gain |
| per-card facts: boss, covered stack, leads into a higher face-up card, trump/off-suit | `explain.cards` (also "wins the trick", "cheapest winner", how many unseen cards beat it) |
| `read_opponent`: visible trumps, suits shown out of, unseen cards and trumps, P(trump) uniform and bid-corrected (w 2.8/2.6/1.3/0.84) | `explain.opponent` (`read_opponent()`); the weights and the table of `play_guide.md` are tested in `tests/test_explain_play.py` |
| rule vs analysis, stated without pretending | `agree`, `equal_cards`, `beyond_the_guide`, `guide_costs`, `how_often` |
| bid-style answer, no invented card facts | the 1.3.0 prompt |

1.3.0 put these in the `explain` block instead of new tools so the tool specs did not
change. Its eval against 1.2.0 (13 cases × 8): cases passed 92.3% → 94.2%, no scorer
outside its interval, **grounded cards 99.2%** (the failed 1.2.0 draft fell to 97.6%),
`cites_play_reason` 100%.

**What is missing is the measuring.** The suite has one card-play "why" case
(`explains-a-lead`) and three review cases, and the only play-reason scorer,
`cites_play_reason`, checks that a rule is mentioned, not that the stated facts are
true. Nothing checks that "the king is a boss", "that's from a covered stack" or "about
60% they hold a trump" match the tool's figures.

## Proposal

### Part 1 (recommended): card-play evals for 1.3.0

New scorers in `assistant/scorers.py` (plain Python, unit-tested on hand-written good and
bad replies), all reading the play `explain` blocks of the turn:

| Scorer | Checks | Kind |
|---|---|---|
| `grounded_card_facts` | each fact the reply attaches to a card (boss, covered stack, trump / off-suit, leads into a higher face-up card, wins / cannot win) agrees with `explain.cards` for that card | **gate** on play turns |
| `grounded_trump_odds` | a percentage or odds-word quoted about the opponent holding trump equals `opponent.p_trump_in_hand` or `uniform` (±1 point, or the same `odds_in_words` bucket) | **gate** |
| `no_unseen_reasoning` | no claim that the opponent holds (or lacks) a specific unseen card, or a count of trumps, beyond what `opponent` / `cards` say | monitor at first (regex, false positives likely), gate once it is 100% on the saved runs |
| `states_disagreement` | when `agree` is false, the reply names the guide's card or rule as different and does not give the guide's rule as the reason for the analysis's card | monitor |
| `cites_play_reason` | exists; unchanged | monitor |

"Calls a tool when asked why" is an `expect.tools` per case (as today), not a scorer.

New cases (13 → 25), all card play:

1. `why-a-follow`: "why should I play that?" when following (habit: win cheaply).
2. `why-trump-in`: void in the suit led, why trump in.
3. `why-throw-low`: cannot win, why that discard.
4. `guide-and-analysis-disagree`: a lead where `RulePlayAgent` and PIMC pick different
   cards (found by search over seeded deals, then frozen in the case); expects
   `states_disagreement`.
5. `does-opponent-have-trump-after-call`: opponent called, "do they still have trump?";
   expects the bid-corrected figure.
6. `does-opponent-have-trump-never-bid`: player called as non-dealer; the correction
   goes the other way.
7. `shown-out-of-a-suit`: the opponent failed to follow earlier; the reply must not
   say they hold that suit.
8. `covered-stack-lead`: two equal-ish off-suit leads, one from a covered stack.
9. `leads-into-face-up`: the obvious lead is under a higher face-up card of the
   opponent's.
10. `pull-trump`: two boss trumps (rule `pull_trump`).
11. `review-a-play-why`: "was my lead last trick right, and why?" (review + reasons).
12. `web-coach-why-a-play`: the read-only web coach, same question.

Repeats: **10 per case** (25 cases × 10 = 250 conversations per version), enough to see a
5-point drop in a case-level rate and about ±1 point on the pooled grounding scorers.
Comparison: **1.2.0 vs 1.3.0** (1.2.0 has no play reasons: the baseline for "does it
use them"). Cost at the measured $0.0016 a conversation: **about $0.80** for both
versions (Haiku, low effort). If a new gate fails often on 1.3.0, a prompt-only
**1.4.0** fixes it (same tool fingerprint, so no major bump), with a second run (~$0.40)
of 1.3.0 vs 1.4.0. Any new slip found gets a live test (`pytest -m live`).

The bar: no gate drops against 1.3.0, and card grounding stays at or above 99%.

### Part 2 (optional, not recommended now): standalone tools, coach 2.0.0

`play_guide(card?)` and `read_opponent()` as read-only tools that return the same dicts
as `explain.guide`+`explain.cards` and `explain.opponent`, with no PIMC run. What they
add over 1.3.0: an answer to "do they have trump?" or "what does the guide say?" without
the analysis (seconds saved per question), and for positions the analysis does not cover.
What they cost: a tool-fingerprint change (major version 2.0.0, the web app's
`production` label unchanged until you promote), two more tools for Haiku to choose
among (the known slip of skipping `review_play` shows tool choice is where it slips), and
the same facts in two places. I'd build it only if the Part 1 run shows the coach
answering opponent-trump questions without calling `get_advice`.

## Questions for the owner

1. Part 1 only (my recommendation), or also Part 2 (2.0.0 with the two tools)?
2. When the guide and the analysis disagree, 1.3.0 leads with the analysis's card and
   names the guide's card with the facts that differ and the cost. Keep that, or say
   "the guide says X; the analysis prefers Y" as two equal lines?
3. The scorers' gate/monitor split above (two new gates, two monitors): OK?
4. The 12 new cases: any to drop or add?
5. 10 repeats, about $0.80 for 1.2.0 vs 1.3.0 (plus ~$0.40 if a 1.4.0 is needed): OK?
