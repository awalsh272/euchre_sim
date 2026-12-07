# Plan: explanations a player can learn from

The coach answers "what should I do?" by repeating the analysis: expected points (EV)
and the chance of making the bid. That tells the player *what* the solver prefers but
not *why*, so it builds no intuition. This plan gives the coach reasons a player can
reuse at the table, computed by the tools so the model never has to invent them.

Agreed with the owner 2026-12-05:

- **Numbers stay**, as one trailing line after the reason.
- **Bidding first** (the point count already exists), then card play.
- **Scenario contrast (phase 3) waits** until phases 1–2 are judged.

## Why the coach only repeats EV

The 1.x prompt tells it to "report the best option with its expected points and
p_make, and the runner-up", and `get_advice` returns nothing else. The human-sized rules
the project has measured never reach it:

- bidding: the point count (3 per visible trump, +2 right bower, +2 per void, −2 per
  opponent face-up trump; call at 11) and the 2-in-3 break-even, from
  [findings/bid_10k_w200.md](findings/bid_10k_w200.md); the suit-value table of the same
  page (off-suit aces, the left bower and low trumps, which the count leaves out);
- play: the lead rules, following habits and opponent reading of
  [play_guide.md](play_guide.md).

## Phase 1: the shape of an answer (prompt)

A new coach version answers in this order:

1. the move, in bold;
2. **why**, as a rule the player can reuse: for a bid, the suit's point count, part by
   part, against 11;
3. **what can go wrong**, in words: "you make this about 3 times in 4; a call made 2
   times in 3 breaks even"; for a pass, how often the stuck dealer is euchred;
4. one line of figures (EV of the best option and the runner-up, p_make).

Reasons come only from tool results. A close call says "either is fine" and gives the
habit to use. A look back says what the mistake cost in words ("about a point every
N hands").

## Phase 2: reasons computed by the tools (`explain`)

`get_advice` and `review_bid` add an `explain` block to a bid analysis when the coach
version asks for it (`explain = true` in its config, so older versions see the same
tool results as before and stay comparable):

- `rule` and `threshold`: the point count in one sentence;
- `suits`: each suit's count with its parts (which trumps, the right bower, which voids,
  which opponent face-up trumps), and the facts the count leaves out (off-suit aces, the
  left bower, only low trumps, opponent face-up bowers);
- `count_says` (what the count does: call which suit, or pass), `analysis_says`,
  `agree`;
- when they disagree, `beyond_the_count`: the left-out facts that push the other way,
  biggest first, sized with the suit-value table;
- `odds` in words for the best call, the break-even, and for a pass the stuck dealer's
  euchre chance;
- for a review, `cost_in_words`.

Card play comes next, from the play guide: the rule that applies to each candidate
card (`RulePlayAgent.choose` names it), card facts (boss, covered stack, leads into a
higher face-up card) and the opponent-reading figures. This takes in the planned
`play_guide` and `read_opponent` tools as building blocks.

## Phase 3: what has to go right (later)

The solver already solves ~200 sampled deals per decision and averages them away. Keep
each deal's result (opt-in), tag it with a few facts about the hidden cards (where the
bowers are, how many trumps the opponent's hand holds, whether it can follow a suit),
and report the fact that best separates the deals where the best option beats the
runner-up: "leading the AH only loses when the opponent's hand has no hearts but a
trump, about 1 deal in 5". Only facts about where cards lie, since each sampled deal is
played as if every card were visible.

## Phase 4: checking it

- Unit tests for the `explain` block.
- Scorers: `cites_reason` (a reply after a bid analysis with `explain` cites the count)
  and `grounded_count` (a count the reply states is one the tool gave). Monitors, not
  gates.
- `scripts/coach_eval.py --coach 1.1.0 --coach 1.2.0`: no gate scorer may drop.
- The owner reads old and new answers side by side; "intuitive" is the owner's call.

## Status (2026-12-05)

Phases 1, 2 and 4 are done for bids on `feature/coach-explanations`: coach **1.2.0**
(`explain = true`, `cardsim.assistant.two_handed.explain`). Card play keeps the 1.1.0 answer for
now.

What the eval runs taught:

- **Reasons the tools do not give get invented.** A first 1.2.0 prompt asked for a
  "why" on card play too, where there is no `explain` block yet. The coach then made up
  reasons about unseen cards ("the queen still beats their JC", which is the left bower
  and a trump; "only the AC can beat it") and once a figure that was in no tool result.
  Card grounding fell from 99.2% to 97.6% (−1.6 ± 1.1). The released prompt gives
  the teaching structure to bids only and tells the coach not to reason about unseen
  cards; card play waits for its tool-given reasons (the play guide's rules, the
  opponent-reading figures).
- **A tie needs saying.** With two suits on the same count the coach invented a
  tie-break; `explain.count_tie` now states how the tie is broken.
- Bid answers state only counts the tools gave (`grounded_count` 100%) and cite the
  count almost always (`cites_reason` about 97%).

## Status (card play, 2026-12-05)

Phase 2 for card play is done on `feature/coach-play-explain`: coach **1.3.0**
(`explain_play = true`, `cardsim.assistant.two_handed.explain_play`). It takes in the planned
`play_guide` and `read_opponent` tools as parts of the play `explain` block rather than
as new tools, so the tool specs (and 1.2.0) are unchanged.

- `guide`: the rule or following habit that applies and its card (`RulePlayAgent`
  names lead rules; its fallback is named as the habit it follows: win cheaply, trump
  in, throw your lowest, or only trumps to lead), its wording and measured gain.
- `cards`: facts about each legal card from visible cards only (trump or off-suit,
  boss or how many unplayed cards beat it and which of those the opponent shows,
  source, leads into a higher face-up card, wins the trick / cheapest winner).
- `agree`, with equal cards (nothing unseen ranks between them) counting as agreeing;
  otherwise `beyond_the_guide` (the facts that differ), `guide_costs` (in words, and
  whether within the margin of error) and `how_often` (how often the analysis and the
  guide differ in the study).
- `opponent`: the chance their hand holds a trump, corrected for their bid
  (findings, section e), the plain-odds figure, and the habit in words.
- `tricks` each side needs and `odds` in words; for a review, `cost_in_words`,
  `your_card_was_guide` and `your_card_vs_best`.

The prompt keeps the rule from 1.2.0's eval runs: no reasons about where unseen cards
lie; facts only from `explain`. Phase 3 is next in the plan; the ranked list of further
explanation work is in [STATUS.md](STATUS.md), "More explanation work".
