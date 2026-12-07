# Plan: card-play strategy for two-handed euchre

Bidding has been studied in depth (see [findings/bid_10k_w200.md](findings/bid_10k_w200.md)).
Card play has not, and that is the advice players use most: which card to play, when to
play from a stack, when to lead trump, what the opponent can still hold. Today the coach
can analyse the move in front of the player (`get_advice`), but for general play
questions it has only the model's own knowledge, which is about the four-handed game.

> **Status (2026-12-05):** phases 1–3 are done; results in
> [findings/play_rules.md](findings/play_rules.md) and the player guide
> [play_guide.md](play_guide.md). The coach tools of phase 4 are still open.

This page is the plan. It is agreed with the owner (2026-12-04):

- **Questions:** all four below.
- **Budget:** a pilot of about an hour of compute first; more only after looking at it.
- **Deliverables:** a findings page, a player guide, a coach tool and a rule-based bot.
- **Branch:** `feature/play-strategy`, stacked on `feature/playout-rules` (it needs
  `PIMCAgent`); continued on `feature/play-rules` from `develop`.

## The questions

1. **Face-up versus hand.** When to play a face-up card (and turn up the face-down card
   under it) and when to play from hand; which of several low cards to throw.
2. **Trump versus high off-suit cards.** When to lead trump, as caller and as defender;
   when to cash an off-suit ace first; when to trump in versus discard.
3. **Reading the opponent.** What their face-up cards, the cards played and the suits
   they have shown out of say about their hand; how many trumps can they still hold.
4. **Following and discards.** Win cheaply or duck; what to throw when void.

## Why play is harder to study than bidding

The bid studies label each option with a PIMC value: sample worlds consistent with what
the player sees, solve each double-dummy (DD), average. For card play the same labels
exist (`recommend_play`) but two biases are larger:

- **Strategy fusion.** In each world both players play as if they saw every card. Plays
  that only pay off with perfect knowledge (finesses, guessing which suit to keep) look
  better than they are, most of all early in the hand.
- **No value for information.** In a DD world every card is already known, so turning
  up a face-down card gives nobody information. Question 1 is largely about information
  (the flip shows both players a card, and the player learns their own face-down card),
  so PIMC labels cannot answer it. PIMC only sees the *availability* effect (the card
  underneath becomes playable).

So the plan uses PIMC labels to *propose* rules and **playouts** (whole hands played
from each player's own view, with no peeking) to *judge* them, as
`scripts/two_handed/playout_rules.py` does for the call/pass rules. A rule enters the guide only
with a measured gain (or no loss) in playouts, with a paired standard error.

## Pipeline

### Phase 0: pilot (code on this branch, run `play_2k_w100`)

`scripts/two_handed/play_study.py run` takes deals 0–1999 (dealt as in `cardsim study`), lets
`HeuristicAgent` bid on both seats, then plays each deal four times with that contract:
PIMC versus PIMC (`pp`), PIMC non-dealer versus heuristic dealer (`ph`), the reverse
(`hp`) and heuristic versus heuristic (`hh`). PIMC uses 100 worlds per decision.

- **Size of the prize:** `ph − hh` and `hh − hp` are what PIMC's play is worth over the
  heuristic's, per seat, paired on the deal. This says how much a better play guide can
  gain at most (PIMC is not perfect, so it is a guide, not a bound).
- **Decision log:** every PIMC decision with more than one legal card, with visible-card
  features from [`cardsim.analysis.two_handed.play_features`](../src/cardsim/analysis/two_handed/play_features.py)
  (`decisions.csv`) and every legal card's PIMC EV, mean tricks and features
  (`candidates.csv`). Decision features: trick number, caller or defender, leading or
  following, led suit and whether the player can follow, tricks won and still needed,
  trumps held (hand / face-up), boss trumps and off-suit bosses held, the opponent's
  face-up trumps, whether they showed out of trump, unseen cards and trumps, the
  uniform-model chance the opponent's hand holds trump, covered stacks left on each
  side, voids. Card features: source (`hand`, `covered` stack, `bare` stack), class
  (`trump_boss`, `trump`, `off_boss`, `off_low`), whether it wins the trick, how many
  outstanding cards beat it.
- **Calibration:** the log also stores the opponent's real trump count, to check the
  uniform-world odds against reality (they ignore what the bid says).
- `scripts/two_handed/play_study.py analyse RUN` prints the first tables: the prize, PIMC's lead
  choices by role and boss trumps held, card source by class, near-ties between
  sources, following, and the calibration table.

Cost: about 5 s per deal per core (three PIMC playouts; late-hand decisions enumerate up
to 2,000 worlds), so 2,000 deals take about 20–40 min on 10 cores.

### Phase 1: fit candidate rules from the log

One small model per decision type, each predicting PIMC's choice *class* from decision
features, kept to depth 2–3 so a player can remember it:

| Decision | Target | Example rule shape |
|---|---|---|
| Lead | trump / off-suit boss / off-suit low; which trump | "Caller with 2+ boss trumps: lead trump until the opponent can hold none" |
| Follow, can follow | win cheaply / duck | "Win with the cheapest card that wins unless …" |
| Follow, void in the led suit | trump in / discard | "Defender: trump an off-suit lead when …" |
| Discard | which class, which source | "Throw a low card from a covered stack before one from hand" |

Score each tree out of fold (5 folds by seed, as `study_common.folds`) on agreement
with PIMC and on **PIMC regret** (the EV PIMC gives up by following the rule). Regret is
a DD measure, so it only ranks candidates; it does not decide anything.

Source choice (question 1) is not fitted from PIMC labels. Phase 0 counts how often a
same-class card from another source is within 0.02 EV of PIMC's choice (PIMC cannot
tell them apart); phase 2 settles those cases by A/B playouts.

### Phase 2: judge rules in real play

- **`RulePlayAgent`** in `games/euchre/two_handed/agents.py`: an ordered list of readable rules
  (each a small function with a docstring that is the guide's wording), falling back to
  the heuristic's play. It bids like `HeuristicAgent` so the contract matches.
- **Playouts:** rule agent against `HeuristicAgent` (cheap: thousands of deals per
  minute) and against `PIMCAgent` (about 5 s per deal per core), on the same deals with
  seats swapped, paired differences with standard errors.
- **Ablation:** drop each rule in turn; the guide lists rules in order of measured gain
  and drops any rule that does not pay.
- **Source A/B:** tie-break variants (prefer covered stack, prefer bare stack, prefer
  hand; for leads, "lead from a covered stack to see the card under it") run both inside
  `RulePlayAgent` and inside `PIMCAgent` (as a tie-break among near-equal cards), so
  the information effect is measured with both a simple and a strong player.

### Phase 3: reading the opponent

- A **table a player can use**: the chance the opponent's hand holds trump given the
  number of unseen trumps and unseen cards (closed form,
  `play_features.opponent_trump_odds`), and how showing out changes it.
- **Calibration** from the phase-0 log: the uniform model against the real hands, split
  by whether the opponent called or was stuck. If callers hold more trumps than the
  model says, the guide gets a correction ("after they call, assume one more trump"),
  and that is a candidate improvement for PIMC itself (opponent modelling from bids is
  already on the remaining-work list).
- Which visible signals change PIMC's choice most (from the phase-1 trees), e.g. the
  opponent's face-up trumps and shown-out suits.

### Phase 4: deliverables

- `docs/findings/play_<run>.md`: methods, tables with n and SE, caveats first, commands.
- `docs/play_guide.md`: the player guide, each rule with its measured gain.
- **Coach** (`src/cardsim/assistant/`), read-only tools:
  - `play_guide`: the guide's rules that apply to the current position (matched with
    `decision_features` on the tracker's state), each with its measured gain; with no
    hand in progress, the whole guide. The system prompt tells the model to use it for
    general play questions instead of four-handed folklore.
  - `read_opponent`: for the live hand, the opponent's visible trumps, suits shown out
    of, unseen trumps and the chance their hand holds trump (with the calibration
    correction).
  - `lookup_study_stats` extended to play: e.g. "how often does PIMC lead trump as
    caller with two boss trumps", from the decision log.
  - Live tests (`pytest -m live`) for a strategy question and a reading question.
- **Bot:** `cardsim play-web --bot rules` (and `--bot pimc` once `feature/playout-rules`
  lands).

## Budget

| Step | Compute (10 cores) |
|---|---|
| Phase 0 pilot, 2,000 deals at 100 worlds | ~30 min |
| Phase 1 fits | minutes |
| Phase 2, rules vs heuristic, 20,000 deals | minutes |
| Phase 2, rules vs PIMC and source A/B, 2,000 deals per variant | ~15–30 min per variant |
| Optional: extend the log to 10,000 deals | ~2.5 h |

## Not in scope here

- Bid hindsight (`review_bid`, on `feature/review-bid`).
- Removing strategy fusion with ISMCTS or CFR (on the remaining-work list); playouts
  sidestep it for judging rules.
- Match-score-aware play.

## Pilot results (`play_2k_w100`, 2,000 deals, 73,786 logged decisions)

Reproduce: `uv run --with tabulate python scripts/two_handed/play_study.py analyse play_2k_w100`.
First reads, not yet findings. PIMC EVs carry strategy fusion; playout gains do not.

- **Card play is worth a lot.** PIMC's play beats the heuristic's by **+0.64 ± 0.02 net
  points per deal** (non-dealer seat +0.73 ± 0.03, dealer seat +0.56 ± 0.03; playouts,
  paired). For scale, the best bidding rule gains about +0.05. A play guide that keeps
  even part of this beats all the bidding work.
- **Leads.** The caller leads trump 24% of the time with no boss trump, 40% with one
  and 65% with two or more. Defenders rarely lead trump (6% with no boss trump) and
  lead an off-suit boss instead (58%). About 70% of leads come from a stack.
- **Source.** Low off-suit cards go most often from a covered stack (47%). In 13,022
  of 36,076 decisions a same-class card from another source is within 0.02 EV, so PIMC
  has no opinion there: the A/B playouts must settle it.
- **Following.** Void in an off-suit lead, PIMC trumps in 54% of the time.
- **Reading the opponent: callers hold more trump than the visible cards suggest.**
  When the opponent is the defender, the uniform odds are well calibrated. When the
  opponent called, the model says 42% for "holds trump" where the truth is 69%, and 66%
  where it is 89%; their hand holds about 0.3–0.5 more trumps than the model expects.
  So: assume a caller has one more trump in hand than the visible count says. The
  same bias affects PIMC itself (it ignores the bid), so fixing it is a candidate
  improvement to the bot too.

Next: phase 1 fits on this log, then phase 2 playouts (done: see the status note at the top).
