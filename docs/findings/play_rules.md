# Card-play rules: `play_2k_w100`, `rules_vs_h_20k`, `rules_vs_pimc_2k_w100`

The card-play pilot ([plan](../play_strategy_plan.md), run `play_2k_w100`) put PIMC's
play +0.64 ± 0.02 points per deal ahead of `HeuristicAgent`'s, over ten times the best
bidding gain. This page turns that gap into rules a player can remember, and measures
how much of it they keep. Phases 1–3 of the plan; the player guide is
[play_guide.md](../play_guide.md).

**Method.**

1. **Propose** (phase 1). Every PIMC decision of the pilot (73,786 decisions, 2,000
   deals, 100 worlds each) is replayed to its exact state. Shallow trees predict PIMC's
   card *class* (boss trump, trump, off-suit boss, off-suit low; or trump in / discard;
   win / duck) from visible features, out of fold (5 folds by seed). Candidate rules
   and the card a rule picks within a class are scored by **PIMC regret**, the EV PIMC
   gives up by playing the rule's card instead of its own (double-dummy per world, so it
   only ranks candidates).
2. **Judge** (phase 2). `RulePlayAgent` plays whole hands from its own view against
   `HeuristicAgent` and against `PIMCAgent`, both seats, with the contract fixed by
   `HeuristicAgent`'s bid. Its net points are compared with the heuristic's on the same
   deal in the same seat (paired). Rules were designed on seeds 0–99,999; the tables
   below are from seeds 200,000–219,999, not used for any design choice (a first check
   on 100,000–119,999 led to dropping two rules, see section c).
3. **Read the opponent** (phase 3). The uniform odds that the opponent's hand holds
   trump (`play_features.opponent_trump_odds`) against the true hand, by what the
   opponent bid, on 20,000 self-play deals with today's bidder.

± is a standard error across deals; "either seat" is the mean of the non-dealer and
dealer seats' paired gains.

## Caveats (read first)

- **Rules were designed against the heuristic.** The candidates, their order and the
  card each picks were chosen by playouts against `HeuristicAgent` (and PIMC regret).
  The reported gains against the heuristic are out of sample (fresh seeds), but the
  opponent is the same; section b measures them against PIMC.
- **PIMC is a strong player, not an optimal one.** It plays from its own view but with
  strategy fusion inside each decision, and it ignores what the bid says about hidden
  cards (section e). "Gain against PIMC" is against that player.
- **PIMC regret is double-dummy.** It disagrees with playouts on some rules (section c):
  "as caller, lead trump with the top trump and one more" gains +0.024 in playouts but
  has no regret effect. Rules here are kept or dropped on playouts only.
- **The pilot was bid with the old strength rule** (`suit_strength ≥ 6`), so the
  phase-1 log, the against-PIMC deals and the pilot's calibration table use those
  contracts. The against-heuristic and calibration runs use today's count bidder.
- **The pilot logger gave both PIMC seats of a `pp` playout the same decision ids.**
  `play_study.py` now repairs them on read (`load_log`) and writes unique ids. Two pilot
  tables changed: same-class near-ties between sources are 13,022 of 36,076 decisions
  (was 11,683), and "wins the trick" when following is 54% void / 47% following an
  off-suit lead (was 33% / 28%). The headline +0.64 and the calibration table were not
  affected.
- **Run provenance.** The `play_rules.py` runs were made from the working tree on top of
  `ad37ed4` (manifests say `git_dirty = true`), with the rule code that was committed
  unchanged as `d4f1e08`.
- **One playout per deal and variant.** Per-deal values are noisy (±1–2 points); means
  over thousands of deals are not.

## a. Three lead rules gain +0.35 per deal over the heuristic

`RulePlayAgent()` with its default rules, in order (the first that applies picks the
card; otherwise it plays like the heuristic):

1. `pull_trump`: with two or more boss trumps, lead the highest trump while the
   opponent's hand may hold one.
2. `caller_leads_trump`: as caller, with the top trump and at least one more trump,
   lead the highest trump.
3. `lead_off_suit`: otherwise lead an off-suit card: first one the opponent shows no
   higher face-up card against, then from a covered stack, then the lowest.

Following is the heuristic's: win as cheaply as possible, else throw the lowest card;
void, trump in with the cheapest winning trump. Ties between equal cards go to a covered
stack, then a bare stack, then the hand.

`rules_vs_h_20k`, 20,000 deals (seeds 200,000–219,999), against `HeuristicAgent`:

| Variant | non-dealer seat | dealer seat | either seat | vs default |
|---|---|---|---|---|
| **default** (3 rules) | +0.418 ± 0.010 | +0.279 ± 0.010 | **+0.348 ± 0.005** | |
| no rules (heuristic play, source tie-break) | +0.007 ± 0.005 | +0.004 ± 0.004 | +0.006 ± 0.003 | −0.343 ± 0.006 |
| without `pull_trump` | +0.409 ± 0.010 | +0.272 ± 0.010 | +0.341 ± 0.005 | −0.008 ± 0.001 |
| without `caller_leads_trump` | +0.396 ± 0.010 | +0.252 ± 0.010 | +0.324 ± 0.005 | −0.024 ± 0.003 |
| without `lead_off_suit` | +0.007 ± 0.005 | +0.004 ± 0.004 | +0.006 ± 0.003 | −0.343 ± 0.006 |
| ties to a bare stack first | +0.389 ± 0.010 | +0.222 ± 0.010 | +0.306 ± 0.005 | −0.043 ± 0.004 |
| ties to the hand first | +0.397 ± 0.010 | +0.219 ± 0.010 | +0.308 ± 0.005 | −0.041 ± 0.005 |

- **The two trump rules only work as exceptions to `lead_off_suit`.** Alone they are
  what the heuristic already does (it leads its top trump whenever it holds it), so
  without `lead_off_suit` the agent is the heuristic. The heuristic's mistake is leading
  a lone top trump, or a top trump as defender.
- **Source matters by about 0.04 per deal:** prefer a covered stack between equal
  cards. Playing it turns up the card underneath, which then becomes playable, and you
  see it.

## b. Against PIMC the rules keep 54% of PIMC's gain

`rules_vs_pimc_2k_w100`: the 2,000 pilot deals (seeds 0–1,999, pilot contracts),
`RulePlayAgent` against `PIMCAgent` (100 worlds), seats both ways round. Paired with the
pilot's heuristic-against-PIMC playouts on the same deals (`hp`, `ph`). Wall time 1,000 s
on 10 cores (about 5 s per deal on one core).

| Player against PIMC | non-dealer seat | dealer seat | either seat | share of PIMC's gain |
|---|---|---|---|---|
| `RulePlayAgent` (3 rules), over the heuristic | +0.405 ± 0.027 | +0.289 ± 0.024 | **+0.347 ± 0.018** | 54% |
| `PIMCAgent`, over the heuristic (pilot) | +0.729 ± 0.033 | +0.560 ± 0.031 | +0.644 ± 0.017 | 100% |

- **The gain holds against a strong opponent:** +0.347 ± 0.018 against PIMC, +0.348 ±
  0.005 against the heuristic. The rules were not tuned against PIMC.
- For PIMC's own row, the seat-averaged gain against PIMC (`pp − hp`, `ph − pp`) and
  against the heuristic (`ph − hh`, `hh − hp`) are the same number, `(ph − hp) / 2`:
  the pilot's +0.64.
- **Not measured against PIMC:** the ablation and the source A/B. Their effects against
  the heuristic are 0.01–0.04 per deal; resolving those against PIMC needs about 10,000
  deals per variant (the paired SE here is 0.018 at 2,000 deals), about 1.3 h each.

## c. What was tried and dropped

Against the heuristic, paired with the default on the same deals:

| Tried | Effect (either seat) | Kept? |
|---|---|---|
| Lead low without avoiding the opponent's higher face-up cards | −0.245 ± 0.005 vs default | the avoidance is the core of `lead_off_suit` |
| Low lead ordered without the covered-stack preference | −0.024 ± 0.004 | kept the preference |
| Low lead from the shortest suit first | −0.017 ± 0.002 | no |
| Cash off-suit bosses before leading low | −0.023 ± 0.004 | no: low cards first |
| Cash off-suit bosses from face-up stacks first | +0.004 ± 0.003 | no (no gain; one rule fewer) |
| Trump in only with 2+ trumps, or 1 when the opponent shows no face-up trump | −0.015 ± 0.002 | no: always trump in |
| Discard from the shortest suit to make a void | −0.028 ± 0.002 | no: discard the lowest card |
| Discard the lowest card, keeping trumps and bosses (explicit rule) | −0.000 ± 0.001 | no (the fallback already does it) |

The first seven rows are from `rules_vs_h_20k` (held-out seeds); the last is from
`design_discard_20k` (seeds 0–19,999).

## d. Phase 1: what the trees and PIMC regret say

From the replayed pilot log (`scripts/two_handed/play_rules.py fit` and `regret`). Regret is EV per
decision that PIMC gives up (double-dummy); decisions within a deal are correlated, so
the ± understates the error.

| Decision | Policy | n | Class agrees | Card agrees | PIMC regret |
|---|---|---|---|---|---|
| lead | heuristic | 46,058 | | 30% | 0.129 |
| lead | PIMC's class, card picked as the rules do | 46,058 | 100% | | 0.072 |
| lead | tree depth 2 (out of fold) | 46,058 | 58% | 37% | 0.102 |
| lead | tree depth 3 (out of fold) | 46,058 | 62% | 38% | 0.096 |
| follow | heuristic | 13,982 | | 85% | 0.010 |
| follow | tree depth 2 (out of fold) | 13,982 | 62% | 78% | 0.049 |
| void in off-suit lead | heuristic (always trump in) | 8,576 | | 68% | 0.030 |
| void in off-suit lead | tree depth 2 (out of fold) | 8,576 | 88% | 68% | 0.030 |

- **Leads carry nearly all the regret** (0.129 per lead decision for the heuristic;
  following 0.010). The depth-2 lead tree is the shape of the rules: lead trump with two
  boss trumps, else an off-suit boss if you have one, else a low off-suit card.
- **Which card within a class matters as much as the class.** With PIMC's own class,
  the heuristic's "lowest card" lead still gives up 0.18 per off-suit-low lead; ordering
  by "no higher face-up card against it, covered stack, lowest" cuts that to 0.06. This
  is what became `lead_off_suit`.
- **Following and trumping in are already right.** Trees do worse than the heuristic
  there, and so did every rule tried in playouts (section c).
- **By regret** the three rules cut the heuristic's 0.089 per decision to 0.065
  (`regret`, all 73,786 decisions); leads from 0.129 to 0.092.

## e. Phase 3: reading the opponent's hand from the bid

`play_calibration_20k`: 20,000 self-play deals (seeds 300,000–319,999, `RulePlayAgent`
on both seats, count bidder), 402,211 decisions. The uniform model draws the opponent's
hand from every card the player cannot see, minus suits the opponent showed out of.

Trumps in the opponent's hand beyond the uniform model's expectation (mean of per-deal
means, so the SE treats deals as independent; by-trick columns are row means):

| Opponent | Extra trumps | tricks 1–3 | 4–6 | 7–9 | 10–12 |
|---|---|---|---|---|---|
| called (non-dealer) | +0.291 ± 0.004 | +0.47 | +0.35 | +0.20 | +0.04 |
| stuck dealer | +0.262 ± 0.004 | +0.48 | +0.27 | +0.15 | +0.03 |
| passed (non-dealer, dealer called) | +0.060 ± 0.004 | +0.11 | +0.06 | +0.04 | +0.01 |
| dealer who never bid (non-dealer called) | −0.029 ± 0.003 | −0.05 | −0.04 | −0.02 | −0.00 |

A one-parameter fix: each unseen trump is *w* times as likely as another unseen card to
be in the opponent's hand (Fisher's noncentral hypergeometric). Fitted by maximum
likelihood on even seeds, scored on odd seeds:

| Opponent | w | Actual: hand has trump | Uniform model | Weighted model | Brier, uniform | Brier, weighted |
|---|---|---|---|---|---|---|
| called | 2.83 | 90% | 75% | 88% | 0.108 | 0.073 |
| stuck | 2.63 | 88% | 74% | 87% | 0.111 | 0.083 |
| passed | 1.28 | 74% | 69% | 74% | 0.152 | 0.149 |
| never bid | 0.84 | 53% | 60% | 56% | 0.203 | 0.199 |

For a player, w ≈ 2.8 is almost exactly "assume one more unseen trump than there is"
(one unseen trump among 12 unseen cards: uniform 33%, weighted 58%, uniform with two
trumps 58%). The pilot's calibration table (old bidder, PIMC play) agrees: callers held
69% where the uniform model said 42%.

None of the rules uses this yet: the trump rules only ask whether the opponent *can*
hold a trump. It is the input for priority 2 (condition PIMC's worlds on the bid, by
weighting each world by w to the power of its opponent trumps, or by rejection) and for
the coach's `read_opponent` tool.

## Reproduce

```bash
uv run --with tabulate python scripts/two_handed/play_study.py analyse play_2k_w100
uv run --with tabulate --with scikit-learn python scripts/two_handed/play_rules.py fit play_2k_w100
uv run --with tabulate python scripts/two_handed/play_rules.py regret play_2k_w100 \
    --variants heuristic,default,-pull_trump,-caller_leads_trump,-lead_off_suit,src=bare,src=hand
uv run python scripts/two_handed/play_rules.py versus-heuristic --n 20000 --start 200000 \
    --run-id rules_vs_h_20k --variants "default,only=none,-pull_trump,-caller_leads_trump,-lead_off_suit,src=bare,src=hand,rules=pull_trump/caller_leads_trump/cash_stack_boss/lead_off_suit,rules=pull_trump/caller_leads_trump/cash_boss/lead_off_suit,rules=pull_trump/caller_leads_trump/lead_low_nohigher,rules=pull_trump/caller_leads_trump/lead_low_nosource,rules=pull_trump/caller_leads_trump/lead_low_length,rules=pull_trump/caller_leads_trump/lead_off_suit/trump_in,rules=pull_trump/caller_leads_trump/lead_off_suit/discard_short"
uv run --with tabulate python scripts/two_handed/play_rules.py analyse rules_vs_h_20k
uv run python scripts/two_handed/play_rules.py versus-pimc --source play_2k_w100 \
    --run-id rules_vs_pimc_2k_w100 --variants default
uv run --with tabulate python scripts/two_handed/play_rules.py analyse rules_vs_pimc_2k_w100
uv run --with tabulate python scripts/two_handed/play_rules.py calibrate --run-id play_calibration_20k
```

The against-heuristic run takes about 20 s on 10 cores; the against-PIMC run about
16 min (100 worlds per card); calibration about 10 s.
