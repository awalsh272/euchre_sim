# Four-handed methods pilot: M0–M3 in duplicate tournaments

PR5 of [the four-handed plan](../four_handed_plan.md). Pilot sizes only: a short CFR
training (2M deals) and 2,000 duplicate deal pairs per match. Larger runs wait for the
owner's go-ahead (see "Next steps").

Runs (in `results/`):

| run | what | command | wall time |
|---|---|---|---|
| `4h_cfr_2m` | M2's bidder: MCCFR, Linear CFR, 2,000,000 deals (seeds 0+), probe sets of 20,000 deals | `uv run python scripts/four_handed/methods.py train --deals 2000000 --run-id 4h_cfr_2m --probe-deals 20000 --checkpoints 12` | 681 s, 10 workers |
| `4h_cfr_2m/probe_100000.json` | the final strategy's probe on 100,000 + 100,000 fresh deals | `... probe 4h_cfr_2m --deals 100000` | 61 s |
| `4h_methods_2k` | cross-play matrix of M0, M1, M1-pilot, M2, M3 against two M0 bots, plus M1 vs M1, M2 vs M1, M3 vs M2; 2,000 pairs each (seeds 100000+), 50 PIMC worlds | `... tournament --pairs 2000 --strategy results/4h_cfr_2m/strategy.npz --run-id 4h_methods_2k` | 1,409 s |
| `4h_thresholds_3k` | the bidding pilot's thresholds as whole bots, with heuristic play and with PIMC play; 3,000 pairs | `... thresholds --pairs 3000 --run-id 4h_thresholds_3k` | 229 s |

About 40 minutes of compute in all on 10 cores. Code: commit `e8df0d4` plus the
uncommitted PR5 work (manifests say `git_dirty`); the code that ran is the code in this
PR. Print any run with `uv run python scripts/four_handed/methods.py show RUN`; the
dashboard's four-handed page has a **Methods** section.

"Points per deal" is team A's net points (its side's points minus the other side's)
per hand, averaged over the two games of each duplicate pair; ± is the paired standard
error across deal pairs. All matches use the same deals, so differences between
matches are paired too.

## Caveats (read first)

- **Pilot size.** 2,000 pairs give a standard error of 0.01–0.017 points per deal.
  Gaps under about 0.03 are not settled.
- **The CFR bidder is trained on double-dummy leaf payoffs** (every hand known after
  the bid). This flatters bidding for the same reason PIMC flatters play (strategy
  fusion); in two-handed euchre it overstated the value of calling by about 0.06 per
  deal. Here it is tested in own-view play (PIMC, which does not see the cards), so the
  tournament numbers include that cost.
- **The abstraction is coarse.** Hand buckets (right, left, ace of trump, number of
  trumps, off aces, voids, plus the upcard's rank or next/jack flags); round 2 calls only
  the hand's best suit by the point count; the discard is the heuristic's. 4,757
  infosets were reached.
- **Opponents are heuristic bots.** Every ranking cell plays against two M0 bots. A
  method that exploits M0's tight bidding is not shown to beat a stronger field;
  head-to-head matches (M2 vs M1, M3 vs M2) are the start of that.
- **M3's worlds** are an approximation: 8 uniform candidates per world kept
  (sampling-importance resampling), and every seat is assumed to bid by M2's strategy.

## a. Sanity checks

- **A bot against itself**: M1 vs M1 gives **+0.001 ± 0.010** (the bots' randomness is
  drawn from a separate stream in each game of a pair, so this is a real test, not an
  identity). M0 vs M0 is exactly 0 (a deterministic bot).
- **MCCFR on Kuhn poker** (`tests/test_cfr.py`): exact exploitability below 0.02 after
  33,000 iterations with each weighting (vanilla, linear, CFR+); a known equilibrium
  scores 0 and uniform play about 0.46.
- **The CFR bidding probe falls with training** (single-seat best response over the
  abstraction, mean of the four positions, points per deal for the deviating seat's
  team):

  | deals | infosets | probe, fit deals | probe, held-out deals |
  |---|---|---|---|
  | 0 (uniform bids) | 0 | 0.367 | 0.362 |
  | 1,000 | 1,835 | 0.228 | 0.212 |
  | 7,948 | 3,692 | 0.110 | 0.083 |
  | 31,656 | 4,342 | 0.057 | 0.021 |
  | 126,082 | 4,613 | 0.032 | −0.007 |
  | 502,160 | 4,720 | 0.025 | −0.016 |
  | 2,000,000 | 4,757 | 0.022 | −0.019 |

  On 100,000 fresh fit deals the final probe is **0.006** (fit, biased up) and
  **−0.004** (held out, a lower bound); uniform bids give 0.36 on the same deals. So
  within the abstraction no single seat can gain more than about 0.006 points per deal
  by deviating. The 20,000-deal probe used during training is dominated by fitting
  noise after about 100,000 deals: training could stop much earlier.
- **Control variate.** The deal's double-dummy value under heuristic bids cuts the
  standard error of a *single* game from 0.036 to 0.021–0.028 (the variance by roughly 40–65%),
  but changes duplicate pairs by nothing measurable: the duplicate pair already cancels
  the deal's value. Duplicate pairs (SE 0.009–0.017) beat both.

## b. Ranking: each method partnered with itself against two M0 bots

| method | points per deal vs M0 | match win (to 10) | A makes trump | A alone |
|---|---|---|---|---|
| **M3** (CFR bids, PIMC with bid-weighted worlds) | **+0.178 ± 0.016** | 65.5% | 64.0% | 11.3% |
| **M2** (CFR bids, PIMC play) | **+0.151 ± 0.016** | 63.2% | 64.0% | 11.3% |
| M1-pilot (pilot thresholds, PIMC play) | +0.103 ± 0.016 | 59.6% | 67.6% | 7.2% |
| M1 (heuristic bids, PIMC play) | +0.051 ± 0.011 | 54.9% | 50.0% | 6.5% |
| M0 (heuristic) | 0 | 50% | 50.0% | 6.5% |

Paired differences on the same deals:

- **CFR bidding over heuristic bidding (M2 − M1): +0.100 ± 0.015** per deal (the
  direct match M2 vs M1: +0.098 ± 0.015). This is twice what PIMC card play gains over
  the heuristic's play (M1 − M0: +0.051 ± 0.011).
- **CFR over the pilot's thresholds (M2 − M1-pilot): +0.048 ± 0.014.**
- **Bid-weighted worlds (M3 − M2): +0.027 ± 0.012** against M0 and **+0.026 ± 0.012**
  head to head (about 2 SE each). In two-handed euchre, bid-weighted worlds gained
  nothing measurable (+0.003 ± 0.007); four-handed play has three other bidders to read.
- "Match win" turns the hand results into the chance of winning a match to 10 if hands
  were independent (`analysis/match_value.py`): M3's +0.18 per deal is about 65% of
  matches against M0, M1's +0.05 about 55%.

## c. Cross-play: unfamiliar partners

Row method partnered with column method, against two M0 bots (points per deal):

| | M0 | M1 | M1-pilot | M2 | M3 |
|---|---|---|---|---|---|
| **M0** | 0 | +0.028 | +0.054 | +0.088 | +0.095 |
| **M1** | | +0.051 | +0.090 | +0.120 | +0.141 |
| **M1-pilot** | | | +0.103 | +0.132 | +0.151 |
| **M2** | | | | +0.151 | +0.184 |
| **M3** | | | | | +0.178 |

(± 0.009–0.017 each.) The partner effect, a cell minus the mean of its two diagonal
cells, is between 0.00 and +0.03 everywhere (largest M1 + M3: +0.026 ± 0.012). **No
pair of methods works worse together than apart**: a CFR bidder does not confuse a
heuristic partner, and the gains roughly add up seat by seat (the M2 + M3 team,
+0.184, is the best cell).

## d. The bidding pilot's thresholds as whole bots

`H-pilot` orders up at 10 (dealer 9), calls at 8 (dealer's partner 9) and the dealer
goes alone at 15; `H-mid` is half-way (11 / dealer 10 / call 10). The bot's defaults
(12 / 11 / 17) are unchanged; the variants are `HeuristicAgent`'s new optional per-seat
overrides.

| match (3,000 pairs) | points per deal |
|---|---|
| H-pilot vs M0 (both with the heuristic's play) | **−0.027 ± 0.012** |
| H-mid vs M0 (both with the heuristic's play) | +0.003 ± 0.009 |
| M1 with H-pilot bids vs M1 | +0.024 ± 0.013 |
| M1 with H-mid bids vs M1 | **+0.034 ± 0.011** |

With the tournament's M1-pilot cell against M0 (+0.103 vs M1's +0.051 on the same
deals: +0.052 ± 0.015) this says: **lighter bidding pays only with good card play.**
With the heuristic's own play the pilot's thresholds lose points; with PIMC play both
variants gain, and the half-way thresholds do at least as well as the pilot's (whose
values were double-dummy, so too aggressive, as the pilot warned).

## e. What the CFR bidder does

Call rates on 20,000 held-out deals, every role reached by forcing the earlier seats to
pass (as in the bidding study):

| role | CFR calls | CFR alone | heuristic calls | CFR calls ≥ 50% from count |
|---|---|---|---|---|
| R1 seat 1 | 3.7% | 0.9% | 2.5% | 12 |
| R1 seat 2 (dealer's partner) | 27.4% | 0.8% | 20.2% | 11 |
| R1 seat 3 | 6.1% | 0.1% | 2.2% | 10 |
| R1 dealer | 53.2% | 13.9% | 36.5% | 11 (42% at 10, 20% at 9) |
| R2 seat 1 | 76.1% | 7.9% | 44.6% | 4 |
| R2 seat 2 | 89.0% | 5.1% | 45.0% | 6 |
| R2 seat 3 | 89.0% | 3.0% | 45.9% | 5 |
| R2 stuck dealer | 100% | 15.5% | 100% | – |

- In round 1 CFR is close to the point count, a point or so lighter than 12, and goes
  alone much more often as the dealer (14% of the dealer's round-1 decisions).
- In round 2 it calls with almost anything: 76–89% of the time, against the heuristic's
  45%. Part of this is the double-dummy leaf payoff (strategy fusion favours the maker);
  the tournament says the aggressive bidder still wins in own-view play against M0, but
  a round-2 count rule fitted to it should be checked in play before anyone adopts it.
- The dashboard's Methods section plots CFR's call probability against the count for
  every role, beside the heuristic's step.

## f. Next steps (need the owner's go-ahead)

- **Full-scale tournament:** 20,000+ pairs per match (about 4 hours on 10 cores for the
  same matrix) to settle M3 − M2 (+0.027 ± 0.012 now) and the threshold variants.
- **Longer or finer CFR training:** the probe stops resolving after ~100,000 deals at
  this abstraction, so more deals buy little; a finer abstraction (off-suit kings,
  second-best suit in round 2, a learned discard) is the next lever, with a larger probe
  set (100,000+ deals).
- **Head-to-head against a stronger field** (M2/M3 against M1-pilot, everyone with PIMC
  play) before deciding which bidder the web app's bots use.
- Not done here: own-view leaf payoffs for CFR, score-aware (match-to-10) bidding with
  `match_win_table`, DMC self-play.
