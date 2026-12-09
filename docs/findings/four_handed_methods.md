# Four-handed methods: M0–M3 in duplicate tournaments

PR5 of [the four-handed plan](../four_handed_plan.md), then the full-scale tournament
the owner approved afterwards. The CFR bidder is the pilot's short training (2M deals);
the tournaments are full scale: **20,000 duplicate deal pairs per match**. The 2,000-pair
pilot's numbers are kept in brackets where they moved.

Runs (in `results/`):

| run | what | command | compute time |
|---|---|---|---|
| `4h_cfr_2m` | M2's bidder: MCCFR, Linear CFR, 2,000,000 deals (seeds 0+), probe sets of 20,000 deals | `uv run python scripts/four_handed/methods.py train --deals 2000000 --run-id 4h_cfr_2m --probe-deals 20000 --checkpoints 12` | 681 s, 10 workers |
| `4h_cfr_2m/probe_100000.json` | the final strategy's probe on 100,000 + 100,000 fresh deals | `... probe 4h_cfr_2m --deals 100000` | 61 s |
| **`4h_methods_20k`** | cross-play matrix of M0, M1, M1-pilot, M2, M3 against two M0 bots, plus M1 vs M1, M2 vs M1, M3 vs M2; 20,000 pairs each (seeds 100000+), 50 PIMC worlds | `... tournament --pairs 20000 --strategy results/4h_cfr_2m/strategy.npz --run-id 4h_methods_20k --resume` | 18,195 s (10 workers, then 7) |
| **`4h_thresholds_20k`** | the bidding pilot's thresholds as whole bots, with heuristic play and with PIMC play; 20,000 pairs | `... thresholds --pairs 20000 --run-id 4h_thresholds_20k --resume` | 1,601 s, 7 workers |
| `4h_methods_2k`, `4h_thresholds_3k` | the pilots (2,000 and 3,000 pairs) | as above with `--pairs 2000` / `3000` | 1,409 s / 229 s |

The full-scale runs took about 5.5 hours of compute in all. The wall time was longer (a
day) because the machine swapped and then slept on battery. The run was stopped once and
resumed with 7 workers (`run_tournament(resume=True)` keeps each finished chunk in
`partial.jsonl`). The first 2,000 pairs of every match reproduce the pilot's rows exactly,
so neither the restart nor the worker count changed any result. Code: commit `e466c50`
plus this PR's resume option (manifests say `git_dirty`). Print any run with
`uv run python scripts/four_handed/methods.py show RUN`. The dashboard's four-handed page
has a **Methods** section that reads the runs from `results/` (no file to regenerate),
newest tournament first.

"Points per deal" is team A's net points (its side's points minus the other side's)
per hand, averaged over the two games of each duplicate pair; ± is the paired standard
error across deal pairs. All matches use the same deals, so differences between
matches are paired too.

## Caveats (read first)

- **Size.** 20,000 pairs give a standard error of 0.003–0.005 points per deal per cell,
  and 0.003–0.005 for paired differences between cells. Gaps under about 0.01 are not
  settled.
- **The pilot's level was low.** Its 2,000 deals were a low block for every method using
  PIMC (M1 vs M0 there: +0.051; the nine later blocks of 2,000: +0.078 to +0.105). The
  differences between methods moved much less than the levels, because all matches
  share the deals.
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

- **A bot against itself**: M1 vs M1 gives **−0.001 ± 0.003** (pilot +0.001 ± 0.010;
  the bots' randomness is drawn from a separate stream in each game of a pair, so this
  is a real test, not an identity). M0 vs M0 is exactly 0 (a deterministic bot).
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
  standard error of a *single* game from 0.011–0.012 to 0.006–0.009 (20,000 games), but
  changes duplicate pairs by nothing measurable: the duplicate pair already cancels the
  deal's value. Duplicate pairs (SE 0.003–0.005) beat both.

## b. Ranking: each method partnered with itself against two M0 bots

| method | points per deal vs M0 | [pilot] | match win (to 10) | A makes trump | A alone |
|---|---|---|---|---|---|
| **M3** (CFR bids, PIMC with bid-weighted worlds) | **+0.199 ± 0.005** | [+0.178] | 67.0% | 64.1% | 11.9% |
| **M2** (CFR bids, PIMC play) | **+0.185 ± 0.005** | [+0.151] | 65.8% | 64.1% | 11.9% |
| M1-pilot (pilot thresholds, PIMC play) | +0.118 ± 0.005 | [+0.103] | 60.8% | 67.6% | 7.6% |
| M1 (heuristic bids, PIMC play) | +0.088 ± 0.004 | [+0.051] | 58.2% | 50.0% | 6.2% |
| M0 (heuristic) | 0 | | 50% | 50.0% | 6.2% |

Paired differences on the same deals:

- **CFR bidding over heuristic bidding (M2 − M1): +0.097 ± 0.005** per deal (the
  direct match M2 vs M1: +0.092 ± 0.005; pilot +0.100 and +0.098). PIMC card play over
  the heuristic's play (M1 − M0) is **+0.088 ± 0.004**. The two gains are about the
  same size, not two to one as the pilot's low M1 cell suggested.
- **CFR over the pilot's thresholds (M2 − M1-pilot): +0.067 ± 0.005** (pilot +0.048).
- **Bid-weighted worlds (M3 − M2): +0.014 ± 0.004** against M0 and **+0.024 ± 0.004**
  head to head (pilot +0.027 and +0.026 ± 0.012). **Settled: M3 beats M2**, by about
  half the pilot's estimate against heuristic opponents. The gain is larger head to head
  for a plausible reason: M3 weights its worlds as if every seat bid by the CFR
  strategy, which is true of M2 opponents and false of M0 ones. In two-handed euchre,
  bid-weighted worlds gained nothing measurable (+0.003 ± 0.007); four-handed play has
  three other bidders to read.
- Seat by seat, swapping one M2 for an M3 is worth +0.005 ± 0.003 beside an M0 partner,
  +0.008 ± 0.003 beside M1, +0.012 ± 0.003 beside M2, and the second M3 (M2 + M3 →
  M3 + M3) +0.002 ± 0.003. The gain does not simply add up over two seats.
- "Match win" turns the hand results into the chance of winning a match to 10 if hands
  were independent (`analysis/match_value.py`): M3's +0.20 per deal is about 67% of
  matches against M0, M1's +0.09 about 58%.

## c. Cross-play: unfamiliar partners

Row method partnered with column method, against two M0 bots (points per deal):

| | M0 | M1 | M1-pilot | M2 | M3 |
|---|---|---|---|---|---|
| **M0** | 0 | +0.043 | +0.070 | +0.098 | +0.103 |
| **M1** | | +0.088 | +0.120 | +0.146 | +0.154 |
| **M1-pilot** | | | +0.118 | +0.150 | +0.159 |
| **M2** | | | | +0.185 | +0.197 |
| **M3** | | | | | +0.199 |

(± 0.003–0.005 each.) The partner effect, a cell minus the mean of its two diagonal
cells, is between −0.001 and +0.017 everywhere. The largest are M1 + M1-pilot
(+0.017 ± 0.003) and M0 + M1-pilot (+0.012 ± 0.004); the rest are within 0.011.
**No pair of methods works worse together than apart.** A CFR bidder does not confuse a
heuristic partner, and the gains roughly add up seat by seat. M3 + M3 (+0.199) and
M2 + M3 (+0.197) are the best cells.

## d. The bidding pilot's thresholds as whole bots

`H-pilot` orders up at 10 (dealer 9), calls at 8 (dealer's partner 9) and the dealer
goes alone at 15; `H-mid` is half-way (11 / dealer 10 / call 10). The bot's defaults
(12 / 11 / 17) are unchanged; the variants are `HeuristicAgent`'s optional per-seat
overrides.

| match (20,000 pairs) | points per deal | [pilot, 3,000 pairs] |
|---|---|---|
| H-pilot vs M0 (both with the heuristic's play) | **−0.028 ± 0.005** | [−0.027 ± 0.012] |
| H-mid vs M0 (both with the heuristic's play) | +0.003 ± 0.004 | [+0.003 ± 0.009] |
| M1 with H-pilot bids vs M1 | **+0.026 ± 0.005** | [+0.024 ± 0.013] |
| M1 with H-mid bids vs M1 | **+0.033 ± 0.004** | [+0.034 ± 0.011] |

Now settled:

- **With the heuristic's own play, the pilot's thresholds lose** (−0.028 ± 0.005), and
  the half-way thresholds are no different from the defaults (+0.003 ± 0.004; H-mid
  over H-pilot +0.031 ± 0.004).
- **With PIMC play, both lighter bidders gain** about 0.03 per deal over the default
  thresholds. The tournament's M1-pilot cell agrees (M1-pilot − M1 against M0:
  +0.030 ± 0.005).
- **H-mid against H-pilot under PIMC play is still open:** +0.007 ± 0.004 (1.8 SE).
  The half-way thresholds are at least as good as the pilot's, which were fitted to
  double-dummy values and so are likely too aggressive.
- Both are far behind CFR bidding (M2 − M1-pilot +0.067 ± 0.005).

So **lighter bidding pays only with good card play**, and a heuristic-play bot should
keep its default thresholds.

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

## f. Adopted: CFR bidding in the web app (2026-12-08)

The owner approved CFR bidding for the four-handed web app after the full-scale run.
`feature/four-handed-cfr-default` ships `4h_cfr_2m`'s strategy in the package
(`src/cardsim/games/euchre/four_handed/strategies/4h_cfr_2m.npz`, byte-identical to
`results/4h_cfr_2m/strategy.npz`, with its provenance in the `.json` beside it) and
makes it the default bidding:

- **Bots:** the PIMC bots are M2 (`CFRBidderAgent()`: CFR bids sampled from the mixed
  strategy with the game's seeded generator, PIMC card play over uniform worlds, 50
  worlds). M3's bid-weighted worlds (+0.014 ± 0.004 over M2) are not switched on: card
  play is unchanged. The heuristic bots stay M0.
- **Hint, review and coach:** a bid's recommendation is CFR's most likely bid, with its
  probabilities; the expected points of every option are still shown, and a pass is
  valued with CFR bidding after it (averaged exactly over its mixed choices, branches
  under 0.1% dropped; about 0.1 s for 200 worlds). The review grades a bid CFR makes at
  least 20% of the time as `good`. Coach `4h-1.1.0` (same tools fingerprint, new prompt)
  teaches the CFR bid with the point count.
- **Heuristic still selectable:** `play-web --bidder heuristic` (and
  `assistant --variant four_handed --bidder heuristic`, `advise(bidder="heuristic")`)
  restores point-count bots and expected-points advice.
- **Caveat carried into the hint, the coach and the FAQ:** CFR calls very freely in
  round 2 (76–89%), partly a double-dummy artifact; it still won in own-view play.
- **A surprise worth knowing:** CFR slow-plays some monsters. With JH JD AH KH 9C left
  of a dealer who turned up 9H it passes (100%), planning to call diamonds (both bowers
  again) in round 2; on 400 worlds passing is worth 1.45 against 1.41 for ordering up
  (± 0.03), so the trap costs nothing. The coach's eval case now expects "pass" there.

## g. Next steps (need the owner's go-ahead)

- **Settled by the full-scale run:** M3 > M2 > M1-pilot > M1 > M0 against heuristic
  opponents, every gap at 3.7 SE or more; M3 > M2 head to head; the threshold variants
  as above. Still open: H-mid against H-pilot under PIMC play (+0.007 ± 0.004).
- **Longer or finer CFR training:** the probe stops resolving after ~100,000 deals at
  this abstraction, so more deals buy little; a finer abstraction (off-suit kings,
  second-best suit in round 2, a learned discard) is the next lever, with a larger probe
  set (100,000+ deals).
- **Head-to-head against a stronger field** (M2/M3 against M1-pilot or M1/H-mid,
  everyone with PIMC play). The web app's bots now bid by CFR (section f). The
  M3 vs M2 result suggests bid-weighted worlds help more against CFR bidders than
  against heuristic ones.
- Not done here: own-view leaf payoffs for CFR, score-aware (match-to-10) bidding with
  `match_win_table`, DMC self-play.
- Running long tournaments on a laptop: keep it on power with the lid open, and use
  fewer than 10 workers if other sessions are using memory. M3 seats are about 4× an M1
  seat, and swapping slowed this run to a third of its speed before the restart.
