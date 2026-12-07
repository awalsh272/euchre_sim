# Four-handed bidding pilot: 4h_pilot_2k_w200

Run: `uv run cardsim study --config configs/four_handed_euchre.toml --n 2000 --seed 0
--samples 200 --run-id 4h_pilot_2k_w200` (stick the dealer, going alone, standard
scoring: make 1, march 2, lone march 4, euchred 2). 16,000 records: 2,000 deals × the
eight decision roles (`r1_seat1` … `r2_dealer_stuck`). `pass_mode=heuristic`, 200
uniform worlds per decision, numba backend, 10 workers. **Wall time 345 s** (about
0.17 s per deal on a shared machine; one deal's eight evaluations take about 0.75 s on one
core). Code: commit `927a271` (the study code; the tree was dirty only in the dashboard
files written during the run).

Reproduce the tables: `uv run python scripts/four_handed/analyse_bid_study.py
4h_pilot_2k_w200`. The dashboard page is `uv run cardsim dashboard --variant four_handed`
or `/dashboard?variant=four_handed` in `cardsim play-web`.

± values are standard errors across deals. They include PIMC noise but not model bias.
EV is the bidder's **side's** net points per hand (the partnership, not the seat).

## Caveats (read first)

- **Pilot size.** 2,000 deals per role. Per-count cells are small at the ends of the
  count range; n is in every row, and cells under 30 are not given a verdict.
- **Each role is a best response to the heuristic bots, not an equilibrium.** A pass is
  valued by letting `HeuristicAgent` make every later bid (`pass_mode=heuristic`), the
  bidder's own later turn included, and the other side's bids are the heuristic's too.
  Each threshold below is the best *for that seat when every other seat bids by the
  heuristic*. Lowering every seat's threshold at once was not measured; the gains do not
  simply add up.
- **How positions are sampled.** Every role is evaluated on every deal, with the earlier
  seats forced to pass whatever they hold (as the two-handed study evaluates the stuck
  dealer on every deal). So each role sees random hands. At a real table a seat bids only
  after the earlier seats chose to pass, which leaves the remaining cards a little
  stronger for later seats. The `reached` rows (every earlier seat's heuristic bid is a
  pass) are that real-table subset; the conclusions are the same on them (the
  "reached" columns below).
- **Uniform worlds.** The other three hands are dealt uniformly from the unseen cards:
  no inference from the passes or bids before this decision. Inference-weighted worlds
  (method M3 in [the plan](../four_handed_plan.md)) would correct this and will be
  compared on the dashboard's sampling section.
- **Double-dummy play after the bid** (strategy fusion) flatters play for every seat.
  In two-handed euchre it overstated the gain of calling by about 0.06 per deal, most on
  marginal hands ([playouts_6k_w100.md](playouts_6k_w100.md)); expect the thresholds
  below to be somewhat too aggressive until checked with own-view playouts.
- **Winner's curse.** `best_ev` is a maximum over noisy options, so "EV lost" figures are
  inflated by a common amount; differences between rules on the same deals (the paired
  "vs heuristic" columns) are unbiased.

## a. Call rates by seat and round

"Solver calls" is the share of decisions whose highest-EV bid is not a pass (lone bids
included). Seat 1 sits left of the dealer, seat 2 is the dealer's partner, seat 3 sits
right of the dealer.

| role | n | solver calls | alone | heuristic calls | heuristic = best | heuristic EV lost | best EV | pass EV | reached n | solver calls (reached) |
|---|---|---|---|---|---|---|---|---|---|---|
| r1_seat1 | 2000 | 10.8% ± 0.7 | 0.7% ± 0.2 | 1.7% ± 0.3 | 89.6% ± 0.7 | 0.038 ± 0.003 | −0.309 ± 0.014 | −0.355 ± 0.013 | 2000 | 10.8% ± 0.7 |
| r1_seat2 | 2000 | 40.0% ± 1.1 | 1.2% ± 0.2 | 22.1% ± 0.9 | 79.7% ± 0.9 | 0.074 ± 0.004 | 0.400 ± 0.012 | 0.117 ± 0.009 | 1966 | 40.5% ± 1.1 |
| r1_seat3 | 2000 | 11.2% ± 0.7 | 0.2% ± 0.1 | 2.9% ± 0.4 | 91.5% ± 0.6 | 0.028 ± 0.003 | −0.061 ± 0.012 | −0.115 ± 0.010 | 1525 | 13.6% ± 0.9 |
| r1_dealer | 2000 | 66.6% ± 1.1 | 13.2% ± 0.8 | 36.2% ± 1.1 | 58.2% ± 1.1 | 0.182 ± 0.007 | 0.305 ± 0.019 | −0.413 ± 0.009 | 1468 | 71.3% ± 1.2 |
| r2_seat1 | 2000 | 77.7% ± 0.9 | 7.4% ± 0.6 | 42.5% ± 1.1 | 51.5% ± 1.1 | 0.173 ± 0.006 | 0.549 ± 0.016 | −0.013 ± 0.009 | 863 | 78.3% ± 1.4 |
| r2_seat2 | 2000 | 67.2% ± 1.1 | 6.3% ± 0.5 | 45.6% ± 1.1 | 64.3% ± 1.1 | 0.100 ± 0.004 | 0.116 ± 0.016 | −0.392 ± 0.009 | 510 | 66.7% ± 2.1 |
| r2_seat3 | 2000 | 84.8% ± 0.8 | 4.0% ± 0.4 | 46.5% ± 1.1 | 51.9% ± 1.1 | 0.165 ± 0.006 | 0.582 ± 0.016 | 0.016 ± 0.011 | 267 | 80.9% ± 2.4 |
| r2_dealer_stuck | 2000 | 100% | 6.4% ± 0.5 | 100% | 81.0% ± 0.9 | 0.048 ± 0.004 | 0.032 ± 0.019 | – | 130 | 100% |

- **Round 1 belongs to the dealer's side.** Ordering the upcard to the other side costs
  2 points of count, and the solver orders up only about 11% of the time from seats 1
  and 3, against 40% for the dealer's partner and 67% for the dealer.
- **The heuristic bids far too little.** It calls about half as often as the solver in
  every seat that may pass, and loses 0.03–0.18 points per decision, most for the dealer
  in round 1 and seats 1 and 3 in round 2.
- **The stuck dealer is about break-even** (+0.03 ± 0.02 with the best suit), like the
  two-handed stuck dealer.
- In round 2 the solver's best call is in the count's best suit 85–88% of the time; the
  rest of the gain is in suit choice, not studied here.

## b. Order-up and call thresholds on the point count

The rule scored: "make a partnered bid in the count's suit (order up in round 1, the
suit with the highest `hand_count` in round 2) when `bid_count >= t`, else pass", with
each row's own EVs. `bid_count` is the heuristic's count
(`games/euchre/four_handed/agents.py`: 3 per trump, +2 right bower, +1 left, +2 per
off-suit ace, +1 per void with 2+ trumps; in round 1 ±2 for which side gets the upcard,
±2 more if it is a bower, and the dealer counts the hand after picking up and
discarding). "vs heuristic" is the paired gain per decision over the heuristic's own
threshold (12 in round 1, 11 in round 2).

| role | heuristic t | EV at heuristic t | best t | EV at best t | best t vs heuristic | best t, reached rows | bid from (≥ 2 in 3) | close |
|---|---|---|---|---|---|---|---|---|
| r1_seat1 | 12 | −0.347 ± 0.013 | 10 | −0.332 ± 0.014 | +0.014 ± 0.003 | 10 | 10 | 9, 11 |
| r1_seat2 | 12 | 0.323 ± 0.012 | 10 | 0.367 ± 0.012 | +0.044 ± 0.004 | 10 | 11 | 9, 10 |
| r1_seat3 | 12 | −0.089 ± 0.011 | 10 | −0.072 ± 0.012 | +0.017 ± 0.003 | 10 | 10 | 9 |
| r1_dealer | 12 | 0.090 ± 0.018 | 9 | 0.191 ± 0.016 | +0.102 ± 0.007 | 9 | 10 | 8, 9 |
| r2_seat1 | 11 | 0.363 ± 0.015 | 7 | 0.458 ± 0.014 | +0.096 ± 0.006 | 7 | 9 | 7, 8 |
| r2_seat2 | 11 | 0.007 ± 0.016 | 9 | 0.039 ± 0.015 | +0.032 ± 0.004 | 9 | 10 | 8, 9 |
| r2_seat3 | 11 | 0.414 ± 0.017 | 7 | 0.525 ± 0.016 | +0.111 ± 0.006 | 7 | 7 | 5, 6 |

Gain of bidding over passing at each count (mean ± SE, share of decisions where bidding
beats passing, n), for counts with n ≥ 30 near the threshold:

| role | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|
| r1_seat1 | −0.32 ± 0.04 (29%, 110) | −0.08 ± 0.05 (43%, 76) | +0.42 ± 0.07 (81%, 52) | +0.21 ± 0.08 (48%, 33) | too few |
| r1_seat2 | −0.50 ± 0.04 (15%, 117) | −0.10 ± 0.02 (41%, 208) | +0.05 ± 0.04 (59%, 131) | +0.40 ± 0.03 (83%, 204) | +0.52 ± 0.03 (91%, 127) |
| r1_seat3 | −0.32 ± 0.04 (20%, 94) | −0.01 ± 0.04 (56%, 72) | +0.20 ± 0.05 (69%, 64) | +0.49 ± 0.06 (90%, 42) | too few |
| r1_dealer | −0.12 ± 0.05 (44%, 77) | +0.06 ± 0.03 (55%, 268) | +0.23 ± 0.03 (77%, 192) | +0.59 ± 0.03 (94%, 242) | +0.81 ± 0.04 (96%, 156) |
| r2_seat1 | +0.09 ± 0.02 (55%, 207) | +0.22 ± 0.02 (72%, 345) | +0.38 ± 0.02 (81%, 251) | +0.53 ± 0.03 (89%, 254) | +0.81 ± 0.03 (95%, 236) |
| r2_seat2 | −0.08 ± 0.02 (38%, 181) | +0.05 ± 0.02 (49%, 327) | +0.19 ± 0.02 (68%, 260) | +0.40 ± 0.02 (82%, 276) | +0.78 ± 0.03 (93%, 227) |
| r2_seat3 | +0.17 ± 0.02 (69%, 198) | +0.25 ± 0.02 (75%, 305) | +0.41 ± 0.02 (85%, 232) | +0.57 ± 0.03 (90%, 266) | +0.82 ± 0.03 (96%, 249) |

- **Round 1: order up at 10, the dealer at 9** (heuristic: 12). The gain is small for
  seats 1 and 3, who rarely reach 10 once the −2 for giving the upcard away is counted,
  and largest for the dealer (+0.10 ± 0.007 per decision).
- **Round 2: call much lighter than 11.** Seats 1 and 3, the dealer's opponents, gain
  from calling at 7 (+0.10 and +0.11 per decision over 11); the dealer's partner (seat 2)
  is best at 9 (+0.03). Seat 2's pass is costly (−0.39: seat 3 may call, else its own
  partner is stuck), but its calls are also worth less (best EV 0.12 against 0.55–0.58
  for seats 1 and 3). Why its calls are weaker is not analysed here.
- The reached rows give the same best thresholds in every role.
- Strategy fusion is expected to pull these down by a point or so: two-handed own-view
  playouts moved the recommended threshold from 10 to 11–12. Treat 9–10 (round 1) and
  7–9 (round 2) as upper bounds on the change, not as rules yet.

## c. Going alone

Among hands that bid (count at the heuristic's bid threshold, or the stuck dealer) and
hold the right bower of the bid suit: the value of "go alone at `bid_count >= t`, else
bid with the partner". The heuristic goes alone at 17.

| role | rows | best t | best t vs 17 (paired) |
|---|---|---|---|
| r1_seat1 | 25 | 13 | too few |
| r1_seat2 | 190 | 17 | 0 |
| r1_seat3 | 46 | 17 | 0 |
| r1_dealer | 423 | 15 | +0.097 ± 0.013 |
| r2_seat1 | 481 | 15 | +0.032 ± 0.011 |
| r2_seat2 | 518 | 15 | +0.029 ± 0.007 |
| r2_seat3 | 535 | 18 | +0.019 ± 0.005 |
| r2_dealer_stuck | 741 | 15 | +0.028 ± 0.007 |

- **The dealer should go alone from 15** (gain of alone over partnered: +0.30 at 15,
  +0.35 at 16, +0.38 at 17, n 62/65/39). Elsewhere 15 is a little better than 17 in
  round 2, and seat 3 in round 2 should not go alone below 18.
- **The dealer's partner should not order up alone** below 17: it costs 1.2–1.4 points at
  counts 13–14 (the dealer sits out and the upcard is buried).
- Lone hands are rare (under 2% of round-1 decisions for seats 1–3), so these cells are
  small; a larger run is needed before changing the bot.

## d. What this means for the bots and the next steps

- The heuristic's thresholds (12 / 11 / 17) are too tight in every seat. Suggested
  candidates to test in own-view play, not adopted yet: round 1 order up at 10 (dealer
  9), round 2 call at 9 (seat 2) or 7–8 (seats 1 and 3), dealer alone at 15.
- Because each threshold is a best response to the heuristic, a change should be tested
  as a whole bot in the duplicate tournament harness (PR5), not added up from this table.
- PR5's CFR bidder (M2) is the principled answer to the equilibrium question;
  inference-weighted worlds (M3) to the uniform-worlds bias. A larger run (10k deals,
  about 30 minutes) needs the owner's go-ahead.
