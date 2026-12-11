# Suit choice under own-view play: `suit_playouts_6k_w100`

The bid study ([bid_10k_w200.md](bid_10k_w200.md), sections b and d) found that a fitted
linear suit rule beats `suit_strength` by +0.038 ± 0.002 per deal for the non-dealer and
+0.048 ± 0.002 for the stuck dealer. Those values come from PIMC with **double-dummy**
play after the bid. For the call/pass decision, double-dummy play overstated the gain of
calling by 0.06–0.11 per deal ([playouts_6k_w100.md](playouts_6k_w100.md)), more than
these suit gains. This page checks the suit rule the same way: the true deals are played
out by players who see only their own cards.

**Method.** The deals are seeds 0–5999 of `pilot_2k_w200+ext_8k_w200`, the same 6,000 as
`playouts_6k_w100`. That run played each deal out twice with `PIMCAgent` on both seats
(100 sampled worlds per card decision):

- **call**: the non-dealer calls its `suit_strength` suit;
- **pass**: the non-dealer passes and the stuck dealer calls its `suit_strength` suit.

This run plays the same two contracts with the **linear rule's suit**, for:

- **the non-dealer's call**: the non-dealer calls the linear rule's suit;
- **the stuck dealer's pick**: after a pass, the dealer calls the linear rule's suit.

Only deals where the two rules pick different suits need new playouts. On the others
the base run's playout already gives the result for both rules. Each new playout uses
the base run's seed, random streams, worlds and config, so every comparison is paired
deal by deal. The changed contracts are also solved double-dummy on the true deal.

**The linear rule** is the one from `scripts/two_handed/suit_choice.py`. A regression predicts the
study EV of each candidate suit from its visible features (11 features: trumps, bowers,
trump honours, off-suit aces, voids, the opponent's face-up trumps and bowers, trumps in
hand), and the rule picks the suit with the highest prediction. It is fitted separately
for the non-dealer and the stuck dealer, as in the study, **on the 4,000 study deals not
played out (seeds 6000–9999)**. So it is one fixed rule per role, as an agent would use,
and it is never scored on a deal it was fitted to. On the 6,000 playout deals its study
gain is +0.038 (non-dealer) and +0.047 (dealer), the same as the study's out-of-fold
figures. Its coefficients are in `manifest.json` and match the weights in bid_10k_w200 b
to within 0.01 (non-dealer) and 0.08 (dealer).

± is a standard error across deals. Gains are to the player choosing the suit. For the
stuck dealer that is minus the non-dealer's net points.

## Caveats (read first)

- **PIMC play is not equilibrium play**, as in [playouts_6k_w100.md](playouts_6k_w100.md).
  Neither player peeks, but each still plays as if the hidden cards would be revealed
  after its move, and neither reads the other's bid or play.
- **One playout per contract per deal.** Per-deal values are very noisy (±1 to ±2
  points). The comparisons are paired, and only the 13–14% of deals where the picks
  differ carry signal, so the playout SEs are about 4 times the study's.
- **The rule is out of sample, but the study EVs used to fit it are double-dummy.** A rule
  fitted to own-view play might weight features differently; that is not tested here.
- **Both bots bid with `HeuristicAgent`** apart from the suit under test, and the
  non-dealer's count rule is the default (count ≥ 11).
- **Run provenance.** Commit `7b8863b`, clean tree. 1,538 deals, 1,642 playouts: a
  150-deal pilot (56 s) and the remaining 1,388 deals (588 s) on 10 cores, about 3.9 s
  per playout on one core.

## a. Each role: the study's gain holds up in real play

### Non-dealer's call

The picks differ on 782 of 6,000 deals (13.0%).

| Gain of linear over `suit_strength` | Mean ± SE |
|---|---|
| Playouts (own view), differing deals | **+0.276 ± 0.058** |
| Study (PIMC, double-dummy), same deals | +0.294 ± 0.014 |
| True deal solved double-dummy, same deals | +0.257 ± 0.055 |
| Per deal over all 6,000, playouts | **+0.036 ± 0.008** |
| Per deal over all 6,000, study | +0.038 ± 0.002 |

On the 189 of these deals where the linear suit has a count of 11 or more (so the
non-dealer would call it), the gain is +0.249 ± 0.108 in playouts and +0.329 ± 0.029 in
the study.

### Stuck dealer's pick

The picks differ on 860 of 6,000 deals (14.3%).

| Gain of linear over `suit_strength` | Mean ± SE |
|---|---|
| Playouts (own view), differing deals | **+0.324 ± 0.059** |
| Study (PIMC, double-dummy), same deals | +0.330 ± 0.014 |
| True deal solved double-dummy, same deals | +0.402 ± 0.054 |
| Per deal over all 6,000, playouts | **+0.046 ± 0.009** |
| Per deal over all 6,000, study | +0.047 ± 0.002 |

- **The linear rule beats `suit_strength` in real play, in both roles, by as much as the
  study said:** +0.036 ± 0.008 against +0.038 for the non-dealer, and +0.046 ± 0.009
  against +0.047 for the stuck dealer. Both are more than 4 SE from zero.
- Where the picks differ, the linear suit is worth about a third of a point.

## b. No double-dummy bias for suit choice

| Bias on the differing deals (paired) | Non-dealer | Stuck dealer |
|---|---|---|
| Playouts − study | −0.018 ± 0.057 | −0.006 ± 0.058 |
| Playouts − true-deal double-dummy | +0.019 ± 0.044 | −0.078 ± 0.047 |
| True-deal double-dummy − study (≈ 0 in expectation) | −0.037 ± 0.054 | +0.072 ± 0.053 |

- **The bias that hurt marginal calls does not show up for suit choice.** Comparing
  two suits, both contracts lose about the same to own-view play, so the difference
  survives. For the call/pass decision the bias came from the call losing more than the
  pass (0.20 against 0.10).
- The resolution is coarse: a bias of about ±0.1 on the differing deals, or ±0.015 per
  deal, cannot be ruled out. The dealer's −0.078 ± 0.047 against the true-deal solve is
  1.7 SE, and the true-deal-minus-study term, which is zero in expectation, is +0.072 on
  the same deals, so this is most likely noise.

## c. The whole bid: count ≥ 11 with linear suits

Non-dealer net points per deal, all 6,000 deals. The non-dealer calls its chosen suit if
the count in that suit is 11 or more, otherwise passes to the stuck dealer. Paired against
both seats on `suit_strength`:

| Suits | Call rate | Playout EV | vs both `suit_strength`, playouts | vs both `suit_strength`, study |
|---|---|---|---|---|
| both `suit_strength` (current agents) | 53.1% | +0.249 ± 0.017 | 0 | 0 |
| non-dealer linear, dealer `suit_strength` | 52.8% | +0.255 ± 0.017 | **+0.006 ± 0.004** | +0.009 ± 0.002 |
| non-dealer `suit_strength`, dealer linear | 53.1% | +0.226 ± 0.017 | **−0.023 ± 0.006** | −0.026 ± 0.002 |
| both linear | 52.8% | +0.231 ± 0.017 | −0.018 ± 0.008 | −0.017 ± 0.002 |

The study column's pass value with the dealer's linear pick is approximate: `ev_pass`
shifted by the dealer's study gain on that deal, since the two seats' sampled worlds differ.

How to read it:

- **As non-dealer, the switch is worth +0.006 ± 0.004 per deal** (the study says
  +0.009). That is much less than the +0.036 above because the suit only matters when the
  non-dealer calls. Most deals where the picks differ have a count below 11 and are passed.
- **As stuck dealer, the switch is worth +0.023 ± 0.006 per deal** to the dealer: the
  non-dealer loses that much when the dealer switches. That is the +0.046 per stuck
  deal of section a, times the 47% of deals the non-dealer passes.
- **"Both linear" is lower for the non-dealer** only because the opponent improved more
  than it did. Over a match each player deals half the time. A player who switches in
  both roles gains about (0.006 + 0.023) / 2 ≈ **+0.015 per deal** against an opponent
  who keeps `suit_strength`.

## d. Recommendation

**Switch for both seats.** In order of strength of evidence:

1. **The stuck dealer**: +0.046 ± 0.009 per stuck deal in real play (+0.023 ± 0.006 per
   deal once the non-dealer's pass rate is counted), matching the study. This alone
   justifies the switch.
2. **The non-dealer**: +0.036 ± 0.008 per deal on its suit choice, but only +0.006 ± 0.004
   on the whole bid with count ≥ 11 (1.5 SE; the study's +0.009 ± 0.002 is clearer). Small,
   with no sign of harm, and one rule for both seats is simpler for players and code.

What the switch would change:

- **The pass value in future studies.** With `pass_mode = "heuristic"` the dealer would
  pick the linear suit, so the non-dealer's pass would be worth about 0.025 less on average
  (−0.026 in the study). The heuristic pass mode overstates passing by about 0.05 against
  the nested dealer, so this halves that bias. Studies run before and after the switch
  would not be comparable on pass values; record it in the manifest (as `heuristic_rule`
  is recorded now).
- **The count.** Today the count is taken in the `suit_strength` suit. With the linear rule
  it should be taken in the linear suit, as here and in `call_rule.py --suit linear`.
- **Players.** The guide's suit table (bid_10k_w200 b) is the rule. A rounded version for
  players has still not been tested.

The agent defaults are unchanged: that is the owner's decision.

## Reproduce

```bash
# about 0.4 s wall per differing deal on 10 cores; resumes if interrupted
uv run python scripts/two_handed/suit_rule_playouts.py run --base playouts_6k_w100 \
    --run-id suit_playouts_6k_w100 --workers 10
uv run --with tabulate python scripts/two_handed/suit_rule_playouts.py analyse suit_playouts_6k_w100
```

`results/suit_playouts_6k_w100/` holds `picks.csv` (one row per deal: each role's
`suit_strength` and linear suits, the count in each and the study EVs), `playouts.csv`
(one row per deal whose picks differ: `nd_suit`, `call_net`, `call_tricks`, `dd_call` for
the non-dealer's linear call, `dealer_suit`, `pass_net`, `pass_tricks`, `dd_pass` for the
dealer's linear pick, empty where that role's pick does not differ) and `manifest.json`
(with the fitted coefficients). It needs `results/playouts_6k_w100` and the source study.
