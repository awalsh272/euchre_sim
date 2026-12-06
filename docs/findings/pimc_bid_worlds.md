# PIMC with worlds conditioned on the bid

Priority 2 of [STATUS](../STATUS.md): `PIMCAgent` sampled the unseen cards uniformly,
ignoring what the opponent's call or pass says about their hand. This page measures an
option that weights each world by how the opponent bid.

## Caveats first

- **Pilot only so far.** 400 held-out deals; the gain is not distinguishable from zero
  (+0.015 ± 0.023). It is not the default, and the coach and the hosted bot are unchanged.
- The trump weights were fitted on games where both seats bid with `HeuristicAgent`
  (count ≥ 11) and played by the rules bot. Against a person who bids differently,
  the weights could be wrong in either direction.
- Playouts are own-view PIMC against own-view PIMC (no peeking). PIMC keeps strategy
  fusion inside each decision, so this measures one PIMC against another, not against
  perfect play.
- Only the opponent's *trump count* is conditioned. Which suit they would have chosen,
  their off-suit aces and their voids (all part of the count rule) are not.

## a. The option

`PIMCAgent(worlds="bid")` (default `"uniform"`): at each card, the weight is
`w = TRUMP_WEIGHTS[opponent_bid(state, player)]` (2.83 if the opponent called, 2.63
stuck dealer, 1.28 passed, 0.84 dealer who never bid; findings
[play_rules.md](play_rules.md) section e). A world with `t` trumps in the opponent's
hand gets weight `w ** t`: Fisher's noncentral hypergeometric over the opponent's hand,
with face-down cards uniform given the hand.

- **Sample mode draws from the weighted distribution exactly**
  (`TwoHandedEuchre.determinize_trump_weighted`): `t` from its distribution, then `t`
  trumps and `k − t` other cards uniformly, then the rest shuffled into the face-down
  slots. Every sampled world then counts the same. The alternative, uniform worlds with
  importance weights, wastes samples: with `w = 2.8` and up to four trumps in the
  opponent's hand the weights span a factor of up to 60, which cuts the effective
  number of worlds.
- **Exhaustive mode** (2,000 worlds or fewer, late in the hand) enumerates as before
  and weights each world by `w ** t` (`pimc(..., world_weight=...)`); means stay exact.
- **Option off is bit-identical:** with `worlds="uniform"` the code path is the old one.
  Tests check that `recommend_play` equals a direct `pimc` call, and six full
  PIMC-vs-heuristic hands gave the same actions and returns as `origin/develop`.

**Rejecting worlds against the count rule** (keep a world only if the opponent's
bid-time hand would have bid as they did) was considered and left for later. It needs the
opponent's hand *at the bid*, which means undoing the cards they have played from hand
and from stacks in each world. It also assumes the opponent is our bot exactly, so it
breaks against people. The trump weight captures most of what a bid says (a caller's
extra trumps) and degrades gracefully.

## b. The conditioned worlds reproduce the opponent's real trump count

`bid_worlds_calibration_2k`: 2,000 self-play deals (seeds 320,000–321,999, held out
from the weight fit on 300,000–319,999), `RulePlayAgent` on both seats, count bidder
with the linear suit rule. At each of 40,107 decisions where the opponent held cards,
50 worlds were drawn each way. Real trumps in the opponent's hand minus the mean in the
sampled worlds (SE from per-deal means; trick columns are row means):

| Opponent | Worlds | n | Excess (mean ± SE) | tricks 1–3 | 4–6 | 7–9 | 10–12 |
|---|---|---|---|---|---|---|---|
| called | uniform | 10,254 | +0.297 ± 0.013 | +0.47 | +0.36 | +0.22 | +0.05 |
| called | bid | 10,254 | −0.016 ± 0.013 | −0.04 | +0.02 | +0.07 | +0.02 |
| stuck | uniform | 9,074 | +0.249 ± 0.013 | +0.45 | +0.25 | +0.15 | +0.03 |
| stuck | bid | 9,074 | −0.026 ± 0.013 | −0.03 | −0.02 | +0.02 | +0.01 |
| passed | uniform | 9,660 | +0.056 ± 0.012 | +0.11 | +0.05 | +0.03 | −0.00 |
| passed | bid | 9,660 | −0.003 ± 0.012 | −0.00 | −0.02 | −0.00 | −0.01 |
| never bid | uniform | 11,119 | −0.020 ± 0.009 | −0.04 | −0.03 | −0.01 | −0.00 |
| never bid | bid | 11,119 | +0.007 ± 0.009 | +0.02 | −0.01 | +0.00 | +0.00 |

The uniform rows match `play_calibration_20k` (+0.291 called, +0.262 stuck). A single
`w` per situation removes the excess at every stage of the hand to within about 0.07
trumps. The largest leftover is a slight under-correction for callers at tricks 7–9.

Refitting the weights with today's bidder (linear suit rule, `play_calibration_20k_linear`,
seeds 300,000–319,999) gives 2.83, 2.50, 1.25 and 0.82, so `TRUMP_WEIGHTS` (fitted with
the old `suit_strength` pick) is kept.

## c. Playouts: bid-world PIMC against plain PIMC (pilot)

`bid_worlds_pilot_400_w100`: deals 400,000–400,399 (fresh seeds), both seats bid with
`HeuristicAgent`, 100 worlds per decision. Each deal is played with bid-world PIMC as
non-dealer against uniform PIMC (`bu`), the reverse (`ub`) and uniform against uniform
(`uu`). Values are net points per deal, paired on the deal.

| Deals (who called) | Gain, either seat | as non-dealer | as dealer |
|---|---|---|---|
| all (400) | +0.015 ± 0.023 | +0.000 ± 0.044 | +0.030 ± 0.042 |
| dealer called (203) | −0.005 ± 0.031 | −0.054 ± 0.063 | +0.044 ± 0.061 |
| non-dealer called (197) | +0.036 ± 0.035 | +0.056 ± 0.061 | +0.015 ± 0.059 |

- No measurable gain yet. The either-seat gain `(bu − ub) / 2` has a per-deal SD of
  0.46; in only 10% of deals did the two playouts end differently.
- **For scale:** an SE of 0.010 needs about 2,200 deals (about 35 min on 10 cores
  without the `uu` baseline); an SE of 0.007, enough to tell +0.02 from zero, needs
  about 4,400 (about 70 min).
- Cost: 13 s per deal per core with three playouts (100 worlds); the weighted draw
  costs nothing noticeable next to the double-dummy solves.

## Reproduce

```bash
uv run --with tabulate python scripts/play_rules.py calibrate --run-id play_calibration_20k_linear
uv run --with tabulate python scripts/pimc_bid_worlds.py calibrate --n 2000 --start 320000 \
    --run-id bid_worlds_calibration_2k
uv run python scripts/pimc_bid_worlds.py versus --n 400 --start 400000 --baseline \
    --run-id bid_worlds_pilot_400_w100
uv run --with tabulate python scripts/pimc_bid_worlds.py analyse bid_worlds_pilot_400_w100
```

The calibrations take about 10 s each on 10 cores; the pilot about 9 min.
