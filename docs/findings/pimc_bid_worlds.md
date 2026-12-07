# PIMC with worlds conditioned on the bid

Priority 2 of [STATUS](../STATUS.md): `PIMCAgent` sampled the unseen cards uniformly,
ignoring what the opponent's call or pass says about their hand. This page measures an
option that weights each world by how the opponent bid.

## Caveats first

- **No measurable gain in play.** Over 4,400 held-out deals, bid-world PIMC beats plain
  PIMC by +0.003 ± 0.007 net points per deal (95% interval −0.011 to +0.017). It stays
  off by default for the bots.
- **The advice uses it** (since `feature/coach-bid-worlds`): the Hint panel, the coach
  and the reviews weight their play worlds by the bid, because their quoted figures
  move (section e) even though the best card does not.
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

## c. Playouts: bid-world PIMC against plain PIMC

Deals 400,000–404,399 (fresh seeds, held out from every fit), both seats bid with
`HeuristicAgent`, 100 worlds per decision. Each deal is played with bid-world PIMC as
non-dealer against uniform PIMC (`bu`) and the reverse (`ub`); the either-seat gain is
`(bu − ub) / 2` in net points per deal, paired on the deal. The pilot
(`bid_worlds_pilot_400_w100`, deals 400,000–400,399) also played uniform against uniform
(`uu`), which splits the gain by seat; the main run (`bid_worlds_4k_w100`, deals
400,400–404,399, approved by the owner after the pilot) did not.

| Deals (who called) | n | Gain, either seat |
|---|---|---|
| all | 4,400 | **+0.003 ± 0.007** |
| dealer called | 2,037 | −0.004 ± 0.010 |
| non-dealer called | 2,363 | +0.008 ± 0.009 |

| Run | n | Gain, either seat | as non-dealer | as dealer |
|---|---|---|---|---|
| pilot | 400 | +0.015 ± 0.023 | +0.000 ± 0.044 | +0.030 ± 0.042 |
| main | 4,000 | +0.001 ± 0.007 | | |

- **No gain.** The 95% interval, −0.011 to +0.017, rules out anything near the size of
  the play rules' parts (+0.02 to +0.25). For scale, PIMC beats the heuristic's play by
  +0.64.
- **Why so little:** in only 9% of deals did the two playouts end differently, so
  knowing the caller holds about 0.3 more trumps rarely changes PIMC's card. A likely
  reason (not measured): the best card is usually the same across the trump counts
  that matter, and late in the hand, where the exact cards decide most tricks, the
  excess is small (+0.05 at tricks 10–12).
- Per-deal SD of the gain 0.44. Cost: 9.5 s per deal per core for two playouts at 100
  worlds (about 64 min wall for 4,000 deals on 10 cores); the weighted draw costs
  nothing noticeable next to the double-dummy solves.

## d. Recommendation

- **Keep `worlds="uniform"` as the default** for the bot: conditioning costs nothing but
  buys nothing measurable in bot-against-bot play.
- **For the advice, use it** (decided by the owner 2026-12-06, measured in section e):
  the Hint panel and the coach quote PIMC's odds and EVs, and with bid worlds those rest
  on hands that hold the right number of trumps. The best card is the same, but against
  a caller the quoted EV drops by about 0.2 early in the hand. `advise` now defaults to
  `worlds="bid"`; the hosted bot stays uniform.
- Not tried: richer conditioning (the count rule's suit choice, aces and voids), or
  against people, whose bids may say more or less than the bot's.

## e. What changes in the advice

Does `advise` (the Hint panel, the coach and the reviews) say something different with
bid worlds? On 200 self-played deals (seeds 610000–610199, count bidder, rules-bot play,
`advice_bid_worlds_200`), every play decision with a choice (3,630) was analyzed from
the acting seat's view at the hint's 200 worlds, with uniform and with bid worlds on the
same seed. When worlds are sampled, the two models draw different worlds, so a second
uniform run on another seed gives the change that sampling noise alone makes.
Late in the hand the worlds are enumerated, so there is no noise.

| Worlds | Opponent | n | Best card changes | Noise alone | ΔEV of the uniform best | ΔP(make) |
|---|---|---|---|---|---|---|
| sampled (early) | called | 280 | 20.4% | 20.0% | −0.208 ± 0.010 | +0.069 |
| sampled | stuck | 294 | 24.8% | 25.2% | −0.207 ± 0.010 | +0.068 |
| sampled | passed | 280 | 25.0% | 23.6% | −0.055 ± 0.007 | −0.018 |
| sampled | never bid | 335 | 32.8% | 28.4% | −0.003 ± 0.006 | −0.001 |
| enumerated (late) | called | 605 | 0.5% | 0 | −0.057 ± 0.005 | +0.019 |
| enumerated | stuck | 596 | 1.0% | 0 | −0.065 ± 0.006 | +0.022 |
| enumerated | passed | 598 | 0.3% | 0 | −0.020 ± 0.002 | −0.007 |
| enumerated | never bid | 642 | 0.5% | 0 | +0.006 ± 0.001 | +0.002 |

ΔEV is the change in the advised player's expected net points for the card uniform
worlds rank best; ΔP(make) the change in the caller's chance to make it.

- **The best card hardly changes.** Early on, where worlds are sampled, it changes as
  often as a second uniform seed changes it (26.1% against 24.5% over all sampled
  decisions): those are close calls either way. Late, with every world counted, it
  changes in 0.6% of decisions.
- **The figures move, in one direction.** Against an opponent who called or was stuck,
  the quoted EV drops by about 0.21 points early in the hand and 0.06 late, and the
  caller's P(make) rises by about 7 points early: the uniform worlds gave the caller too
  few trumps, so they flattered the defender. Seed noise moves the same figures by
  about 0.09 on average but in no direction (mean −0.01). After a pass the shift is
  smaller (−0.06 early); if the opponent never bid, nil.
- So bid worlds keep the advice's choices and correct its numbers, chiefly when the
  opponent called, which is when a player most asks "can I still euchre them?".

## Reproduce

```bash
uv run --with tabulate python scripts/two_handed/play_rules.py calibrate --run-id play_calibration_20k_linear
uv run --with tabulate python scripts/two_handed/pimc_bid_worlds.py calibrate --n 2000 --start 320000 \
    --run-id bid_worlds_calibration_2k
uv run python scripts/two_handed/pimc_bid_worlds.py versus --n 400 --start 400000 --baseline \
    --run-id bid_worlds_pilot_400_w100
uv run python scripts/two_handed/pimc_bid_worlds.py versus --n 4000 --start 400400 \
    --run-id bid_worlds_4k_w100
uv run --with tabulate python scripts/two_handed/pimc_bid_worlds.py analyse \
    bid_worlds_pilot_400_w100+bid_worlds_4k_w100
```

Section e (about 8 min on 10 cores):

```bash
uv run python scripts/two_handed/advice_bid_worlds.py run --n 200 --start 610000 \
    --run-id advice_bid_worlds_200
uv run python scripts/two_handed/advice_bid_worlds.py analyse advice_bid_worlds_200
```

The calibrations take about 10 s each on 10 cores, the pilot about 9 min, the main run
about 64 min.
