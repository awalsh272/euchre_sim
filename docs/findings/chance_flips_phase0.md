# Chance flips, Phase 0: is the face-down model worth changing?

Phase 0 of the plan to stop treating face-down cards as known. Today's PIMC solves each
sampled world double-dummy, so both players act as if they knew what lies under every
face-up card. The plan had two candidate changes:

1. **Stratify over opponent hands**: go through all 495 opponent hands at the bid and
   sample only the face-down layouts, to cut sampling noise.
2. **Treat turn-ups as chance**: an expectiminimax solver
   ([chance.py](../../src/cardsim/games/euchre/two_handed/chance.py), `ChanceSolver`) with both
   hands known and each face-down card drawn at random when the rules reveal it.

This page measures whether either is worth building, and (section 4) whether cheaper
versions of change 2 are a usable middle ground. Raw outputs are in
`results/phase0/` (gitignored).

## Caveats (read first)

- **Regret is measured inside the chance model.** It is the expected points the
  clairvoyant card gives up, valued by `ChanceSolver`. Both methods still know the
  opponent's hand within each world, so strategy fusion over the 4 hand cards remains in
  both.
- **Positions come from `HeuristicAgent` play** (bid and play), stopped at T tricks left;
  odd seeds stop with one card led. Positions with one legal card or no face-down card left
  are dropped, so n is below the seeds tried.
- **Layouts are enumerated up to 120 per opponent hand** (5 hidden cards or fewer), and
  120 are sampled beyond that, so a few clairvoyant values at T = 7–8 carry sampling
  noise.
- **Timings are the pure-Python reference solver** on 10 cores shared by both runs. A
  compiled solver would be much faster; the ratios between rows are what matter.

## 1. Where does the bid-value spread come from?

`scripts/two_handed/chance_variance.py`: 200 deals, the non-dealer's view, 40 opponent hands × 8
face-down layouts each, every world solved for the four calls and a pass (heuristic
dealer). One-way variance split per option (means across deals, points²):

| Option | Between hands | Between layouts | Hand share | SE today (200 worlds) | SE stratified (495 × 1) | Equal-cost gain |
|---|---|---|---|---|---|---|
| clubs | 0.246 | 1.096 | 18% | 0.085 | 0.050 | 1.22 |
| diamonds | 0.261 | 1.165 | 18% | 0.090 | 0.051 | 1.22 |
| hearts | 0.276 | 1.180 | 19% | 0.090 | 0.052 | 1.23 |
| spades | 0.253 | 1.151 | 18% | 0.089 | 0.051 | 1.22 |
| pass | 0.374 | 1.256 | 23% | 0.095 | 0.053 | 1.30 |
| best call − pass | 0.554 | 2.130 | 21% | 0.114 | 0.066 | 1.26 |

SE columns are medians across deals. "Equal-cost gain" is how much smaller the variance is
with stratification for the same number of solves.

**About 80% of the uncertainty in a bid's value comes from the face-down layout, not the
opponent's hand.** Going through all 495 hands only gains about 1.25× over plain sampling
at the same cost. The stratified SE is lower mainly because it uses 495 solves instead of
200. Change 1 is not worth building on its own: sampling more worlds gives almost the same
gain with no new code.

This also explains why chance matters. Most of what a bidder does not know is what is
under the stacks, and that is exactly what double-dummy play pretends both players know.

## 2. Does treating turn-ups as chance change the card played?

`scripts/two_handed/chance_endgames.py`: at each position the player to act is analysed from their
own view, over every opponent hand that fits it, by both methods.

| Tricks left | n | Hidden cards (mean) | Opp. hands (mean) | Card changes | Regret per decision | Max regret | Bias of chosen card's value |
|---|---|---|---|---|---|---|---|
| 4 | 151 | 1.9 | 2.0 | 0.0% | 0.000 | 0.000 | −0.003 ± 0.003 |
| 5 | 160 | 2.3 | 3.2 | 0.0% | 0.000 | 0.000 | −0.002 ± 0.003 |
| 6 | 165 | 2.9 | 5.2 | 3.6% ± 1.5% | 0.003 ± 0.001 | 0.125 | +0.002 ± 0.004 |
| 7 | 169 | 3.7 | 10.1 | 7.1% ± 2.0% | 0.006 ± 0.002 | 0.300 | −0.011 ± 0.005 |
| 8 | 38 | 4.5 | 21.6 | 7.9% ± 4.4% (too few) | 0.002 ± 0.001 | 0.043 | −0.001 ± 0.010 |

"Card changes" is the share of decisions where today's best card is worse under the
chance model. Regret is in points per decision. Bias is the clairvoyant value minus the
chance value of the chance-best card.

- With 2 or fewer hidden cards the two models never disagree.
- From 6 tricks left, today's card is wrong in about **4–8% of decisions**. It costs about
  **0.003–0.006 points per decision** on average, with single decisions losing up to 0.3.
- There is **no systematic bias in the values**: knowing the turn-ups does not
  consistently flatter either side late in the hand. Clairvoyance helps the caller and the
  defender about equally.

For scale, the point count in [bid_10k_w200.md](bid_10k_w200.md) gained 0.048 per deal.
Five or so decisions with 6–8 tricks left at about 0.004 each come to about 0.02 points
per hand. That is real but small, and it is only the late part of the hand. Earlier
decisions, with more hidden cards, could not be measured (section 3).

## 3. How fast is the chance solver?

Cost per opponent hand, pure Python:

| Tricks left | Median s per hand | 90th percentile | Positions searched per hand (median) |
|---|---|---|---|
| 4 | 0.0004 | 0.0008 | 43 |
| 5 | 0.0035 | 0.016 | 207 |
| 6 | 0.033 | 0.12 | 1,033 |
| 7 | 0.28 | 0.90 | 6,887 |
| 8 | 2.1 | 8.7 | 40,553 |

The cost grows about **6–8× per extra trick**; a double-dummy solve of a whole hand takes
2.5 ms. Extrapolating from 8 to 12 tricks left gives
about 2 s × 7⁴ ≈ 80 minutes per opponent hand in Python. Even a 100× faster compiled
version would take about a minute per hand, times 495 hands, for one bid. **An exact
chance solve at the bid is out of reach**; a compiled solver is practical for play from
about 8 tricks left on.

## 4. Cheaper face-down models

`scripts/two_handed/chance_variants.py` compares cheaper versions of `ChanceSolver` with the exact one
on the same positions and opponent hands:

- **k0, k1, k2** (`chance_depth=k`): the next k turn-ups are left to chance. After that,
  both players are taken to know the rest, averaged over 12 double-dummy layouts.
- **m2, m3** (`chance_samples=m`): every turn-up is left to chance, but only m random
  cards are tried at each.

Regret per decision in points, valued by the exact solver, with the share of decisions
where the method picks a worse card in brackets:

| Tricks left | n | Today (DD) | k0 | k1 | k2 | m2 | m3 |
|---|---|---|---|---|---|---|---|
| 6 | 165 | 0.003 ± 0.002 [4%] | 0.004 ± 0.002 [5%] | 0.000 [0%] | 0.000 [0%] | 0.008 ± 0.003 [7%] | 0.001 ± 0.001 [2%] |
| 7 | 169 | 0.006 ± 0.002 [7%] | 0.011 ± 0.004 [10%] | 0.004 ± 0.003 [2%] | 0.000 [0%] | 0.021 ± 0.006 [13%] | 0.003 ± 0.001 [6%] |
| 8 | 47 | 0.002 ± 0.001 [6%] | 0.009 ± 0.005 [17%] | 0.002 ± 0.002 [2%] | 0.001 ± 0.001 [6%] | 0.024 ± 0.009 [28%] | 0.003 ± 0.002 [6%] |
| 9 | 35 | 0.003 ± 0.001 [14%] | 0.013 ± 0.006 [26%] | 0.010 ± 0.003 [29%] | 0.002 ± 0.002 [6%] | 0.016 ± 0.006 [31%] | 0.008 ± 0.004 [17%] |

T = 9 uses 4 sampled opponent hands per position (all hands for T ≤ 8). n at T = 8–9
is small. Seconds per opponent hand (median), pure Python:

| Tricks left | Today (DD) | k0 | k1 | k2 | m2 | m3 | Exact |
|---|---|---|---|---|---|---|---|
| 6 | 0.001 | 0.007 | 0.021 | 0.027 | 0.019 | 0.021 | 0.022 |
| 7 | 0.007 | 0.022 | 0.13 | 0.24 | 0.14 | 0.17 | 0.18 |
| 8 | 0.046 | 0.066 | 0.63 | 1.7 | 1.1 | 1.2 | 1.3 |
| 9 | 0.29 | 0.18 | 2.3 | 15 | 8.7 | 9.6 | 11 |
| 10 (n = 17, 2 hands) | 0.90 | 0.66 | 12.5 | 114 | — | 108 | — |

The DD column enumerates up to 120 layouts per hand, so it is not one 2.5 ms solve.

- **None of the cheap models beats today's method reliably.** k1 helps at 6–7 tricks left
  but is worse by 9. k2 matches today at 8–9 tricks left at about 50× the cost. m2's
  sampling noise costs more than clairvoyance does. m3 is about today's level.
- **k0 is worse than today's method.** It values a card that turns something up with the
  "both players know everything from now on" model, and a card that doesn't with honest
  play, so the comparison between them is skewed (a horizon effect). Of k0's 33 wrong
  cards at 6–8 tricks left, 14 wrongly play a card with a face-down card under it, against
  5 of 21 for today's method. Today's method is wrong the same way for every card, so its
  error largely cancels.
- **The approximations don't break the cost growth.** k1 still grows about 5× per trick
  and k2 and m3 about 7–8×, close to the exact solver. The cost is the play tree itself:
  with expected points instead of trick counts, the search has no threshold pruning,
  unlike the double-dummy solver.

## Conclusions

- **Drop change 1** (stratify over hands): about 1.25× efficiency. The noise is in the
  face-down layouts.
- **Today's face-down model costs little where it can be measured.** From 6 to 9 tricks
  left it picks a worse card in 4–14% of decisions, at about 0.002–0.006 points each, with
  no bias in reported values.
- **No cheaper honest model beats it** (section 4): each one either loses more to its own
  approximation than clairvoyance costs, or costs about as much as the exact solve.
- **Recommendation: keep double-dummy PIMC** and record the face-down model as a known,
  measured bias. The early hand and the bid remain unmeasured: an exact solve there is out
  of reach, and the cheap models are not accurate enough to stand in for it.
- If this is revisited, the lever is the search, not the chance model: expectiminimax
  with alpha-beta-style pruning on chance nodes (Star1/Star2), using the −2 to +2 score
  range, compiled with numba. Whether that reaches 10–12 tricks left is unknown.

## Reproduce

```bash
uv run python scripts/two_handed/chance_variance.py --deals 200 --hands 40 --layouts 8 --jobs 10 \
    --out results/phase0/variance_200.json
uv run python scripts/two_handed/chance_endgames.py --tricks 4 5 6 7 --positions 200 --jobs 10 \
    --out results/phase0/endgames_4to7.json
uv run python scripts/two_handed/chance_endgames.py --tricks 8 --positions 50 --jobs 10 \
    --out results/phase0/endgames_8.json
uv run python scripts/two_handed/chance_variants.py --tricks 6 7 --positions 200 --exact --jobs 10 \
    --out results/phase0/variants_67.json
uv run python scripts/two_handed/chance_variants.py --tricks 8 --positions 60 --exact --jobs 10 \
    --out results/phase0/variants_8.json
uv run python scripts/two_handed/chance_variants.py --tricks 9 --positions 40 --max-hands 4 --exact \
    --jobs 10 --out results/phase0/variants_9.json
uv run python scripts/two_handed/chance_variants.py --tricks 10 --positions 20 --max-hands 2 \
    --methods dd k0 k1 k2 m3 --jobs 10 --out results/phase0/variants_10.json
```

Seeds start at 0 for every run. The solver is checked
against a brute-force expectiminimax built from the game rules in
[tests/two_handed/test_chance.py](../../tests/two_handed/test_chance.py).
