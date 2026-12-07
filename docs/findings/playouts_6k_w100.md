# Call/pass rules under own-view play: `playouts_6k_w100`

The bid study ([bid_10k_w200.md](bid_10k_w200.md)) values each option by PIMC. It samples
the cards the bidder cannot see, then plays each sampled world out **double-dummy**: after
the bid, both players act as if every card were visible. This page measures how much that
assumption changes the call/pass rules. It plays the true deals out with players who see
only their own cards.

> **Since this was written** (2026-12-05) `HeuristicAgent` calls at a point count of 11
> or more. "The current agent" on this page is the old rule, call if `suit_strength` ≥ 6.0
> (`HeuristicAgent(call_rule="strength")`), which these runs' `heuristic_action` records.

**Method.** For seeds 0–5999 of `pilot_2k_w200+ext_8k_w200` (6,000 deals), the true deal
is played to the end twice, with `PIMCAgent` on both seats (100 sampled worlds per card
decision, each world solved double-dummy, the card with the best mean EV played):

- **call**: the non-dealer calls its `suit_strength` suit;
- **pass**: the non-dealer passes and the stuck dealer calls its `suit_strength` suit, as in
  the study's `pass_mode = "heuristic"`.

Each playout gives the non-dealer's net points. Every rule below calls the same
`suit_strength` suit, so a rule only decides *call or pass*. The rule is scored by the
playout result of its choice on each deal, and compared with the current agent deal by
deal (paired). For reference, each rule is also scored by the study's double-dummy EVs on
the same 6,000 deals, and the same two contracts are solved double-dummy on the *true*
deal.

± is a standard error across deals; n = 6,000 unless a table says otherwise.

## Caveats (read first)

- **PIMC play is not equilibrium play.** Neither player peeks, but each still plays as if
  the hidden cards would be revealed after its move (strategy fusion inside each
  decision), and neither reasons about what the other's play signals. This measures
  "double-dummy versus a realistic own-view player", not "versus optimal play". Measuring
  true hidden-information equilibrium (CFR, ISMCTS) is still open.
- **One playout per branch per deal.** Each value is a single hand, so per-deal values are
  very noisy (±1 to ±2 points). Means over thousands of deals are fine. Comparisons
  between rules are paired: a rule differs from the heuristic only on deals where their
  choices differ.
- **The playout oracle is not a ceiling.** "Call when the call playout beat the pass
  playout" picks the better of two noisy outcomes after seeing both. Its +0.67 is mostly
  luck that no rule could use. The useful oracle is the study's: call when the study says
  calling is better.
- **The dealer still picks by `suit_strength`** after a pass, as in the study. The
  bid study puts this dealer model about 0.05 too generous to passing. Both bots bid with
  `HeuristicAgent` here; only the play changes.
- **The count rules were fitted on these deals.** The point count and its threshold were
  fitted on all 10,000 study deals, these 6,000 included. The *study* columns are therefore
  slightly in-sample. The *playout* columns are not fitted to anything.
- **Run provenance.** The run started from `ac9ac20` with the then-uncommitted
  `PIMCAgent` and `run` code, identical to commit `04e05f7`. So the manifest records
  `git_dirty = true`. Wall time 8,350 s on 10 cores (about 13.9 s per deal on one core;
  the machine was shared for part of the run).

## a. Do the rules hold up? Yes, and the best threshold moves up by about one point

| Rule (all call the `suit_strength` suit) | Call rate | Playout EV | vs heuristic, playouts | vs heuristic, study |
|---|---|---|---|---|
| heuristic (current agent, strength ≥ 6.0) | 61.2% | +0.196 ± 0.017 | 0 | 0 |
| count ≥ 10 | 59.1% | +0.241 ± 0.017 | +0.045 ± 0.011 | +0.046 ± 0.004 |
| **count ≥ 11** | 53.1% | +0.249 ± 0.017 | **+0.053 ± 0.011** | +0.050 ± 0.004 |
| count ≥ 12 | 41.0% | +0.265 ± 0.018 | +0.069 ± 0.013 | +0.035 ± 0.005 |
| oracle (study: call if the study's gain > 0) | 52.2% | +0.341 ± 0.018 | +0.145 ± 0.013 | +0.155 ± 0.004 |
| oracle (playouts; see caveats) | 41.2% | +0.869 ± 0.015 | +0.673 ± 0.012 | −0.030 ± 0.006 |
| always call | 100% | +0.028 ± 0.018 | −0.168 ± 0.015 | −0.137 ± 0.006 |
| never call | 0% | +0.040 ± 0.019 | −0.156 ± 0.019 | −0.230 ± 0.008 |

The count is "3 per visible trump, +2 for the right bower, +2 per void in an off suit, −2
per trump on the opponent's face-up cards", in the `suit_strength` suit.

- **The point count beats the current agent under own-view play** by about as much as the
  study said. At 11: +0.053 ± 0.011 against +0.050 ± 0.004.
- **The study's per-deal verdicts carry over.** Calling exactly when the study says to
  gains +0.145 ± 0.013 in playouts, against +0.155 in the study. The double-dummy values
  rank hands well even where their absolute level is off (section b).
- **Never calling** is worth more than **always calling** in playouts (+0.040 against
  +0.028). In the study it was the other way round by 0.09. This is the first sign of the
  bias in section b.

Threshold sweep, paired against count ≥ 11:

| Call at | Call rate | vs 11, playouts | vs 11, study |
|---|---|---|---|
| 9 | 78.9% | −0.087 ± 0.012 | −0.052 ± 0.004 |
| 10 | 59.1% | −0.008 ± 0.005 | −0.004 ± 0.002 |
| **11** | 53.1% | 0 | 0 |
| 12 | 41.0% | +0.016 ± 0.009 | −0.015 ± 0.003 |
| 13 | 27.3% | −0.009 ± 0.012 | −0.061 ± 0.005 |
| 14 | 24.4% | −0.011 ± 0.013 | −0.072 ± 0.005 |
| 15 | 12.0% | −0.089 ± 0.015 | −0.156 ± 0.006 |

In the study, 12 is 0.015 ± 0.003 behind 11. In playouts it is 0.016 ± 0.009 *ahead*
(1.8 SE). Thresholds 11–14 are within noise of each other in playouts, and 10 is
slightly worse. So own-view play moves the best threshold up by about one point. **11
remains a safe choice, and 12 is at least as good in real play.** The study's advice to
lean aggressive (10) because of the dealer model does not survive. Calling below 10 costs
more in playouts than the study says.

## b. Size and direction of the double-dummy bias

All values are the non-dealer's net points per deal:

| Quantity | Mean ± SE |
|---|---|
| Call: playouts − study | −0.204 ± 0.016 |
| Pass: playouts − study | −0.098 ± 0.016 |
| **Gain of calling (call − pass)**, playouts | −0.012 ± 0.024 |
| Gain of calling, study (PIMC, double-dummy) | +0.094 ± 0.011 |
| Gain of calling, true deal solved double-dummy | +0.052 ± 0.024 |
| Gain, playouts − study (paired) | −0.106 ± 0.022 |
| **Gain, playouts − true-deal double-dummy** (same deal and contracts) | **−0.064 ± 0.017** |
| Gain, true-deal double-dummy − study (should be 0) | −0.042 ± 0.022 |

- **Own-view play makes calling worse for the non-dealer, and passing too, but calling
  about twice as much.** A non-dealer call loses 0.20 against the study's value. After a
  pass, the non-dealer as defender loses 0.10. In both branches the non-dealer leads to
  the first trick, where hidden information costs the most. This is likely, but this run
  does not test it.
- **Double-dummy play overstates the gain of calling by about 0.06–0.11 per deal.** The
  cleanest estimate compares each playout with the double-dummy solve of the same true
  deal and contract: −0.064 ± 0.017. Against the study's sampled values it is −0.106 ±
  0.022. The two differ by −0.042 ± 0.022, a term that is zero in expectation, so the gap
  is most likely noise.

By count total (n ≥ 30). "Gain" is call − pass. "P(call beats pass)" counts ties as not
beating, so it is lower than the study's P(call best) everywhere:

| Count | n | Playout gain | Study gain | True-deal DD gain | Playout − study | P(call beats pass), playouts | P(call best), study |
|---|---|---|---|---|---|---|---|
| 6 | 274 | −0.64 ± 0.11 | −0.68 ± 0.03 | −0.64 ± 0.12 | +0.04 ± 0.11 | 26% | 7% |
| 7 | 633 | −0.57 ± 0.07 | −0.58 ± 0.02 | −0.59 ± 0.07 | +0.01 ± 0.07 | 27% | 14% |
| 8 | 192 | −0.56 ± 0.14 | −0.36 ± 0.05 | −0.43 ± 0.15 | −0.20 ± 0.13 | 28% | 24% |
| 9 | 1,190 | −0.40 ± 0.06 | −0.24 ± 0.02 | −0.33 ± 0.05 | −0.16 ± 0.05 | 32% | 35% |
| 10 | 358 | −0.13 ± 0.09 | −0.07 ± 0.03 | −0.02 ± 0.09 | −0.06 ± 0.09 | 35% | 44% |
| 11 | 724 | −0.13 ± 0.07 | +0.12 ± 0.03 | +0.03 ± 0.07 | −0.26 ± 0.07 | 40% | 55% |
| 12 | 825 | +0.18 ± 0.06 | +0.33 ± 0.02 | +0.27 ± 0.06 | −0.15 ± 0.06 | 44% | 70% |
| 13 | 172 | +0.08 ± 0.14 | +0.40 ± 0.05 | +0.11 ± 0.13 | −0.32 ± 0.14 | 44% | 73% |
| 14 | 744 | +0.62 ± 0.06 | +0.68 ± 0.02 | +0.70 ± 0.06 | −0.05 ± 0.06 | 57% | 84% |
| 15 | 82 | +0.84 ± 0.16 | +0.81 ± 0.06 | +1.04 ± 0.16 | +0.03 ± 0.16 | 61% | 94% |
| 16 | 266 | +0.74 ± 0.10 | +0.88 ± 0.04 | +0.76 ± 0.10 | −0.15 ± 0.09 | 60% | 92% |
| 17 | 184 | +1.06 ± 0.11 | +1.10 ± 0.04 | +1.04 ± 0.11 | −0.04 ± 0.11 | 71% | 95% |
| 19 | 133 | +1.39 ± 0.11 | +1.22 ± 0.05 | +1.29 ± 0.12 | +0.17 ± 0.11 | 79% | 95% |

(Counts 4 and 5, n = 90 and 71, are in the script output: −0.77 and −1.25 in playouts.)

- **The bias is concentrated on marginal hands.** At counts 9–13 the playout gain is 0.15–0.3
  below the study's. At 6–7 and at 14 or more it is within noise of zero: weak hands lose
  and strong hands make, whoever can see what.
- **The break-even point moves from about 10.5 to about 11.5.** In the study the gain of
  calling turns positive between 10 and 11. In playouts it is still −0.13 ± 0.07 at 11 and
  +0.18 ± 0.06 at 12. That matches the threshold sweep in section a.

## c. What changes

- **The point count stands.** It beats the current agent by +0.05 to +0.07 per deal under
  own-view play, as it did under double-dummy play. Call at 11, or 12. The study's
  "aggressive 10" hedge should be dropped.
- **Double-dummy values overstate marginal calls** by about 0.15–0.3 points at counts
  9–13, and by 0.06–0.11 averaged over all hands. Read the "close" cells of the study's
  chart as leaning to pass.
- **Suit choice was not tested here.** Every rule called the `suit_strength` suit. The
  linear suit rule has since had the same check ([suit_rule_playouts.md](suit_rule_playouts.md)):
  its gains hold, with no measurable double-dummy bias.

## Reproduce

```bash
# about 14 s per deal on one core (100 worlds per card decision); resumes if interrupted
uv run python scripts/two_handed/playout_rules.py run --source pilot_2k_w200+ext_8k_w200 \
    --n 6000 --worlds 100 --workers 10 --run-id playouts_6k_w100
uv run --with tabulate python scripts/two_handed/playout_rules.py analyse playouts_6k_w100
```

`results/playouts_6k_w100/playouts.csv` has one row per deal: `seed`, `player`
(non-dealer seat), `suit` and `strength` (its `suit_strength` pick), `heuristic_calls`,
`call_net` / `call_tricks` (the call playout: the non-dealer's net points and the caller's
tricks), `pass_trump`, `pass_net` / `pass_tricks` (the pass playout), `dd_call` /
`dd_pass` (the same contracts solved double-dummy on the true deal) and `seconds`.
