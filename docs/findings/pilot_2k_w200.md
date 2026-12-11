# Pilot bidding study: pilot_2k_w200

Run: `cardsim study --n 2000 --samples 200 --seed 0` with configs/two_handed_euchre.toml. 4000 records (2000 deals x {non_dealer, dealer_stuck}). pass_mode=heuristic, 200 sampled worlds per option (world_mode=sample on every row), numba backend, 10 workers. **Wall time 2348.9 s (~39 min)**, which is longer than the ~15 min estimate. git_sha be575cc, clean tree.

Reproduce: `uv run --with tabulate python scripts/two_handed/analyse_bid_study.py pilot_2k_w200` (prints every table in this report and a few more).

The ± values are standard errors across deals. They include PIMC noise but not model bias.

## Caveats (read first)
- **Heuristic pass value.** `ev_pass` assumes the stuck dealer chooses trump with `suit_strength`. A perfect-suit dealer is worth about 0.09 pts more to the dealer (see e), so passing is **overstated** by up to about 0.09 on average. Call rates and the best threshold below are therefore biased toward passing, and the true optimum is probably a little *below* the measured one.
- **Strategy fusion / double-dummy play** after the bid overstates play quality for both sides. The direction of the bias on call vs pass is unclear.
- **Winner's curse.** `best_action`/`best_ev` is an argmax over 5 noisy estimates (per-option SE about 0.09), so `best_ev` is biased upward. Every "EV lost vs best_action" figure is therefore inflated by a common amount. Differences *between* policies are unbiased.
- **Sample size.** 2000 deals per role. Some feature cells are small, and n is shown in every table.

## a. Overall per role
| role | n | call rate | mean best_ev | mean best_call_ev | P(make) | P(march) | P(euchred) | tricks |
|---|---|---|---|---|---|---|---|---|
| non_dealer | 2000 | 0.544 ± 0.011 | 0.541 ± 0.014 | 0.298 ± 0.015 | 0.763 | 0.008 | 0.237 | 7.75 |
| dealer_stuck | 2000 | 1 (forced) | -0.049 ± 0.017 | -0.049 ± 0.017 | 0.649 | 0.003 | 0.351 | 7.14 |

The P(make), P(march), P(euchred) and tricks columns are for the best call (SE about 0.005 on the probabilities).

- non_dealer best_action: pass 912 (45.6%), spades 290, diamonds 286, clubs 265, hearts 247.
- dealer_stuck best_action: diamonds 525, spades 514, clubs 489, hearts 472.
- Non-dealer pass option (dealer as caller): ev_pass = 0.140 ± 0.017 to the non-dealer. The dealer's P(make) is 0.619 and P(euchred) is 0.381.
- When calling is best (n=1088), the best call averages EV 0.561, P(make) 0.850 and P(euchred) 0.150.
- Marches are very rare (under 1%), so EV is driven by make vs euchre (+1 vs -2). Break-even P(make) is about 2/3.
- Heuristic (t=6.0) agrees with best_action on 62.7% of non-dealer rows (mean EV lost 0.171) and on 73.4% of stuck-dealer rows (lost 0.088).

## b. Non-dealer call vs pass by features of the best_call suit
Gain = ev_<best_call> - ev_pass. The column labelled `se ` is the SE of the gain.

### By visible trump count
|   bc_trumps |       n |   P(call best) |    se |   mean ev(best_call)-ev(pass) |   se  |   mean ev_best_call |   mean ev_pass |
|------------:|--------:|---------------:|------:|------------------------------:|------:|--------------------:|---------------:|
|       1.000 |   5.000 |          0.200 | 0.200 |                        -0.805 | 0.238 |              -0.617 |          0.188 |
|       2.000 | 238.000 |          0.189 | 0.025 |                        -0.465 | 0.034 |              -0.323 |          0.142 |
|       3.000 | 898.000 |          0.419 | 0.016 |                        -0.090 | 0.021 |               0.170 |          0.260 |
|       4.000 | 710.000 |          0.745 | 0.016 |                         0.501 | 0.026 |               0.564 |          0.063 |
|       5.000 | 139.000 |          0.914 | 0.024 |                         1.031 | 0.056 |               0.808 |         -0.223 |
|       6.000 |  10.000 |          1.000 | 0.000 |                         1.292 | 0.171 |               0.956 |         -0.337 |

### By bower holding
| bower      |       n |   P(call best) |    se |   mean ev(best_call)-ev(pass) |   se  |   mean ev_best_call |   mean ev_pass |
|:-----------|--------:|---------------:|------:|------------------------------:|------:|--------------------:|---------------:|
| both       | 396.000 |          0.732 | 0.022 |                         0.619 | 0.043 |               0.818 |          0.199 |
| left only  | 422.000 |          0.493 | 0.024 |                         0.017 | 0.034 |               0.247 |          0.230 |
| none       | 408.000 |          0.304 | 0.023 |                        -0.236 | 0.028 |              -0.318 |         -0.083 |
| right only | 774.000 |          0.602 | 0.018 |                         0.206 | 0.026 |               0.383 |          0.177 |

### By off-suit aces
|   bc_off_aces |       n |   P(call best) |    se |   mean ev(best_call)-ev(pass) |   se  |   mean ev_best_call |   mean ev_pass |
|--------------:|--------:|---------------:|------:|------------------------------:|------:|--------------------:|---------------:|
|         0.000 | 586.000 |          0.563 | 0.021 |                         0.229 | 0.033 |               0.002 |         -0.227 |
|         1.000 | 994.000 |          0.573 | 0.016 |                         0.205 | 0.025 |               0.362 |          0.157 |
|         2.000 | 377.000 |          0.464 | 0.026 |                        -0.028 | 0.036 |               0.537 |          0.565 |
|         3.000 |  43.000 |          0.302 | 0.071 |                        -0.267 | 0.096 |               0.738 |          1.005 |
Off-aces raise the value of *passing* (ev_pass 0.57 with 2 aces, 1.00 with 3) faster than they raise the value of calling, because they are strong defensive cards against the dealer.

### By opponent's face-up trumps
|   bc_opp_trumps |       n |   P(call best) |    se |   mean ev(best_call)-ev(pass) |   se  |   mean ev_best_call |   mean ev_pass |
|----------------:|--------:|---------------:|------:|------------------------------:|------:|--------------------:|---------------:|
|           0.000 | 870.000 |          0.662 | 0.016 |                         0.348 | 0.026 |               0.415 |          0.066 |
|           1.000 | 906.000 |          0.503 | 0.017 |                         0.095 | 0.025 |               0.263 |          0.168 |
|           2.000 | 213.000 |          0.263 | 0.030 |                        -0.306 | 0.046 |              -0.017 |          0.290 |
|           3.000 |  11.000 |          0.000 | 0.000 |                        -0.738 | 0.121 |              -0.085 |          0.653 |

### Trumps x bower: P(call is best), then n, then mean gain
|   bc_trumps |    both |   left only |    none |   right only |
|------------:|--------:|------------:|--------:|-------------:|
|       1.000 | nan     |       0.000 |   0.000 |        1.000 |
|       2.000 |   0.000 |       0.100 |   0.110 |        0.306 |
|       3.000 |   0.505 |       0.351 |   0.293 |        0.491 |
|       4.000 |   0.784 |       0.634 |   0.597 |        0.844 |
|       5.000 |   0.938 |       0.750 |   1.000 |        1.000 |
|       6.000 |   1.000 |       1.000 | nan     |        1.000 |

|   bc_trumps |   both |   left only |   none |   right only |
|------------:|-------:|------------:|-------:|-------------:|
|           1 |    nan |           1 |      3 |            1 |
|           2 |      2 |          20 |    118 |           98 |
|           3 |    109 |         185 |    205 |          399 |
|           4 |    213 |         183 |     77 |          237 |
|           5 |     65 |          32 |      5 |           37 |
|           6 |      7 |           1 |    nan |            2 |

### trumps x bower (mean ev_best_call - ev_pass)
|   bc_trumps |    both |   left only |    none |   right only |
|------------:|--------:|------------:|--------:|-------------:|
|       1.000 | nan     |      -0.625 |  -1.150 |        0.050 |
|       2.000 |  -1.172 |      -0.630 |  -0.552 |       -0.312 |
|       3.000 |   0.091 |      -0.235 |  -0.231 |       -0.001 |
|       4.000 |   0.729 |       0.269 |   0.194 |        0.575 |
|       5.000 |   1.125 |       0.452 |   0.951 |        1.376 |
|       6.000 |   1.334 |       0.515 | nan     |        1.532 |

The boundary is at 3 visible trumps. With 3 trumps calling is roughly break-even (right or both bowers: gain about 0 to +0.09; left only or none: about -0.23). With 4 or more trumps calling is clearly right in every bower class. With 2 trumps passing is right.

### Simple rules
`bc` evaluates the rule on the row's best_call suit, which is an oracle suit choice and isolates the call/pass decision. `mt` uses the suit with the most visible trumps (ties broken by strength), which is implementable. "agree (exact action)" means the rule picks exactly best_action. EV lost = best_ev - rule value (inflated by the winner's curse, so compare across rows).
| rule                  |   call rate |   agree (exact action) |   agree (call/pass) |   mean value |   mean EV lost |   se lost |
|:----------------------|------------:|-----------------------:|--------------------:|-------------:|---------------:|----------:|
| bc: trumps>=4         |       0.429 |                  0.693 |               0.693 |        0.395 |          0.145 |     0.007 |
| bc: trumps>=4 & bower |       0.389 |                  0.682 |               0.682 |        0.386 |          0.155 |     0.007 |
| mt: trumps>=4         |       0.495 |                  0.647 |               0.706 |        0.382 |          0.158 |     0.007 |
| mt: trumps>=4 & bower |       0.432 |                  0.642 |               0.685 |        0.373 |          0.167 |     0.007 |
| bc: trumps>=3 & bower |       0.735 |                  0.652 |               0.652 |        0.369 |          0.172 |     0.007 |
| bc: trumps>=3 & right |       0.534 |                  0.646 |               0.646 |        0.358 |          0.182 |     0.007 |
| bc: trumps>=3         |       0.878 |                  0.620 |               0.620 |        0.355 |          0.186 |     0.007 |
| bc: trumps>=4 & right |       0.281 |                  0.649 |               0.649 |        0.354 |          0.187 |     0.008 |
| bc: trumps>=2 & bower |       0.795 |                  0.624 |               0.624 |        0.346 |          0.195 |     0.007 |
| bc: trumps>=2 & right |       0.585 |                  0.626 |               0.626 |        0.342 |          0.199 |     0.008 |
| mt: trumps>=2 & bower |       0.751 |                  0.561 |               0.630 |        0.310 |          0.231 |     0.008 |
| mt: trumps>=3 & bower |       0.751 |                  0.561 |               0.630 |        0.310 |          0.231 |     0.008 |
| bc: trumps>=2         |       0.998 |                  0.545 |               0.545 |        0.300 |          0.241 |     0.008 |
| always call best_call |       1.000 |                  0.544 |               0.544 |        0.298 |          0.243 |     0.008 |
| mt: trumps>=5         |       0.082 |                  0.517 |               0.523 |        0.226 |          0.315 |     0.010 |
| mt: trumps>=5 & bower |       0.079 |                  0.515 |               0.521 |        0.224 |          0.317 |     0.010 |
| mt: trumps>=3         |       0.984 |                  0.458 |               0.559 |        0.222 |          0.319 |     0.010 |
| bc: trumps>=5         |       0.074 |                  0.518 |               0.518 |        0.218 |          0.323 |     0.011 |
| bc: trumps>=5 & bower |       0.072 |                  0.516 |               0.516 |        0.215 |          0.325 |     0.011 |
| mt: trumps>=2         |       1.000 |                  0.443 |               0.544 |        0.209 |          0.332 |     0.010 |
| bc: trumps>=5 & right |       0.056 |                  0.507 |               0.507 |        0.208 |          0.333 |     0.011 |
| bc: trumps>=6         |       0.005 |                  0.461 |               0.461 |        0.146 |          0.395 |     0.012 |
| bc: trumps>=6 & bower |       0.005 |                  0.461 |               0.461 |        0.146 |          0.395 |     0.012 |
| mt: trumps>=6         |       0.005 |                  0.461 |               0.461 |        0.146 |          0.395 |     0.012 |
| mt: trumps>=6 & bower |       0.005 |                  0.461 |               0.461 |        0.146 |          0.395 |     0.012 |
| bc: trumps>=6 & right |       0.004 |                  0.461 |               0.461 |        0.146 |          0.395 |     0.012 |
| always pass           |       0.000 |                  0.456 |               0.456 |        0.140 |          0.401 |     0.012 |

- The best simple count rule is **"call with >= 4 visible trumps"**. With the oracle suit it agrees with best_action 69.3% of the time and loses 0.145 ± 0.007. With the implementable most-trumps suit it agrees 64.7% (70.6% on the call/pass decision alone) and loses 0.158.
- Adding "including a bower" to the >=4 rule makes it slightly worse (0.155 / 0.167). At 4 trumps calling is right even without a bower (P(call best) 0.60, gain +0.19).
- At 3 trumps, requiring a bower helps (0.172 vs 0.186 lost), but ">=3 + bower" is still worse than ">=4".
- The implementable ">=4 trumps" rule (0.158 lost) is close to the strength-threshold heuristic at t=6.0 (0.171 lost). The difference is about 0.013 and was not paired-tested.

## c. Suit choice: best_call == best_strength_suit
| role | agree | EV lost overall | rows where they differ | EV lost when different (mean / median) |
|---|---|---|---|---|
| non_dealer | 0.758 ± 0.010 | 0.070 ± 0.004 | 484 | 0.287 ± 0.013 / 0.195 |
| dealer_stuck | 0.734 ± 0.010 | 0.088 ± 0.005 | 532 | 0.331 ± 0.013 / 0.240 |

In about half of the rows where the two suits differ, the gap exceeds 2 combined per-option SEs. This ignores the positive correlation from shared worlds, so the test is conservative. Some disagreements are noise, but `suit_strength` still mis-picks the suit in roughly 12-13% of hands at a real cost.

## d. call_threshold calibration (non-dealer)
Policy: call best_strength_suit if best_strength >= t, otherwise pass. The row value is ev_<best_strength_suit> or ev_pass. The diff is paired against the best threshold.
|      t |   call rate |   mean value |   se(value) |   diff vs best |   se(diff) |   agree best_action |   loss vs best_ev |
|-------:|------------:|-------------:|------------:|---------------:|-----------:|--------------------:|------------------:|
|  3.000 |       0.977 |        0.248 |       0.016 |         -0.121 |      0.009 |               0.474 |             0.292 |
|  3.250 |       0.971 |        0.253 |       0.015 |         -0.117 |      0.009 |               0.479 |             0.288 |
|  3.500 |       0.960 |        0.261 |       0.015 |         -0.108 |      0.009 |               0.488 |             0.279 |
|  3.750 |       0.946 |        0.270 |       0.015 |         -0.100 |      0.009 |               0.501 |             0.270 |
|  4.000 |       0.927 |        0.281 |       0.015 |         -0.088 |      0.009 |               0.516 |             0.259 |
|  4.250 |       0.900 |        0.297 |       0.014 |         -0.073 |      0.008 |               0.535 |             0.244 |
|  4.500 |       0.875 |        0.309 |       0.014 |         -0.060 |      0.008 |               0.553 |             0.231 |
|  4.750 |       0.837 |        0.324 |       0.014 |         -0.046 |      0.007 |               0.567 |             0.217 |
|  5.000 |       0.809 |        0.331 |       0.014 |         -0.039 |      0.007 |               0.577 |             0.210 |
|  5.250 |       0.759 |        0.344 |       0.014 |         -0.026 |      0.006 |               0.592 |             0.197 |
|  5.500 |       0.713 |        0.357 |       0.014 |         -0.013 |      0.005 |               0.607 |             0.184 |
|  5.750 |       0.642 |        0.365 |       0.014 |         -0.005 |      0.003 |               0.619 |             0.176 |
|  6.000 |       0.607 |        0.370 |       0.014 |          0.000 |      0.000 |               0.627 |             0.171 |
|  6.250 |       0.544 |        0.367 |       0.014 |         -0.002 |      0.004 |               0.632 |             0.173 |
|  6.500 |       0.508 |        0.368 |       0.014 |         -0.002 |      0.005 |               0.634 |             0.173 |
|  6.750 |       0.448 |        0.355 |       0.015 |         -0.015 |      0.006 |               0.624 |             0.185 |
|  7.000 |       0.405 |        0.350 |       0.015 |         -0.019 |      0.007 |               0.616 |             0.190 |
|  7.250 |       0.345 |        0.337 |       0.015 |         -0.033 |      0.008 |               0.601 |             0.204 |
|  7.500 |       0.307 |        0.327 |       0.016 |         -0.043 |      0.009 |               0.591 |             0.214 |
|  7.750 |       0.251 |        0.309 |       0.016 |         -0.061 |      0.010 |               0.574 |             0.232 |
|  8.000 |       0.219 |        0.291 |       0.016 |         -0.078 |      0.011 |               0.560 |             0.249 |
|  8.250 |       0.179 |        0.268 |       0.016 |         -0.101 |      0.011 |               0.540 |             0.272 |
|  8.500 |       0.148 |        0.252 |       0.016 |         -0.118 |      0.012 |               0.530 |             0.289 |
|  8.750 |       0.117 |        0.235 |       0.017 |         -0.135 |      0.012 |               0.520 |             0.306 |
|  9.000 |       0.105 |        0.228 |       0.017 |         -0.142 |      0.012 |               0.514 |             0.313 |
|  9.250 |       0.086 |        0.215 |       0.017 |         -0.155 |      0.013 |               0.506 |             0.326 |
|  9.500 |       0.067 |        0.197 |       0.017 |         -0.172 |      0.013 |               0.494 |             0.343 |
|  9.750 |       0.045 |        0.179 |       0.017 |         -0.191 |      0.013 |               0.482 |             0.362 |
| 10.000 |       0.036 |        0.173 |       0.017 |         -0.196 |      0.014 |               0.479 |             0.367 |

- **The best threshold is t = 6.0, which equals the current default.** Mean value is 0.370 ± 0.014 and the call rate is 60.7%.
- Thresholds 5.75 through 6.5 all lie within 2 paired SEs of the best (diffs of 0.002-0.005, SE 0.003-0.005). The curve is flat on [5.75, 6.5] and falls off by about 0.02 per 0.5 outside that band. It costs 0.04 at t=5.0 or 7.5 and 0.12 at t=3.0 or 8.5.
- Bootstrap argmax over deals (B=2000): median 6.0, 95% interval [5.75, 6.5]. The split-half argmaxes were 6.0 and 6.5.
- Agreement with best_action peaks at about 63% (t=6.25-6.5), so the threshold policy still differs from PIMC on about a third of hands. Much of that comes from suit choice (c) and from features `suit_strength` misweights, such as off-aces favouring pass.
- Bias note: because the pass value is overstated (heuristic dealer), the true best t is probably at or slightly *below* 6.0. Recommendation: **keep 6.0 (plausible range 5.75-6.5)**.

## e. Dealer stuck
- The best_strength_suit matches best_call 73.4% of the time. Calling it gives -0.137 ± 0.018 (lost 0.088 ± 0.005).
- The most-trumps suit (ties by strength) matches 72.0% and gives -0.156 ± 0.019 (lost 0.108 ± 0.006).
- **best_strength_suit beats most-trumps by 0.0195 ± 0.0042** (paired, z about 4.6). The two pick different suits on only 9.9% of rows.
- The oracle best call is -0.049 ± 0.017: a stuck dealer is roughly break-even with perfect suit choice.

Stuck dealer by trump count of the best call:
|   bc_trumps |       n |   mean best_call_ev |   p_make |   p_euchred |
|------------:|--------:|--------------------:|---------:|------------:|
|       1.000 |   3.000 |              -0.583 |    0.472 |       0.528 |
|       2.000 | 204.000 |              -0.758 |    0.414 |       0.586 |
|       3.000 | 962.000 |              -0.251 |    0.582 |       0.418 |
|       4.000 | 673.000 |               0.301 |    0.765 |       0.235 |
|       5.000 | 149.000 |               0.601 |    0.865 |       0.135 |
|       6.000 |   8.000 |               0.927 |    0.970 |       0.030 |
|       7.000 |   1.000 |               1.045 |    1.000 |       0.000 |

## f. Sanity checks
- NaNs appear only in the pass columns of dealer_stuck rows (2000 of each), as expected. No other NaNs.
- best_call_ev equals ev_<best_call> exactly, and best_ev = max(best_call_ev, ev_pass) exactly. Recomputing heuristic_action from best_strength >= 6.0 matches 100%. p_make + p_euchred = 1 everywhere, and p_march <= p_make everywhere.
- **Cross-check of the pass model.** non_dealer and dealer_stuck rows of the same deal are scored from different seats. The non-dealer's ev_pass and the negated stuck dealer's ev_<best_strength_suit> differ by 0.003 ± 0.015 on average (correlation 0.62 per deal, worlds sampled independently). The two parts of the pipeline are consistent.
- best_ev distribution: non_dealer mean 0.54, sd 0.62, range [-1.10, 2.00], median 0.65. dealer_stuck mean -0.05, sd 0.78, range [-1.99, 1.28].
- Per-option EV SE (200 worlds): median about 0.085-0.095, 90th percentile about 0.106.
- **Are 200 worlds enough?** The median |ev_best_call - ev_pass| is 0.58, a median z of about 4.7 (without the paired-world correlation). 77% of non-dealer rows separate call from pass at more than 2 SE, and 11.5% are within 1 SE.
  - For aggregate questions such as the threshold curve or feature tables, the 2000-deal sample is the binding constraint, not world count.
  - For per-hand labels near the 3-trump boundary, about a quarter of the labels are noise-dominated. More worlds (or paired-world SEs) would sharpen best_action there.

## g. How much does the dealer model matter? (pass-mode bracket)

The value of passing depends on how the dealer picks trump once stuck. The same deals
(same seed, 200 worlds) were re-run with the other two dealer models:

- `pilot_2k_w200_omni`: all 2000 deals with `pass_mode=omniscient`, a dealer who sees every card. The call EVs are identical to the pilot row for row, so only the pass value differs.
- `pilot_300_w200_nested`: the first 300 deals with `pass_mode=nested` and 20 inner worlds, a dealer who runs PIMC from their own view. This is the realistic model. It draws its worlds in a different order, so its call EVs differ by noise only.

Reproduce: `uv run python scripts/two_handed/compare_pass_modes.py pilot_2k_w200 pilot_2k_w200_omni pilot_300_w200_nested`.

On the 300 common deals:

| dealer model | ev_pass (to non-dealer) | call is best | best call_threshold (flat range) |
|---|---|---|---|
| heuristic (visible strength) | 0.138 ± 0.040 | 53.0% | 6.5 (6.25–6.5) |
| **nested (own-view PIMC)** | **0.085 ± 0.040** | **55.3%** | **5.5 (5.5–6.5)** |
| omniscient (sees all) | −0.316 ± 0.037 | 82.7% | 4.25 (3.0–4.75) |

- Paired differences in ev_pass: heuristic − nested = **0.052 ± 0.010**; heuristic − omniscient = 0.454 ± 0.016. Over all 2000 deals, heuristic − omniscient = 0.433 ± 0.006.
- The call/pass label changes on 7.7% of hands between the heuristic and nested models, and on about 29% between heuristic and omniscient.
- P(call is best) by visible trumps (nested vs heuristic): 2 trumps 0.35 vs 0.31, 3 trumps 0.40 vs 0.35, 4 trumps 0.76 vs 0.77.

**Conclusion.** The omniscient dealer is far too strong to use for advice. The heuristic dealer is close to the realistic one: it overstates the value of passing by about 0.05 points. Every conclusion above holds under the nested model: the line is 3 visible trumps, calls are right on about 55% of hands, and the threshold curve is flat around 5.5–6.5. So `call_threshold = 6.0` stays. The advice defaults (`pass_mode=heuristic`) are a reasonable, cheap choice; for a close call between calling and passing, lean slightly towards calling.
