---
name: study
description: Run, extend, analyse or write up a cardsim bidding study (call/pass, suit choice, call thresholds, pass_mode, learned call rules; four-handed order-up, call and alone thresholds by seat and round) and report card/statistical results for two-handed or four-handed euchre. Use for any question answered from results/ data or needing a new simulation run, and before writing a docs/findings/ page.
---

# Running and analysing cardsim studies

Read the README "Methodology" section once if you have not. Column definitions are in
`docs/results_schema.md`. The pilot write-up `docs/findings/pilot_2k_w200.md` is the model
for new findings pages.

## 1. Check what exists before running anything

```bash
uv run cardsim list-runs --json
uv run cardsim summarize RUN_ID --json
```

Most questions can be answered from stored runs with `cardsim.analysis.query`
(`load_run`, `apply_filters`, `call_success_rate`) or pandas. Run a new study only when the
stored data cannot answer it, and say why.

## 2. Running a study

```bash
uv run cardsim study --n N --seed SEED --samples 200 --pass-mode heuristic --run-id NAME
```

- **Cost:** about 1.2 s wall per deal at 200 worlds on 10 cores (heuristic/omniscient);
  nested is about 8x slower. Anything over a few minutes goes in the background
  (`run_in_background`), and you say the expected finish time.
- **Deal i uses seed + i**, for the deal and its evaluation. So:
  - *Extend* a run of N deals by running more deals with `--seed N` (same samples, pass
    mode and config), then pool them (step 3). Never rerun deals you already have.
  - *Compare* settings (pass modes, thresholds, agents) on the same seed so the deals
    are identical: paired differences have far smaller errors than independent runs.
- Name runs `<what>_<n>_w<samples>[_<variant>]`, e.g. `ext_8k_w200`, `pilot_2k_w200_omni`.
- Results go to `results/` (gitignored). After a new run: `uv run cardsim dashboard`.

## 3. Analysis

- Pooled tables: `uv run --with tabulate python scripts/two_handed/analyse_bid_study.py RUN_A+RUN_B`
  (runs joined with `+`; duplicate seeds dropped).
- Pass-mode bracket on shared deals: `uv run python scripts/two_handed/compare_pass_modes.py RUN ...`.
- Suit-choice rules: `uv run --with tabulate python scripts/two_handed/suit_choice.py RUNS`.
- Call/pass rules: `uv run --with tabulate --with scikit-learn python scripts/two_handed/call_rule.py
  RUNS [--suit linear] [--pass-shift 0,0.052]`. Both score fitted rules out of fold
  (5-fold by seed, `study_common.folds`) and compare to the run's heuristic pairwise.
- New one-off analysis: write it as a script under `scripts/` that takes run ids as
  arguments, so the numbers in a findings page can be regenerated. Use `uv run --with X`
  for extra packages (e.g. scikit-learn) rather than adding dependencies.

### Statistical rules

- Every rate or mean gets **n and a standard error** (or a 95% interval). For a
  proportion, SE = sqrt(p(1-p)/n). Do not report cells with n < 30 except as "too few".
- Comparing two options or rules on the same deals: use the **paired** difference per
  deal and its SE, not two separate SEs.
- Each row's own values carry PIMC noise (200 worlds). It averages out across deals;
  it matters only when reading a single deal.
- **Fitting a rule** (learned call/pass, suit choice, thresholds): fit on one set of
  deals and report on held-out deals (split by seed, e.g. seeds < 8000 fit, ≥ 8000
  test). Report the gain over the run's `HeuristicAgent` (its `heuristic_action`; the manifest's `heuristic_rule` says which rule: count ≥ 11 since schema 1.1, `suit_strength >= 6` before) / `suit_strength` in EV per
  deal, with its paired SE. Prefer simple, readable rules; a player has to use them.
- **Bias caveats to state wherever they apply:**
  - Pass values depend on `pass_mode`: heuristic overstates passing by about 0.05,
    omniscient understates it by about 0.4, nested lies between them.
    They also depend on the heuristic dealer's suit rule (manifest `suit_rule`; missing
    means `strength`): runs before 2026-12-06 used `suit_strength`, about 0.025 more
    generous to passing than today's `linear`. Don't pool or compare pass values across
    the two; rerun old settings with `--suit-rule strength`.
  - Play after the bid is double-dummy per world (strategy fusion), which flatters both
    sides' play and makes early-hand values optimistic. Measured against own-view PIMC
    play in `docs/findings/playouts_6k_w100.md`: the gain of calling is overstated by
    about 0.06 per deal, 0.15–0.3 on marginal hands (count 9–13). To check a rule in
    own-view play, use `scripts/two_handed/playout_rules.py` (call/pass) or
    `scripts/two_handed/suit_rule_playouts.py` (suit choice; no measurable bias found there).
  - PIMC ignores what bids signal about hidden cards (except `PIMCAgent(worlds="bid")`,
    off by default; see `docs/findings/pimc_bid_worlds.md`).

## 3b. Four-handed studies

```bash
uv run cardsim study --config configs/four_handed_euchre.toml --n N --seed SEED --samples 200 --run-id 4h_NAME
uv run python scripts/four_handed/analyse_bid_study.py RUN[+RUN]
uv run cardsim dashboard --variant four_handed      # results/dashboard_four_handed.html
```

- **Owner's rule: pilot runs only.** Ask before anything bigger than a pilot (a 10k run is
  about 30 minutes). Cost: about 0.75 s per deal on one core for all eight roles at 200
  worlds; `4h_pilot_2k_w200` took 345 s on 10 cores. Name runs `4h_<what>_<n>_w<samples>`.
- Eight roles per deal, each reached by forcing the earlier seats to pass (random hands
  per role). `reached == 1` keeps the rows a table of heuristic bots would reach; report
  both when they differ.
- EV is the bidder's **side's** net points. Thresholds are on `bid_count` (the heuristic's
  point count, `games/euchre/four_handed/agents.py`); `cardsim.analysis.four_handed.dashboard`
  has `count_curve` and `alone_summary`.
- Caveats to state: a pass is valued with heuristic bids after it, so each role's best
  threshold is a best response to the heuristic, not an equilibrium (test a changed bot
  as a whole, in own-view play); uniform worlds (no inference from earlier passes;
  manifest `worlds`); double-dummy play after the bid; winner's curse on `best_ev`.
- Never pool or compare four-handed runs with two-handed ones (`list_runs(game=...)`;
  `load_pooled` refuses). Findings: [docs/findings/four_handed_pilot.md](../../../docs/findings/four_handed_pilot.md).

## 4. Writing it up

- Findings pages go in `docs/findings/<run_or_topic>.md`: caveats first, then one
  section per question, tables with n and SE, and the exact commands to reproduce.
- Update the README "Findings so far" summary and `docs/STATUS.md` (remaining work) in
  the same PR. If an agent default changes (e.g. `count_threshold`), change the code,
  its tests and the docs together.
