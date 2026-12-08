# Four-handed euchre — plan

Agreed with the owner 2026-12-07. Delivered as stacked PRs into `develop`; progress is
tracked in [STATUS.md](STATUS.md).

## Context
cardsim is a two-handed euchre simulator with PIMC bots, a web game (hints + LLM coach, Review game),
and bidding studies that feed a `/dashboard`. The owner wants standard four-handed partnership euchre
alongside it, reusing as much shared infrastructure as possible (core, rules, PIMC, app, coach plumbing,
study/dashboard machinery), switched by a dropdown where the page says "Two-handed euchre".

## Decisions (from the owner)
- Rules: stick the dealer; going alone (maker only; partner sits out); play to 10; make 1, march 2,
  euchre 2, lone march 4. No defending alone, no forced loner, no farmer's hand.
- Seats: human South (seat 0), bot partner North (2), bots East/West (1, 3). Hints/coach advise South only.
- Coach: a **separate coach line** (`coach_configs/four_handed/4h-1.0.0.toml`, Langfuse prompt `coach-4h`).
  Two-handed coach 2.0.0 and its lock stay untouched.
- Dropdown switching **keeps both matches** in the session.
- Studies: pilot runs only; ask before anything bigger.
- Delivery: **stacked PRs** into `develop` (one `feature/*` branch + worktree per phase), STATUS.md
  updated in every PR.

## Code structure: generic layers, with variant subpackages inside each layer
Keep the layers that already exist (`core`, `solvers`, `games`, `analysis`, `assistant`, `web`).
Inside each layer, give each variant its own subpackage for the code that only applies to it.
Generic code stays at the top of its layer.

Rejected alternatives: a top-level split (`cardsim/two_handed/…`; shared parts would have no home and
drift into copies), filename suffixes (`dd4.py`; one flat folder that keeps growing), and one
generalised implementation with player-count parameters everywhere (the games differ too much, and it
would change two-handed behaviour that the locked coach and study reproducibility depend on).

**Rule of two:** code is promoted from a variant package to a shared module only once the second
variant actually needs it. Shared modules never import from a variant package.

**One small seam:** `cardsim/variants.py` holds a `Variant` dataclass and a registry (name, label, game
factory, tracker class, `advise`/`review`, coach line, dashboard roles, web adapter). The web shell, CLI,
study runner and dashboard look a variant up by name. No abstract class hierarchy.

## Methodology
- **CFR for bidding is the best measured approach for four-handed euchre** (Pecht, "Few word do
  trick": external-sampling MCCFR on bidding only, exact-DD leaf payoffs, PIMC for card play; plain PIMC
  gets ~45–46% of points in matches to 10 against it; extending CFR into card play gained nothing).
- Euchre Lab (DouZero-style DMC self-play) is strong against rules but untested against PIMC or CFR.
- ISMCTS has no positive euchre evidence; full-game Deep CFR / ESCHER / αμ are poor value.
- 75–81% of CFR training time goes to the DD solver, so a fast four-handed DD solver is the key asset.

Methods: **M0** heuristic bot (point-count bidding with seat thresholds, partner-aware play);
**M1** PIMC with uniform worlds and an exact four-seat DD solver; **M2** CFR bidder + PIMC play
(MCCFR, external sampling, Linear CFR / CFR+ weighting; infoset = seat, round, canonical upcard,
own hand, bid history; DD leaf payoffs; exploitability probe; exported "learned call rule" table);
**M3** PIMC with worlds weighted by M2's bidding policy; optional score awareness (match-win
table). Deferred: DMC self-play (torch; ask first), EPIMC/IIMC, ISMCTS, full-game CFR.

Evaluation: duplicate deals (teams swapped), points per deal with paired SE and the deal's DD value
as a control variate, a cross-play matrix (unfamiliar partner), standard `results/<run>/manifest.json`
output shown on the dashboard. Final comparisons need tens of thousands of deal pairs; only pilots
run without asking.

## Phases (each a stacked PR into develop)
- **PR0 `feature/variant-layout`**: restructure only (no behaviour change), `variants.py`,
  `web/two_handed.py`; checked by the tools fingerprint, coach locks and a byte-identical seeded study.
- **PR1 `feature/four-handed-core`**: `FourHandedEuchre` (phases `BID_R1`, `DISCARD`, `BID_R2`,
  `PLAY`, `DONE`; order up / alone / call suit (alone) / pass), config and registration, partnership
  DD solver (pure Python + numba), `Minimax` with `side()`, `HeuristicAgent` and `PIMCAgent`, tests.
- **PR2 `feature/four-handed-app`**: `FourHandedTracker`, `analysis/four_handed/` bidding, advice and
  review, `web/four_handed.py`, the variant dropdown (both matches kept, `/api/variant`), four-seat board.
- **PR3 `feature/four-handed-coach`**: `assistant/four_handed/` tools and explanations, coach line
  `four_handed/4h-1.0.0.toml` with its own lock, `CoachSource` keyed by variant, eval cases.
  Done (see STATUS): coach lines keyed by variant, Langfuse prompt `coach-4h` (not pushed yet).
- **PR4 `feature/four-handed-studies`**: `StudySpec.game`, four-handed roles, per-game pooling,
  `/dashboard?variant=four_handed`, pilot runs and findings. **Done:** eight roles per deal,
  each reached by forced passes (random hands per role, plus a `reached` flag for the rows a
  table of heuristic bots reaches); pilot `4h_pilot_2k_w200`, written up in
  [findings/four_handed_pilot.md](findings/four_handed_pilot.md). The page's sampling section
  is where M3's inference-weighted runs (manifest `worlds`) will be compared with uniform ones.
- **PR5 `feature/four-handed-methods`**: `analysis/tournament.py` (duplicate harness),
  `solvers/cfr.py` (MCCFR, tested on Kuhn poker), `four_handed/cfr_bidding.py`, `CFRBidderAgent`,
  bid-weighted worlds, match-win table, Methods dashboard section, pilots only. **Done:**
  pilots `4h_cfr_2m` (MCCFR, 2M deals, 11 min), `4h_methods_2k` (cross-play of M0, M1,
  M1-pilot, M2, M3 against M0 plus head-to-heads, 2,000 pairs) and `4h_thresholds_3k`,
  written up in [findings/four_handed_methods.md](findings/four_handed_methods.md):
  M3 +0.178, M2 +0.151, M1 +0.051 points per deal against M0; CFR bidding +0.100 over
  heuristic bidding. **Full-scale tournament done** (`4h_methods_20k`,
  `4h_thresholds_20k`, 20,000 pairs per match): M3 +0.199, M2 +0.185, M1-pilot +0.118,
  M1 +0.088 against M0; M3 − M2 +0.014 ± 0.004 (+0.024 head to head). A finer
  abstraction or longer training awaits the owner.
