# Project status

Where the project stands and what is left. Update this file in the same PR as the work
that changes it. For commands, the architecture map and conventions see
[AGENTS.md](../AGENTS.md); for the rules and methodology see [README.md](../README.md).

## Working with the owner

- Ask before big assumptions; the owner likes clarifying questions.
- Standing permission: commit to `feature/*` branches without asking, and merge a feature
  branch into `develop` (or a release into `main`) once `uv run pytest`,
  `uv run ruff check .` and `uv run ruff format --check .` pass on it.
- Releases: `release/x.y.z` from `develop`, bump `pyproject.toml` and
  `cardsim.__version__`, PR into `main`, tag `vx.y.z`, merge `main` back into `develop`.
- Repository: https://github.com/awalsh272/euchre_sim (`develop` is the default branch).

## Current state (2026-12-04)

Released **0.2.0** (tag `v0.2.0`). Since then on `develop`:

- `feature/coach-live-fixes`: the first run of the coach against a live model
  (`claude-haiku-5-5`) found it recording invented face-down cards. `TableTracker.summary`
  now shows a turned-up but ungiven card as `??` and lists no legal moves until it is
  given, and the system prompt forbids guessing cards.
- `feature/project-docs`: this status file (replacing the untracked HANDOFF.md), design
  gotchas in AGENTS.md, the `study` project skill, pooled runs in
  `scripts/analyse_bid_study.py`, and the live coach suite `pytest -m live` (3 scripted
  conversations against Haiku; it catches the invented-card bug on the old code).
- Running: `ext_8k_w200` (deals 2000–9999, `--seed 2000`), to pool with `pilot_2k_w200`.
- `feature/learned-rules`: `scripts/suit_choice.py` and `scripts/call_rule.py` (shared
  helpers in `scripts/study_common.py`) fit readable suit-choice and call/pass rules and
  score them out of fold against the current agent. Preliminary, on the 2k pilot only:
  a linear suit rule gains +0.037 ± 0.004 per deal (non-dealer) and +0.046 ± 0.004
  (stuck dealer) over `suit_strength`; with a linear "points" call rule the non-dealer
  gains +0.061 ± 0.007 over `HeuristicAgent`. An off-suit ace is worth about as much as
  a trump for suit choice. To be rerun on the pooled 10k deals before any write-up.

Done and merged: game-agnostic core, two-handed euchre, double-dummy solvers (Python +
numba), PIMC, bid/play analysis and batch studies, query API and CLI, HTML dashboard,
table tracker and `advise`, LLM coach (`cardsim assistant`), browser game
(`cardsim play-web`), pilot study findings ([docs/findings/pilot_2k_w200.md](findings/pilot_2k_w200.md)).

Study runs live in `results/` (gitignored): `pilot_2k_w200` (heuristic dealer),
`pilot_2k_w200_omni` (omniscient dealer), `pilot_300_w200_nested` (nested dealer).

## Remaining work

### Studies

- Extend the pilot to 10k deals (deals 2000–9999 with `--seed 2000`, then pool with the
  pilot), to firm up the per-cell tables.
- Rerun `suit_choice.py` / `call_rule.py` on the pooled 10k, write the findings page, and
  decide whether the fitted rules replace `suit_strength` / `HeuristicAgent` defaults
  (that also changes the pass value in studies, since the dealer model uses the heuristic).
- Background research on prior work and on turning solver output into player rules:
  `docs/prior_work.md` (separate session).
- Measure strategy fusion with ISMCTS or CFR.

### Coach

- An `--effort` flag; let the coach report `pass_mode=omniscient` advice alongside the
  default.
- Known model slips at low effort: occasional rules misstatements (e.g. calling the trump
  ace the top trump) and speaking as the player ("I lead").

### Browser game

- A PIMC solver bot as the opponent, an auto-hint toggle, match history.

### Later phases

- Match-level, score-aware decisions to `target_score`.
- CFR or ISMCTS to remove strategy fusion and get mixed or bluffing strategies.
- Opponent modelling from bids (PIMC ignores what a pass or call signals).
- Faster bid analysis: quick-trick bounds, all 4 trump suits per world in one compiled call.
- More games: 3- and 4-handed euchre (reuse `rules.py`), other decks via `DeckSpec`.

## Key numbers

- Double-dummy solve of a 12-trick hand: ~2.5 ms numba, ~30 ms pure Python.
- Bid evaluation: ~17 ms per world for the non-dealer (5 solves).
- Studies at 200 worlds on 10 cores: ~1.2 s wall per deal for heuristic or omniscient
  pass mode (2k deals ≈ 40 min, 10k ≈ 3.3 h); nested with 20 inner worlds ≈ 9.7 s per deal.
- Bid-time worlds: C(12,4) × 8! = 19,958,400, so bids are always sampled; enumeration
  (`max_exhaustive`, default 2000) only happens late in a hand.
