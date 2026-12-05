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
- Deploying the web app ([docs/deploy.md](deploy.md)): only releases, from a clean
  checkout of `main`, with `fly deploy --ha=false` (one machine). Secrets are the
  owner's (`fly secrets import`; never in chat or the repo). Ask before any `fly`
  command that creates, changes or deletes Fly resources; read-only ones
  (`fly status`, `fly machines list`, `fly volumes list`) are fine. Keep the deployment
  notes under "Sharing the web app" current.
- Repository: https://github.com/awalsh272/euchre_sim (`develop` is the default branch).

## Current state (2026-12-04)

Released **0.3.1** (tag `v0.3.1`): the deployment guide and Fly progress notes, on top
of **0.3.0** (tag `v0.3.0`), the web app ready to host for friends
([docs/deploy.md](deploy.md)). Everything below went into 0.3.0 since 0.2.0:

- `feature/coach-live-fixes`: the first run of the coach against a live model
  (`claude-haiku-5-5`) found it recording invented face-down cards. `TableTracker.summary`
  now shows a turned-up but ungiven card as `??` and lists no legal moves until it is
  given, and the system prompt forbids guessing cards.
- `feature/project-docs`: this status file (replacing the untracked HANDOFF.md), design
  gotchas in AGENTS.md, the `study` project skill, pooled runs in
  `scripts/analyse_bid_study.py`, and the live coach suite `pytest -m live` (3 scripted
  conversations against Haiku; it catches the invented-card bug on the old code).
- `feature/learned-rules`, `feature/player-rules`: `scripts/suit_choice.py` and
  `scripts/call_rule.py` (shared helpers in `scripts/study_common.py`) fit readable
  suit-choice and call/pass rules, score them out of fold against the current agent, and
  print player guides (point count, call/pass chart, tree-size curve).
  `docs/prior_work.md` surveys prior work on turning solver output into player rules.
- `feature/findings-10k`: `ext_8k_w200` (deals 2000–9999) pooled with the pilot, written up
  in [docs/findings/bid_10k_w200.md](findings/bid_10k_w200.md). The pilot's findings hold.
  A linear suit rule gains +0.038 ± 0.002 per deal (non-dealer) and +0.048 ± 0.002 (stuck
  dealer) over `suit_strength`. The point count "3 per trump, +2 right bower, +2 per void,
  −2 per opponent face-up trump, call at 11" gains +0.048 ± 0.003 over `HeuristicAgent`
  out of fold (+0.056 with the linear suit rule). `call_threshold = 6.0` is still right
  for the current agent.

- `feature/web-app`: `cardsim play-web` is one app with three pages: Play (game, hint,
  coach), Set up a deal (click cards into your hand, both face-up rows and optionally the
  bot's hand; practice hands are unscored and pause the match hand) and Dashboard (served
  from `results/`, rebuilt when a run finishes). The coach's replies render markdown, and
  its prompt now states the bower order and avoids jargon about the analysis bias (live
  suite passes). `list_runs` names a manifest without `run_id` after its folder; before
  this, a scripted run such as `playouts_6k_w100` made `cardsim dashboard` fail.
- `feature/undo`: Undo in the web game. **Undo**, ⌘/Ctrl+Z, or a click on one of your
  moves in the log goes back to just before that decision (the bot's replies too, and a
  finished hand's points), within the current hand; `WebGame.undo`, `/api/undo`. The coach
  conversation restarts after an undo.
- `feature/app-guides`: the dashboard shows pooled runs (same settings, disjoint
  deals; `pilot_2k_w200+ext_8k_w200` is the default view) and, for runs of 1,000+ deals,
  player guides: the call/pass point count with its gain at each total and out-of-fold
  gain over the current agent, cautious/aggressive thresholds, the trump x bower chart and
  the suit-choice weights. The fitting code moved to `cardsim.analysis.guides` (the
  scripts' output is unchanged). The coach has an effort setting: `--effort` on
  `assistant` and `play-web`, and a selector in the coach panel.
- `feature/review-bid`: the coach tool `review_bid` answers "did I call the right suit?"
  after the bid. It replays the hand to just before the player's bid, so it judges only
  on what was visible then, and reports `your_bid_was_best` and `ev_lost`. Before this,
  the coach had no way to look back at a bid. It fell back on `lookup_study_stats`, whose
  default "latest run" could be a playouts run with no `records.csv`; that lookup now only
  uses runs with decision records. A new live test covers the question.

- `feature/playout-rules` merged early (its `PIMCAgent`, ahead of the playout write-up)
  so the web game can use it. `feature/pimc-opponent`: `play-web` plays against
  `PIMCAgent` by default (about 0.1 s a move, up to ~2 s), switchable to the heuristic bot
  with `--bot` or the Opponent menu; the header wraps on narrow screens.

- `feature/hosting`: `play-web --public` for sharing with friends: invite links
  (`cardsim invite NAME`) that set a signed cookie, one game per browser with idle
  expiry and a cap, request-size and hint limits, at most 2 concurrent analyses,
  generic errors, a nonce CSP and other security headers, `/healthz`. Coach caps:
  daily dollar budget from response token counts (persisted), per-friend daily and
  per-minute limits, length cap, smaller `max_tokens`, trimmed history, fixed effort,
  `COACH_ENABLED` switch, "N questions left today" in the page. `Dockerfile` +
  `fly.toml` + [docs/deploy.md](deploy.md); the image was first built 2026-12-05 in a
  cloud sandbox (no Docker on the dev machine). Plain `play-web` is unchanged for local development.

Done and merged: game-agnostic core, two-handed euchre, double-dummy solvers (Python +
numba), PIMC, bid/play analysis and batch studies, query API and CLI, HTML dashboard,
table tracker and `advise`, LLM coach (`cardsim assistant`), browser game
(`cardsim play-web`), pilot study findings ([docs/findings/pilot_2k_w200.md](findings/pilot_2k_w200.md)).

Study runs live in `results/` (gitignored): `pilot_2k_w200` (heuristic dealer),
`pilot_2k_w200_omni` (omniscient dealer), `pilot_300_w200_nested` (nested dealer),
`ext_8k_w200` (deals 2000–9999, heuristic dealer; pool as `pilot_2k_w200+ext_8k_w200`).

## Remaining work

### Studies

- **Decision for the owner:** whether the fitted suit rule and point count replace the
  `suit_strength` / `HeuristicAgent` defaults. That also changes the stuck dealer's pick
  and so the pass value in every later study.
- Validate the point count in real play (`cardsim simulate`) at thresholds 10, 11 and 12
  against the current agent, so strategy fusion is out of the comparison.
- Test a rounded, player-friendly version of the linear suit rule.
- Measure strategy fusion with ISMCTS or CFR.

### Coach

- **Card-play strategy** (face-up versus hand, trump versus high off-suits, reading the
  opponent): no study or coach knowledge yet; the coach only answers from the model's own
  euchre knowledge. Being investigated on its own branch.
- Let the coach report `pass_mode=omniscient` advice alongside the default.
- Known model slips at low effort: speaking as the player and rules misstatements. The
  prompt now covers the bower order and plain wording for the analysis bias; watch for
  others.

### Web app

- A stronger bidder for the bots: the point count and linear suit rule (both bots still
  bid with `HeuristicAgent`).
- An auto-hint toggle, match history, saved practice setups.

### Sharing the web app

The owner wants a link friends can open, safe for the owner, with AI spending capped.
Done on `feature/hosting`: access gate, per-user sessions, coach caps, Docker and Fly
config, deploy guide, study data on the volume. Left:

- **Deployment, paused 2026-12-04 partway through [docs/deploy.md](deploy.md)** (the
  guide's "First deployment"; how deploys work from then on is at its top). Run every
  `fly` command from a clean checkout of `main` with `fly.toml` (the `hosting` worktree,
  `.claude/worktrees/hosting`, switched to `main`).
  - Done: the `euchre-sim` Anthropic workspace with a $10 monthly spend limit and its
    API key (not stored anywhere yet; the app's coach budget is $0.30 a day, about
    $9.30 a month at most). Fly account and `flyctl` (`~/.fly/bin`). `fly launch` created
    app `cardsim-euchre` in the personal org, region `iad`, address
    `https://cardsim-euchre.fly.dev`. (A volume was created, then deleted so nothing
    bills while paused.)
  - Next: recreate the volume (`fly volumes create cardsim_data --size 1`, answer y to
    the single-volume warning); one invite per friend and one for the owner
    (`uv run cardsim invite NAME --url https://cardsim-euchre.fly.dev`); set
    `ANTHROPIC_API_KEY` and `CARDSIM_INVITES` (`fly secrets import`, so the key stays
    out of shell history); `fly deploy --ha=false` (the first build of the image); check
    `fly logs` and that the site shows the invite-only page without an invite; copy the
    study data to the volume (the guide's "Study data").
  - Checked 2026-12-05: the image builds and runs (health check, invite gate, a game,
    unprivileged user, study data on the volume, dashboard cache surviving a restart),
    tested in a sandbox on a stand-in base image because `ghcr.io` was blocked there.
  - What bills while paused: nothing. The app has no machines, volumes, IPs or secrets,
    and the API key is unused.
- **Dashboard when hosted:** decided 2026-12-05 (owner picked this over Postgres, a
  static page, or hiding it): the study runs are copied onto the Fly volume and the
  image runs with `--results-dir /data/results`, so the Dashboard page and the coach's
  study lookups both work. The rendered page is cached in
  `/data/results/.dashboard-cache/`, so it is built once per data change (~10 s) rather
  than on every cold start. Copy steps: [docs/deploy.md](deploy.md), "Study data".
- Optional: a GitHub Action that deploys on pushes to `main`.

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
