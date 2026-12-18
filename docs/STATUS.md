# Project status

Where the project stands and what is left. Update this file in the same PR as the work
that changes it. For commands, the architecture map and conventions see
[AGENTS.md](../AGENTS.md); for the rules and methodology see [README.md](../README.md).

## Working with the owner

- Ask before big assumptions; the owner likes clarifying questions.
- Standing permission: commit to `feature/*` branches without asking, push them, open a
  PR into `develop` (or a release PR into `main`) and merge it with `gh pr merge` once
  the CI `check` job passes on it.
- Merges go through PRs only. A ruleset ("Protect develop and main") blocks direct pushes
  to both branches and requires the `check` job of `.github/workflows/ci.yml` (ruff check,
  ruff format --check, pytest). Only the owner may bypass it, as repo admin, from the PR
  page. Claude must never bypass it: `.claude/settings.json` denies `gh pr merge --admin`
  and API edits to rulesets. "Merge `main` back into `develop`" after a release is a PR too.
- PR bodies follow `.github/pull_request_template.md`: what and why, how it was checked
  beyond CI, notes, and a checklist of repo gotchas (delete lines that don't apply).
- pre-commit runs ruff on each commit (`uv run pre-commit install` once per clone).
- Releases: `release/x.y.z` from `develop`, bump `pyproject.toml` and
  `cardsim.__version__`, PR into `main`, tag `vx.y.z`, merge `main` back into `develop`.
- Deploying the web app ([docs/deploy.md](deploy.md)): only releases. Pushing a
  release tag `vx.y.z` on `main` runs the `Deploy` Action (`.github/workflows/deploy.yml`:
  guard that the commit is on `main`, ruff + pytest, `flyctl deploy --remote-only
  --ha=false`, `/healthz` check); Claude never pushes tags without the owner's say-so.
  By hand only if the Action is broken: `fly deploy --ha=false` from a clean checkout
  of `main` (one machine). Secrets are the owner's (`fly secrets import`, and the
  GitHub secret `FLY_API_TOKEN`; never in chat or the repo). Ask before any `fly`
  command that creates, changes or deletes Fly resources; read-only ones
  (`fly status`, `fly machines list`, `fly volumes list`) are fine. Keep the deployment
  notes under "Sharing the web app" current.
- Repository: https://github.com/awalsh272/euchre_sim (`develop` is the default branch).

## Current state (2026-12-13)

On `develop`, not released yet (for the next release after 0.10.1):

- `feature/dataset-v1` (2026-12-16): **v1 is finished, assembled, checked and pushed**
  (`generated/2h-mix/v1/`). 278 chunks, no failures: 55,600 deals, 1,416,140 decisions,
  1,003,050 labelled plays (train 903,229 / val 50,086 / test 49,735), 49,735 reference
  labels, no bid labels; 143.5 CPU core-hours; 26 objects, 342 MB in the bucket. The
  card's provenance is clean (`v0.10.1-41-gfc0b9aa82a2d`); `push.json` says `-dirty`
  because this branch's README-line edit was in the worktree when the push ran (no label
  or table code changed). A scan of the chunks before assembly found
  no gaps, duplicates, split leakage, misaligned or out-of-range labels; the label's best
  card is the 400-world reference's on 91% of test plays (mean regret 0.004, p95 0.02);
  `pimc_action` differs from the first argmax on 19% of rows, always another tied-best
  move. **For training:** on 45% of labelled plays every legal move has the same EV and
  only 34% have a unique best, so train on per-move EVs with a legal mask (or soft targets
  over the tied best), not a single "correct card". At full scale `assemble` takes 24 s
  (0.6 GB) and `data check` 156 s (1.5 GB peak) on the laptop (audit item closed). The
  card's README line called worker wall-clock stage times core-hours, so v1's README shows
  stages summing past the CPU total (the weekend's throttling inflated wall time); the line
  now says which is which (v2 on). **Runs on the laptop:** started from a background shell
  they were later moved to macOS background QoS (priority 4: efficiency cores, throttled,
  ~24% CPU a worker, ~5× slower chunks); `taskpolicy -B -p PID` lifts it in place, and
  `nice -n 20` keeps the owner's apps first. **D2 (v2) done and pushed** (2026-12-18):
  `--seeds 1000000:1111200 --reuse v1` in the `d2-run` worktree; 352 of 556 chunks at 6
  workers and nice 20 (every v1 chunk relabelled, logs `v2-run-1.log`, `v2-run-2.log`), then,
  at the owner's request to finish by morning without EC2, the 204 new-deal chunks on all
  10 cores (`--workers 10`, 11.3 h, ~28 min a chunk; log `v2-run.log`), kept going by
  `results/datasets/2h-mix/d2-watchdog.sh` (lifts background QoS, resumes a dead run).
  Assembled with this branch's code (`--parent 2h-mix/v1`); `data check v2 --against v1`
  OK: 111,200 deals, 2,832,245 decisions (1,803,007 unforced train plays, 147,007 train
  bids), 109,444 reference labels; drift notes only for bid groups (v1 had none).
  Pushed to `generated/2h-mix/v2/`: 42 objects, 700 MB. Profiling one deal: 92% of the
  time is the numba DD solver (~0.4 ms a solve, ~24k solves a deal; a 16× larger table
  did not help); cheaper labels (adaptive worlds, fewer bid worlds) would change them.

- `feature/storage-integrity` (audit gaps 6, 7, 8 and the restore part of 12): sealed
  days, their conflict copies and `data push` write with S3 conditional writes
  (`put(..., if_none_match=True)`, `If-None-Match: *`; a `412` is handled like "already
  there"), and `scripts/aws_storage.py` adds a bucket-policy statement (`WriteOnceOnly`)
  denying the two keys any unconditional `PutObject` under `raw/hand_logs/` and
  `generated/` (snapshots, `derived/`, `admin/` and the owner's `aws login`, which
  `forget` uses, are untouched). `cardsim data pull --prefix derived/human` checks each
  file against `MANIFEST.sha256` and retries during a push. `cardsim data
  restore-drill` compares every restored day's SHA-256 with the volume's (a
  `sha256sum` listing over `fly ssh`), quarterly, see [deploy.md](deploy.md). `restore`
  writes atomically and orders conflict copies by number. Tested on moto (it supports
  `If-None-Match`) and with a policy evaluator that runs the shipper, `push` and `sync`
  through the policy. **The owner, once, after the next deploy:** apply the bucket
  policy ("What the bucket enforces" in [deploy.md](deploy.md); not before the deploy,
  or the old shipper's seals are denied), then run the first `restore-drill`.

- `feature/ship-dev-logs`: local `development` hand logs ship on purpose with
  `cardsim data ship-dev` (or a local `play-web --ship-logs`), only under
  `raw/.../env=development/`. Kept apart from production by the laptop key's policy
  (`scripts/aws_storage.py`: it may write only the `env=development/` prefixes of `raw/`),
  by a record check (a file with any non-development record is refused) and by
  `play-web` shipping `production` only on Fly (`FLY_APP_NAME`). `data forget` covers them
  and redacts the local app's hand logs by default; `restore --env development` rebuilds
  them. Tested on a folder store and on moto (ship, restore, forget, reship). **The owner,
  once:** re-run `scripts/aws_storage.py` (step 2 of "Turning it on" in
  [deploy.md](deploy.md)) to update the laptop policy, then
  `cardsim data ship-dev --dry-run` and `cardsim data ship-dev` with `.env` loaded.

- `feature/d2-bid-labels`: the generator labels bids (`--bid-worlds`, D2 uses 100, a
  `heuristic` model dealer, uniform worlds; test bids get 400-world reference labels),
  and `--reuse v1` relabels only the bids of v1's chunks, so D2 = v1's ~55k deals plus
  ~55k new ones (≥ 2M plays). Tested: bid labels change no trajectory, reused chunks give
  the same rows as fresh generation, the card records the bid config and drops the
  "unlabelled" bias.
- `feature/s3-s4-hardening` (testing S3 and S4 further, at the owner's request):
  **parity** of `players.json` with the pre-S3 code on 180 synthetic hands (both
  variants, 1,722 decisions, `data check` OK) and on the 18 production hands at 200
  worlds: identical both times. A new **end-to-end test** on a versioned S3 bucket
  (`moto`, now a dev dependency) runs the real pieces in production order: the shipper
  seals a closed day and snapshots today twice, the laptop restores, grades and
  pushes `derived/`, a player is redacted on the volume and forgotten in the bucket;
  then no object version names them, the sealed day's `raw_sha256` matches the redacted
  volume file, a new shipper run makes no conflict copy, the bucket restores to exactly
  the volume, and the stats and `derived/` rebuild without them. Also: human rows of
  every line kind (`undone` too) in both variants, and `players --push` refusing rows
  that fail the check.
- `fix/tracker-double-reveal` (**a game bug**, found while making larger synthetic logs):
  in two-handed play, when a trick ends with both players' stacks turning up, the
  tracker re-dealt the hidden cards after the first reveal, while the card the opponent
  must hold could still be under the other, unconfirmed stack; with the opponent shown
  out of a suit, it found "no deal of the hidden cards fits what has been seen" and the
  move failed. About 3 hands in 1,000 of random play hit it (seeds 69, 140, 151). The
  re-deal now waits until every card turned up is known. 0 failures in 10,000 random
  hands; advice is unchanged (its seed and worlds depend only on the player's view and
  the events). Worth a hotfix release.
- `feature/decision-datasets` (ML data step D1): `cardsim.data.generate` and
  `cardsim data generate` / `assemble` / `push`: the `2h-mix` self-play generator (PIMC
  against PIMC, heuristic or guide-rules bots, ε = 0.1 random card plays), PIMC labels
  on every card play with a choice (100 worlds, `worlds="bid"`, the owner's open
  question settled on the plan's default), 400-world `reference` labels on test,
  chunked and resumable on worker processes, assembled into the schema-1 tables with
  card, README and manifest; `data push` uploads a version to `generated/` without
  replacing anything. Bids stay unlabelled in v1. A 40-deal run passes `data check`
  (1,024 decisions replayed, 67 reference labels; two thirds of labelled plays
  enumerated exactly). **Pilot** (2026-12-13, seeds 1,000,000–1,000,999, the first
  chunks of v1): 25,482 decisions, 18.0 labelled plays a deal, 3.3 core-s a deal
  (2.8 labels, 0.5 reference), 6 MB; assembled (a copy) it passes `data check`. Mean
  `ev_lost` of each policy's own plays by the labels: PIMC 0.018 (its ε moves), guide
  rules 0.059, heuristic 0.089; the label's best card is the 400-world reference's in
  77.5% of test plays, at a mean reference regret of 0.003 points (p95 0.015). **v1** (seeds
  1,000,000–1,055,599, about 1M labelled plays, ~7 h on 7 workers, on the owner's
  laptop): the first run stopped after 19 of 278 chunks on a label whose expected tricks
  was −2e-15 (a bid-weighted mean of 12s computed as 12.000000000000002).
  `feature/d1-robust-run` clamps `tricks` to [0, total] and `p_make` to [0, 1] (a no-op
  for every value in range, so the 19 finished chunks stand; their rows carry commit
  `96d3cf3`, the rest the fix's) and lets the other chunks finish when one fails,
  listing the failures for a rerun. Then `cardsim data assemble`, `data check`,
  `data push`.
- `feature/decision-table` (ML data step S3, first part): `cardsim players` grades into
  the decision table. `cardsim.data.human.human_rows` turns a hand log into a deal row
  and labelled decision rows (`source="human"`, `actor` the player; `final`, `first`
  and `undone` lines, so undone play is kept), graded as the Review game button does;
  `grade_all` keeps one Parquet file per hand under `graded/` instead of the JSON cache
  (`GRADE_VERSION` 2: the old JSON files are ignored, so the first run regrades every
  hand once), and `player_stats` reads positions rebuilt from the rows. Four-handed now
  has decision rows: its own infoset layout (`Infoset4H`) and two four-handed-only
  columns for the CFR bidder (`advice_action`, `advice_p`); the two-handed schema is
  unchanged, so v1 is unaffected. **Parity:** on synthetic hand logs (36 hands, both
  variants, 8 with undos), `players.json` and `players.html` built from the rows are
  identical to the old code's (apart from the timestamp), from fresh grading and from
  the cache, and `data check` replays all 321 graded decisions. Grading now needs the
  `data` extra (`--no-grade` does not).
- `feature/derived-push` (S3, second part): `cardsim players --push` checks the graded
  rows and mirrors them to `derived/human/` and the stats to `derived/players/`
  (`storage.sync_folder`: replaces changed files, writes `MANIFEST.sha256` last, reports
  objects it cannot delete, since no key deletes). Names go to `derived/` as they are in
  `raw/` (the owner's open question, settled on the simpler choice; `forget` must cover
  both).
  **Done on the bucket** (2026-12-13): the 18 production hands (5 players, 223
  decisions at 200 worlds, passing `data check`) graded and pushed; the bucket's 36
  files match the laptop's by SHA-256. The logs were restored to
  `results/prod/hand_logs` (gitignored; `data/` is not).
- `feature/forget` (ML data step S4): `cardsim data forget NAME` finds one person's
  hands (the hand log's `player`, any case) in `raw/` (every version), `derived/human/`,
  `derived/players/` and local copies; a dry run by default, `--apply` (the owner's
  `aws login`, `CARDSIM_FORGET_SALT`) drops their lines byte-exactly (sealed days
  re-gzipped with a new `raw_sha256`), deletes every version that held them, and logs a
  salted hash to `admin/deletions.jsonl`. `cardsim data redact` does the volume over
  `fly ssh` (first, keeping file ownership; works once a release ships it). Procedure in
  `docs/deploy.md`. A dry run on the real bucket for `overlord_claudius` found its 3
  hands: 2 objects to redact, 11 versions to delete, 8 local files. Not run for real:
  nobody has asked. `docs/results_schema.md` now points to the decision tables, which
  ends S3.
- `feature/player-analytics`: the Players page gains a **league** per variant, as
  planned in [docs/player_analytics_plan.md](player_analytics_plan.md)
  (`analysis/player_league.py`, `analysis/league_page.py`). It has:
  - a leaderboard by skill rating against the bot on the Elo scale (bot = 1500;
    expected net with average luck → chance of winning a match to 10), with a results
    rating beside it and a rating-over-time line;
  - forest plots of ratings and of points given up per decision, shrunk toward
    everyone's, so a 3-hand player can't top the table by luck;
  - luck (the deal, and after it, both against everyone's) plotted against points
    given up per hand;
  - AI use per hand, with hinted against unhinted decisions;
  - a diverging grade mix, pace of play and undos.

  Two more changes. The "few" thresholds drop to 10 decisions / 5 hands
  (`cardsim players --min-decisions/--min-hands`); ± and n stay visible. Grade
  colours are now blue to red, not green to red.

  **On the 15 family hands (2026-12-14, `overlord_claudius` left out):**
  - Two-handed skill ratings: casey 761, Dad 717, Mom 714 (90% intervals about ±500,
    so the order is not settled). The family would win about 1% of matches to 10
    against the PIMC bot at this skill.
  - They give up about 1.0 point a hand and 0.11 a decision, bids far more than
    card play.
  - Luckiest: Dad (+0.25 a hand). Unluckiest: Mom (−0.24).
  - Most AI use: casey (2.3 a hand); Dad 0.5; Mom none.
  - No four-handed league: only the test player has played it.
- `feature/data-pipeline-audit`: an audit of the data pipeline against data-engineering
  practice, at the owner's request: [docs/data_pipeline_audit.md](data_pipeline_audit.md)
  (a verdict per stage, a scorecard and 12 gaps ranked with fixes and estimates).
  Fixed here: `generate` and `assemble` take a lock on the version's work folder;
  `done.json` is written atomically and an unreadable one replays its chunk;
  `assemble` refuses chunks whose seeds overlap. 15 new tests for failure paths,
  including the two IAM policies enforced on moto. **Left open, in order:**
  - ~~alerting when the shipper fails~~ done in `feature/backup-alert` (below);
  - ~~`assemble` and `data check` measured at full scale on a copy of v1~~ (done on v1
    itself, `feature/dataset-v1`: 24 s and 156 s);
  - ~~`forget` covering the volume's coach traces and Fly volume snapshots~~ (done,
    `feature/forget-copies`: `data redact`/`forget` drop coach traces too; the log
    writers and the redact share a folder `flock`, so an append during a redact is
    kept; `docs/deploy.md` says to wait out Fly's 5-day snapshots and what to tell the
    person; needs a release after 0.10.1 on the volume);
  - ~~statistical checks and drift between versions~~ (done, below);
  - ~~gating `data push` on `data check`~~ (done, below).
- `feature/backup-alert` (audit gap 1): backups can no longer stop silently. The
  shipper writes a heartbeat after every pass, `raw/_status/env=<env>.json` (last ok,
  last error, errors, last sealed day, newest local hand); writing it never raises.
  Failures log at `ERROR`; a missing store prints `BACKUPS DISABLED` and logs `ERROR`.
  `/healthz?deep=1` reports the shipper (503 when in error or disabled; plain
  `/healthz` unchanged). `cardsim data status` checks the heartbeat (exit 1 on a
  problem), and the scheduled workflow `.github/workflows/backup-alert.yml` runs it daily
  with a read-only key, so a failure emails the owner. `scripts/aws_storage.py` makes
  that key (`cardsim-monitor`: list `raw/`, read `raw/_status/`) and stores it in the
  repository's Actions secrets with `--github-repo`; `data pull` skips the heartbeat.
  **Owner to do, after the next deploy:** re-run the script with `--github-repo`, set the
  variables `CARDSIM_APP_URL` and `CARDSIM_BACKUP_ALERT=on`, and run the workflow once
  ([docs/deploy.md](deploy.md), "Backup alert"). Until then the daily run is off.
- `feature/data-quality` (audit gaps 4, 5, 9, 10, 11 and 12's assemble part):
  `assemble` writes `profile.json` (split shares, labels per deal, per `play` and
  `bid/<pass_mode>` group the value and `ev_lost` distributions, grade mix, `ev_lost`
  per policy, exhaustive share, gate agreement and regret; streamed), `cardsim data
  profile VERSION` adds it to an older version, `data check` verifies it, and
  `data check VERSION --against OTHER` fails beyond the tolerances in
  [datasets.md](datasets.md#profile-and-drift). `data push` runs `data check` first
  (`--skip-check` overrides; `push.json` records which). The card gains `provenance`
  (`git describe --dirty`, Python and package versions, `uv.lock` and label-code
  hashes, per chunk too). Human deal rows gain `raw_sha256` (optional column). `cardsim
  players` counts ungraded hands (`--fail-on-ungraded`). `tests/test_label_code.py`
  fails CI if the label code changes without a `LABEL_VERSION` bump. `assemble` builds
  in a temp folder and renames it into place. All additive: chunks and `done.json` from
  the older generator (v1, D2) assemble, check and push (tested). **For v1 and D2:**
  assemble with this code, then `data check v2 --against v1` before pushing v2.
- `feature/exclude-test-player`: `cardsim players` leaves Claude's test player
  `overlord_claudius` out of grading and the stats by default (`TEST_PLAYERS`;
  `--keep-test-players`, `--exclude NAME`), at the owner's request. Its graded rows
  already in `graded/` (and `derived/human/`) stay; they are just not read.

  Caveat: luck and skill are relative to the pool, since the analysis models the bots
  as strong (see AGENTS.md gotchas).

Released and deployed **0.10.1** (tag `v0.10.1`, deployed 2026-12-13, run 49163207265):
the log shipper's snapshot gap in wall-clock time (PR #90), and a deterministic
`data check` replay test (it flaked on the release PR's CI). After the deploy, `fly logs`
showed `log shipper: snapshot raw/hand_logs_today/env=production/2026-12-13.jsonl` and
the bucket's copy matched the volume's SHA-256, including the live test hand. In 0.10.1:

- `feature/shipper-wall-clock`: the live test on 0.10.0 (a hand by `overlord_claudius`,
  2026-12-13, logged with its hints and undo, passing `data check`) showed today's
  snapshot waiting: the 15-minute gap used `time.monotonic`, which stops while the Fly
  machine is suspended (uptime 545 s, 19 min after boot). The gap is now wall-clock
  time, so the first hand after an idle spell uploads; snapshots are logged
  (`log shipper: snapshot ...`).

Released and deployed **0.10.0** (tag `v0.10.0`, deployed 2026-12-13 by the `Deploy`
Action, run 49158370521; the live log shows `ship logs: /data/hand_logs ->
S3Store(s3://cardsim-euchre-data/) (env=production)` and `2026-12-11` sealed at start;
a restore from the bucket with the laptop key matched both volume files' SHA-256): hand-log backups to AWS S3 (`--ship-logs`, on in
`fly.toml`; bucket and keys set up 2026-12-13), `cardsim data pull` / `restore`, the
decision-dataset schemas and `cardsim data check`, the coach's Review game write-up as
its own trace event, and the FAQ for both games (PRs #81 to #86, listed below). In 0.10.0:

- `feature/log-shipping` (ML data step S2, stacked on `feature/data-schemas`): a second
  copy of the hand logs in object storage. `play-web --ship-logs` (off by default;
  `CARDSIM_SHIP_LOGS=1`) starts `web.log_shipper.LogShipper`: closed days sealed once,
  gzip'd, to `raw/hand_logs/env=<env>/<yyyy>/<day>.jsonl.gz` (checked by reading back,
  never overwritten), today's file every 15 minutes of play and at shutdown; one
  background thread that never blocks or breaks the game. `cardsim.storage` (local and
  S3 stores; `storage` extra, boto3, now in the image), `cardsim data pull` (laptop
  mirror) and `cardsim data restore` (a hand-log folder back, byte for byte).
  [docs/deploy.md](deploy.md), "Hand-log backups", has the owner's steps and the restore
  drill. The bucket is **AWS S3** (us-east-1), not Tigris (Tigris needs Fly's paid plan;
  the game stays on Fly). `scripts/aws_storage.py` (boto3, idempotent, run once under the
  owner's `aws login`) creates it private, TLS only, versioned, with a lifecycle, plus two
  IAM users that cannot delete: `cardsim-shipper` (read and write `raw/`; key staged as
  the app's Fly secrets) and `cardsim-laptop` (read all, write `derived/` and
  `generated/`; key in the gitignored `.env`); `--check` tests both keys. `fly.toml` sets
  `CARDSIM_SHIP_LOGS = '1'`, so shipping is on from the release that ships this.
  **Set up 2026-12-13:** bucket `cardsim-euchre-data` (us-east-1) and both users exist;
  `--check` passed (each key allowed and denied as intended, no deletes); a real
  ship, pull and restore of 20 synthetic days round-tripped byte for byte (test objects
  removed). The app's key is staged as Fly secrets (live at the next deploy), the laptop
  key is in `.env`. Live since 0.10.0 (see above).
- `feature/data-schemas` (ML data step S1 of the data plan): `cardsim.data`, schema 1 of
  the decision datasets ([docs/datasets.md](datasets.md)): `deals`, `decisions` and
  `reference` Parquet tables and the dataset card as pydantic models plus Arrow schemas,
  and `cardsim data check` (raw hand logs of both schemas and variants, tables, dataset
  folders). Built for both training and analytics: the decider's view (`infoset`) is a
  typed, fixed-shape Arrow struct (two-handed, version 1), action ids are dense (29),
  analytics features are plain columns; tables are the canonical layer, tensors and
  marts are derived from them. Nothing in the game imports it; the `data` extra
  (pydantic, pyarrow) is not in the Docker image.
- `feature/review-coach-events`: the coach's write-up that Review game asks for
  automatically is its own kind of event, apart from typed questions. The page sends
  `kind: "review"` on `/api/chat`; the server asks its own `REVIEW_PROMPT` (the message
  is ignored) and allows one write-up per Review game click. Hand log `SCHEMA` 2:
  write-ups go in `coach_reviews`, `coach` holds only typed questions, `reviews` (the
  click) is unchanged; `analysis.hand_logs.help_events` reads both schemas (schema 1
  write-ups told apart by timing: same event index as a review, within 120 s), and
  `player_stats` gains `help` counts. Coach traces carry `kind` (`question` or
  `review`): JSONL field, Langfuse trace name `coach review` and tag `kind:review`.
  **Decision (2026-12-10):** a write-up does not count against the friend's daily or
  per-minute question limits (the page sends it, not the player, and it needs a Review
  game click), but it still needs the coach on and the day's budget open, and its cost
  counts towards the dollar budget.
- `feature/faq-four-handed`: the FAQ serves both games. One page with a **Two-handed /
  Four-handed / Both** switch: answers that differ sit in `data-v="two"` / `data-v="four"`
  blocks and only the chosen game's show; shared answers (trump ranking, Hint, coach,
  Review game, Undo, ±, method steps) appear once. The game shown is `?variant=`, else the
  game of the question a `#anchor` names (`/faq#four-cfr` opens four-handed), else the
  session's current variant (set by the server as `data-variant`, as `/dashboard` does).
  The Hint panel's and the review panel's links carry the variant (the review links to
  its grades answer); the four-handed dashboard's nav links to the four-handed FAQ. A
  click on the switch keeps the reader's place. New four-handed answers: the deal, bidding rounds, going alone (dealer
  sits out when partner goes alone), the board, the Bots menu, the Hint table (the Pass
  row's P(make) is whichever side names trump later), recommended bid vs top EV, mixed
  bids, ordering up your partner, when to go alone, setup, the 4h dashboard, worlds and
  limits (no reading of bids), M0 to M3; plus a Review game answer for both games. Every
  old anchor still exists (`test_faq_anchors_and_variants`). Rejected: one long page
  with both games (two-handed words like "face-down card" confuse four-handed readers
  and the page doubles), separate pages (shared answers duplicated, old anchors and
  links split), tabs per section (more clicks, no Ctrl-F). Without the script every
  answer shows, labelled by game; **Both** is there for search and print.

Released and deployed **0.9.0** (tag `v0.9.0`, deployed 2026-12-11; the live log shows `hand log: /data/hand_logs (player ids: invite names)`; smoke-tested the same day by Claude's own invite `overlord_claudius`: a hand of each variant with a hint, an undo, a coach question and Review game, all four records in `/data/hand_logs` with `environment: production`, graded by `cardsim players`; the owner chose to keep 0.9.0 rather than call it 1.0.0): four-handed euchre in the web app (variant menu,
four-seat board, CFR bidding by default for bots, hints, reviews and the 4h coach line),
the four-handed studies and methods tournament, the **hand log** (every match hand logged,
locally too, tagged `environment`), and `cardsim players` with the local Players page
(PRs #67 to #78, listed under `feature/...` below). The Players page stays local-only on
the hosted site. The `coach-4h` line is not pushed to Langfuse yet, so the hosted 4h coach
uses its bundled default (`4h-1.1.0`). On top of
**0.8.1** (tag `v0.8.1`): FAQ wording for the bid-weighted play worlds
and the Dealing… wait (under "In 0.8.1" below), on top of **0.8.0** (tag `v0.8.0`): advice (Hint panel, coach, reviews) weighting
card-play worlds by the opponent's bid, `PIMCAgent(worlds="bid")`, the Dealing… spinner
and Fly suspend-when-idle (under "In 0.8.0" below), on top of **0.7.0** (tag `v0.7.0`):
the **Review game** button with its win-chance chart and coach 2.0.0's `review_hand`,
and the bots' linear suit rule with coach 1.4.0's suit reasons (under "In 0.7.0" below),
on top of **0.6.1** (tag `v0.6.1`): the FAQ page
and the suit-rule playouts study (under "In 0.6.1" below), on top of **0.6.0** (tag `v0.6.0`): coach versions with evals, tracing and a Langfuse
registry, the bid guard, plain-words explanations for bids and card play (coach
1.3.0), the Hint panel and coach giving the same figures, Clear in the coach panel, the
trump badge, a CI Docker build and deploys from release tags (under "In 0.6.0" below),
on top of **0.5.0** (tag `v0.5.0`): card-play rules (a guide-rules bot, the player
guide and findings), the coach's `review_play` and strong-dealer view, 12 live coach
tests, and the trick display in the web game (under "In 0.5.0" below), on top of
**0.4.1** (tag `v0.4.1`): invites kept in a file on the volume, managed
without restarts (under "In 0.4.1" below), on top of **0.4.0** (tag `v0.4.0`): the
chance-flips study, bots that call on a point count, CI, and study data for the hosted
Dashboard (listed under "In 0.4.0" below), on top of **0.3.1** (tag `v0.3.1`, the deployment guide and Fly progress notes) and
**0.3.0** (tag `v0.3.0`), the web app ready to host for friends
([docs/deploy.md](deploy.md)). Everything below went into 0.3.0 since 0.2.0:

- `feature/coach-live-fixes`: the first run of the coach against a live model
  (`claude-haiku-5-5`) found it recording invented face-down cards. `TableTracker.summary`
  now shows a turned-up but ungiven card as `??` and lists no legal moves until it is
  given, and the system prompt forbids guessing cards.
- `feature/project-docs`: this status file (replacing the untracked HANDOFF.md), design
  gotchas in AGENTS.md, the `study` project skill, pooled runs in
  `scripts/two_handed/analyse_bid_study.py`, and the live coach suite `pytest -m live` (3 scripted
  conversations against Haiku; it catches the invented-card bug on the old code).
- `feature/learned-rules`, `feature/player-rules`: `scripts/two_handed/suit_choice.py` and
  `scripts/two_handed/call_rule.py` (shared helpers in `scripts/two_handed/study_common.py`) fit readable
  suit-choice and call/pass rules, score them out of fold against the current agent, and
  print player guides (point count, call/pass chart, tree-size curve).
  `docs/prior_work.md` surveys prior work on turning solver output into player rules.
- `feature/findings-10k`: `ext_8k_w200` (deals 2000–9999) pooled with the pilot, written up
  in [docs/findings/bid_10k_w200.md](findings/bid_10k_w200.md). The pilot's findings hold.
  A linear suit rule gains +0.038 ± 0.002 per deal (non-dealer) and +0.048 ± 0.002 (stuck
  dealer) over `suit_strength`. The point count "3 per trump, +2 right bower, +2 per void,
  −2 per opponent face-up trump, call at 11" gains +0.048 ± 0.003 over `HeuristicAgent`
  out of fold (+0.056 with the linear suit rule). `call_threshold = 6.0` was the best
  strength threshold for the agent of that time.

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
  the suit-choice weights. The fitting code moved to `cardsim.analysis.two_handed.guides` (the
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
- `feature/playout-rules` write-up: `scripts/two_handed/playout_rules.py` played seeds 0–5999 of the
  10k study out twice (call / pass) with `PIMCAgent` on both seats, 100 worlds per card
  (`results/playouts_6k_w100`, 8,350 s on 10 cores), written up in
  [docs/findings/playouts_6k_w100.md](findings/playouts_6k_w100.md). Under own-view play
  the point count still beats `HeuristicAgent` (+0.053 ± 0.011 at 11, +0.069 ± 0.013 at
  12; 12 vs 11 +0.016 ± 0.009). Double-dummy play overstates the gain of calling by
  0.064 ± 0.017 per deal, concentrated at counts 9–13. Recommended threshold: 11 or 12
  (not 10).
- `feature/suit-rule-playouts`: `scripts/two_handed/suit_rule_playouts.py` played the same 6,000
  deals out with the linear suit rule's suit wherever it differs from `suit_strength`
  (1,538 deals; `results/suit_playouts_6k_w100`, about 11 min on 10 cores), written up in
  [docs/findings/suit_rule_playouts.md](findings/suit_rule_playouts.md). The rule, fitted
  per role on seeds 6000–9999 only, gains +0.036 ± 0.008 per deal for the non-dealer's
  call and +0.046 ± 0.009 for the stuck dealer in own-view play, as in the study (+0.038,
  +0.047): no measurable double-dummy bias for suit choice. In the whole bid (count ≥ 11)
  the non-dealer's switch is worth +0.006 ± 0.004 per deal, the dealer's +0.023 ± 0.006.
- `feature/linear-suit-default`: **the owner switched both seats to the linear suit rule
  (decision 2026-12-06).** `agents.pick_suit` / `suit_value` with per-role weights
  `SUIT_RULE_WEIGHTS` baked in from `suit_playouts_6k_w100`'s fit (deals 6000–9999; it
  reproduces all 12,000 picks of that run). `HeuristicAgent(suit_rule="linear")` is the
  default for both seats (so every web bot, `PIMCAgent`'s and `RulePlayAgent`'s bidder,
  the Hint panel and `cardsim advise` through the `heuristic` pass mode), and the count is
  taken in the linear suit. `suit_rule="strength"` (`StudySpec`, `evaluate_bid`,
  `--suit-rule` on `study` and `analyze-deal`) reproduces older runs. Results schema 1.2:
  manifests record `suit_rule`, records gain `linear_suit`, and `heuristic_rule` names the
  suit rule; `query.best_call_for` reuses a stored non-dealer pass value only from runs
  with the same dealer rule. The coach's bid `explain` block now names the bots' suit
  (`suit_rule`, a `value` per suit, `suit_choice` when another suit counts more) instead
  of the highest-count suit with a `suit_strength` tie-break. The playout scripts pin
  `suit_strength` for the runs they reproduce.

- `feature/hosting`: `play-web --public` for sharing with friends: invite links
  (`cardsim invite NAME`) that set a signed cookie, one game per browser with idle
  expiry and a cap, request-size and hint limits, at most 2 concurrent analyses,
  generic errors, a nonce CSP and other security headers, `/healthz`. Coach caps:
  daily dollar budget from response token counts (persisted), per-friend daily and
  per-minute limits, length cap, smaller `max_tokens`, trimmed history, fixed effort,
  `COACH_ENABLED` switch, "N questions left today" in the page. `Dockerfile` +
  `fly.toml` + [docs/deploy.md](deploy.md); the image was first built 2026-12-05 in a
  cloud sandbox (no Docker on the dev machine). Plain `play-web` is unchanged for local
  development.

In 0.4.0 (since 0.3.1):

- `feature/chance-flips` (Phase 0): `ChanceSolver` (`games/euchre/two_handed/chance.py`, pure Python,
  tested against a brute force) is an expectiminimax solver that keeps both hands known
  but draws face-down cards at random when they are revealed. Measured in
  [docs/findings/chance_flips_phase0.md](findings/chance_flips_phase0.md): about 80% of a
  bid's uncertainty is the face-down layout, so stratifying over the 495 opponent hands
  gains only about 1.25× (dropped). With 6–9 tricks left, today's double-dummy PIMC picks a
  different card in 4–14% of decisions, costing about 0.002–0.006 points each, with no
  bias in reported values. The exact solve costs 6–8× more per extra trick, out of reach
  at the bid. Cheaper variants (`chance_depth`, `chance_samples`) don't beat today's
  method: they either lose more to their own approximation or cost as much as the exact
  solve.
- `feature/count-bidder`: the owner chose the point count at 11. `HeuristicAgent` (and so
  both web bots, and `PIMCAgent`'s default bidder) now calls its `suit_strength` suit
  when `call_count` (3 per trump, +2 right bower, +2 per void, −2 per opponent face-up
  trump) is 11 or more; the old rule is `HeuristicAgent(call_rule="strength")`. On 10,000
  deals it matches the study's count exactly and calls 53.6% of the time (the strength
  rule: 61.6%). The stuck dealer is unchanged (always calls its `suit_strength` suit), so
  study pass values are unaffected. A study's `heuristic_action` follows the agent of its
  day: schema 1.1 records the rule in the manifest (`heuristic_rule`; older manifests are
  read as `suit_strength>=6`), the dashboard shows it, and runs with different rules don't
  pool. `scripts/two_handed/playout_rules.py` pins the strength rule it was run against.
- `feature/ci`: a GitHub Actions `check` job (ruff and pytest) on every PR, pre-commit
  ruff hooks, a PR template, and a ruleset that requires CI on `develop` and `main`, so
  merges go through PRs only.
- `feature/hosted-dashboard`: the hosted image reads study runs from the Fly volume
  (`--results-dir /data/results`) and caches the rendered Dashboard on disk, so the
  Dashboard and the coach's study lookups work when hosted (see "Sharing the web app").

In 0.4.1 (since 0.4.0):

- `feature/invite-file`: invites live in a file the server re-reads when it changes
  (`InviteFile`; `--invites FILE` or `$CARDSIM_INVITES_FILE`, in the image
  `/data/access/invites.txt`), so adding or revoking a friend takes effect at once with
  no restart and no copy of the list kept elsewhere (the owner found the secret-based
  list error-prone: a printed link didn't work until the secret was re-set in full).
  `cardsim invite NAME` adds to the file and prints the link (base from `--url` or
  `$CARDSIM_URL`, set in `fly.toml`), `--list` and `--revoke NAME` manage it; hosted,
  they run over `fly ssh console`. The entrypoint keeps the file's folder root-owned and
  group-readable, so the app reads invites but cannot change them. A file that stops
  parsing keeps the last good list. `CARDSIM_INVITES` still works for a fixed list
  (setting both is an error).

In 0.5.0 (since 0.4.1):

- `feature/play-rules`: the card-play study, phases 1–3 (see "Card play" under
  "Remaining work"; [docs/findings/play_rules.md](findings/play_rules.md),
  [docs/play_guide.md](play_guide.md)). Three lead rules in `RulePlayAgent` gain
  +0.348 ± 0.005 per deal over the heuristic's play and keep about half of PIMC's edge;
  `play-web --bot rules` and "Guide-rules bot" in the Opponent menu.
- `feature/coach-review-play`: the coach tool `review_play` (a look back at a card
  played), the strong-dealer (`pass_mode=omniscient`) line on close call-or-pass bids,
  and the live suite grown to 12 conversations (see "Coach").
- `feature/trick-winner-animation`: in the web game a finished trick stays on the board
  for 1.6 s with the winning card highlighted and a "You won the trick!" / "Bot won the
  trick" banner, before the bot's next lead appears. Your cards are not playable during
  the pause; a click on the trick skips it. Undo and a new hand clear it.

On `develop`, not released (since 0.8.1):

- `feature/variant-layout` (PR0 of the four-handed plan,
  [docs/four_handed_plan.md](four_handed_plan.md)): files only, no behaviour change.
  Two-handed code moved into per-variant subpackages (`games/euchre/two_handed/`,
  `analysis/two_handed/`, `assistant/two_handed/`, `assistant/coach_configs/two_handed/`,
  `web/two_handed.py` with `WebGame`, `tests/two_handed/`, `scripts/two_handed/`), and
  `cardsim/variants.py` registers the two-handed variant. Checked: the tools fingerprint
  (`672dc18f8ca8`) and coach locks are unchanged, and a seeded 6-deal study gives a
  byte-identical `records.csv` before and after.

- `feature/four-handed-core` (PR1): four-handed partnership euchre's rules, solver and
  bots, no app yet. `FourHandedEuchre` (stick the dealer, maker-only loners, the dealer
  keeps the upcard, play to 10), exactly uniform `determinize` (checked by a chi-square
  test against `enumerate_worlds`), a partnership double-dummy solver checked against
  `Minimax` (which now accepts a game's `side()`) with a numba port (0.10 ms per solve
  at the first trick, 11× Python), `HeuristicAgent` (M0, hand-set point count) and
  `PIMCAgent` (M1), and `cardsim simulate --config configs/four_handed_euchre.toml`.
  Pilot (1,000 duplicate deal pairs, seeds 100000+, 50 worlds): PIMC card play gains
  **+0.049 ± 0.016** points per deal over the heuristic's play with the same bids. The
  OpenSpiel cross-check in the plan was skipped (not installed). The heuristic's
  thresholds are unfitted (round-1 order rate 60%, alone 7%, makers make it 88%).

- `feature/four-handed-app` (PR2): **four-handed euchre in the web app.** The header
  title is now a menu (Two-handed / Four-handed euchre); each keeps its own match in the
  session (`VariantGames`, `/api/variant`, `play-web --variant`). The four-seat board:
  partner North, bots West and East with dealer and maker chips, the upcard (turned up or
  down), the trick by seat, bid buttons (Order up / Pick it up, alone, suits, Pass) and a
  click-to-discard step. `FourHandedTracker`, `advise` (bid, discard, play) and
  `review_hand` for four-handed give the Hint panel and **Review game** (your side's EV
  and win chance); undo and practice deals (your 5 cards, the upcard, optional other
  hands) work as in two-handed. No four-handed coach yet (PR3): the chat box says so.
  `position_seed` moved to `analysis/seeds.py` (two-handed seeds unchanged). The FAQ has
  a four-handed section; page and gate titles say "Euchre". Timing: a round-1 bid hint
  at 200 worlds ~0.1 s warm (0.7 s cold), a review ~0.4 s. Known limits: worlds are
  uniform (no inference from passes), a pass is valued with heuristic bidding after it,
  and when your partner goes alone the whole hand plays out at once (the board then shows
  only the last trick; the log has every card).

- `feature/four-handed-studies` (PR4): **four-handed bidding studies and their
  dashboard page.** `StudySpec.game` (default `two_handed_euchre`; a seeded two-handed
  study's `records.csv` is byte-identical before and after) and `cardsim study --config
  configs/four_handed_euchre.toml`. Eight roles per deal (`r1_seat1` … `r1_dealer`,
  `r2_seat1` … `r2_dealer_stuck`), each reached by forcing the earlier seats to pass, so
  every role sees random hands; a `reached` column marks the rows a table of heuristic
  bots would reach (`analysis/four_handed/study.py`, schema 1.3). Runs are listed and
  pooled per game (`list_runs(game=)`, `list-runs --game`; `load_pooled` refuses to mix
  games; the two-handed coach's `lookup_study_stats` and `best_call_for` only read
  two-handed runs). The four-handed page (`cardsim dashboard --variant four_handed`,
  `/dashboard?variant=four_handed`; plain `/dashboard` follows the session's variant and
  the nav links both pages): call rates by seat and round, order-up and call thresholds
  on `bid_count`, alone thresholds, and all positions vs reached positions with room for
  inference-weighted runs. The two-handed page is unchanged. Pilot `4h_pilot_2k_w200`
  (345 s on 10 cores), [docs/findings/four_handed_pilot.md](findings/four_handed_pilot.md):
  the heuristic bids about half as often as the solver; against heuristic bots the best
  thresholds are order up at 10 (dealer 9) and call at 7–9 in round 2 (heuristic 12 / 11),
  worth +0.01 to +0.11 per decision, and the dealer gains from going alone at 15
  (+0.10 ± 0.01). Not adopted: double-dummy bias, each seat a best response to the
  heuristic.

- `feature/four-handed-coach` (PR3): **the four-handed coach.** Coach configs are now
  per line (`coach_configs/two_handed/`, `coach_configs/four_handed/`), each with its
  own lock, default version and tools fingerprint; four-handed versions are
  `4h-X.Y.Z`, default `4h-1.0.0` (now `4h-1.1.0`, see below), and the Langfuse prompt is `coach-4h`
  (`coach_registry.py --line`). Sessions own tool dispatch (`TableSession` /
  `FourHandedSession` `tool_specs` and `run_tool`, the variant part `coach_tools`), so
  the agent is variant-free. `assistant/four_handed/` has the tools (set up the hand,
  record bids, discards and plays with the bid guard, `get_advice`, `review_bid`,
  `review_play` (a discard is reviewed by naming its card), `review_hand`,
  `explain_rules`) and plain-words reasons from the point count (order up 12, call 11,
  alone 17 with the right bower). `odds_in_words` / `cost_in_words` moved to
  `assistant/words.py`, the web chat to the `web/coach.py` mixin shared by both games.
  The four-handed web game has the coach (chat, Clear, resets on new hand, undo and
  practice deals); `cardsim assistant --variant four_handed`. Evals: `Case.variant`,
  scorers dispatch on the table, `evals/coach/cases_4h.toml` (10 cases); live run
  `CARDSIM_LIVE_COACH=4h-1.0.0 pytest -m live`: **10/10** on the second run (the first
  run gave 6/10; fixed a scorer bug on "order up" and told the coach to record another
  dealer's discard with no card). The two-handed tools fingerprint (`672dc18f8ca8`) and
  locks are unchanged. Left: push `coach-4h` to Langfuse and label it `production`
  (owner's call; until then the bundled 4h-1.0.0 is used), a Langfuse dataset for the
  4h cases (`--upload` refuses them for now), study lookups for the four-handed coach
  (PR4's runs are there: `list_runs(game="four_handed_euchre")`), and inference from passes in its worlds.

- `feature/four-handed-methods` (PR5): **the four-handed method comparison M0–M3.**
  `solvers/cfr.py` (generic external-sampling MCCFR, vanilla / Linear CFR / CFR+,
  exact exploitability for small games; Kuhn poker reaches < 0.02),
  `games/euchre/four_handed/cfr_bidding.py` (bidding abstraction of hand buckets per
  step, 16 numba DD leaf payoffs per deal computed in parallel, a single-seat
  best-response probe, `strategy.npz` export/load, `bid_likelihood` for M3),
  `CFRBidderAgent` (M2; `worlds="cfr"` is M3, via the new `world_weight` /
  `candidates` hook in `FourHandedEuchre.determinize` and `recommend_play`), optional
  per-seat overrides on `HeuristicAgent` (defaults unchanged),
  `analysis/tournament.py` (duplicate deals for any game with two sides, cross-play
  matrix, paired SE, DD control variate, `kind = "tournament"` runs),
  `analysis/match_value.py`, `analysis/four_handed/methods.py`, the driver
  `scripts/four_handed/methods.py`, and a **Methods** section on the four-handed
  dashboard (ranking, cross-play heatmap, head-to-heads, CFR probe curve, CFR call rates
  against the point count). Pilots (about 40 min on 10 cores), written up in
  [docs/findings/four_handed_methods.md](findings/four_handed_methods.md): against two
  heuristic bots, M3 **+0.178 ± 0.016**, M2 **+0.151 ± 0.016**, M1-pilot +0.103, M1
  +0.051 ± 0.011 points per deal (2,000 duplicate pairs); CFR bidding beats heuristic
  bidding by +0.100 ± 0.015 on the same deals; M3 over M2 +0.026 ± 0.012 head to head;
  no partner pair does worse together than apart; M1 vs M1 +0.001 ± 0.010. The bidding
  pilot's thresholds lose with the heuristic's play (−0.027 ± 0.012) and gain with PIMC
  play (+0.024 to +0.034); not adopted. CFR probe on 100k fresh deals: 0.006 (fit) /
  −0.004 (held out), from 0.36 for uniform bids.
- `feature/four-handed-full-tournament`: **the full-scale four-handed tournament**
  (`4h_methods_20k`, `4h_thresholds_20k`: 20,000 duplicate pairs per match, the same
  matrix as the pilot; about 5.5 h of compute). Against two heuristic bots: M3
  **+0.199 ± 0.005**, M2 **+0.185 ± 0.005**, M1-pilot +0.118, M1 +0.088 ± 0.004 (the
  pilot's 2,000 deals were a low block for every PIMC method; the differences moved
  less). CFR bidding over heuristic bidding +0.097 ± 0.005, about the same as PIMC play
  over the heuristic's play. **Settled:** M3 − M2 +0.014 ± 0.004 against M0 and
  +0.024 ± 0.004 head to head; the pilot's thresholds lose with heuristic play
  (−0.028 ± 0.005), H-mid equals the defaults there (+0.003 ± 0.004), and both gain
  about 0.03 with PIMC play. **Open:** H-mid vs H-pilot under PIMC play (+0.007 ± 0.004).
  `run_tournament(resume=True)` / `methods.py ... --resume` keeps finished chunks in
  `partial.jsonl` so a stopped run continues; the first 2,000 pairs reproduce the
  pilot's rows exactly. **Awaiting the owner's go-ahead:** a finer CFR abstraction or
  longer training, and a stronger field.
- `feature/four-handed-cfr-default`: **four-handed bots, hints and coach bid with the
  trained CFR policy (owner's decision 2026-12-08).** `4h_cfr_2m`'s `strategy.npz`
  (218 KB) ships in the package as
  `games/euchre/four_handed/strategies/4h_cfr_2m.npz` with its provenance (run id, 2M
  deals, training commit `e8df0d4`, sha256, probe) in `4h_cfr_2m.json`; it is in the
  wheel and the Docker image (`src/` is copied). `cfr_bidding.default_policy()` loads it
  once, `bid_distribution()` gives the probabilities over the legal bids (heuristic
  fallback under 20 training visits), `CFRBidderAgent()` uses it by default. The PIMC
  web bots are M2 (CFR bids sampled with the game's seeded generator, PIMC play
  unchanged; M3's worlds not switched on); the heuristic bots stay M0.
  `evaluate_bid(pass_mode="cfr")` (now the default) values a pass with CFR bidding
  after it, averaged exactly over the mixed choices (about 0.1 s for 200 worlds);
  `advise(bidder="cfr")` recommends CFR's most likely bid (`best`), adds a `cfr` block
  (probabilities, `call_probability`, `mixed`, `fallback`) and keeps `best_ev`; the
  review grades a bid CFR makes at least 20% of the time as `good`; the Hint panel shows
  "Recommended bid ... (it bids order up 70% · pass 30%)" and the expected points'
  choice when it differs. Coach **4h-1.1.0** (default; locked; tools fingerprint
  `48a541084b48` unchanged, so a minor version) teaches the CFR bid with the point count
  and carries the round-2 caveat (CFR calls 76–89% in round 2, partly a double-dummy
  artifact); `explain.cfr` and `review_bid`'s `your_bid_cfr_probability` back it.
  `play-web --bidder heuristic` / `assistant --bidder heuristic` restore point-count
  bidding. FAQ: "How do the four-handed bots bid?". `cases_4h.toml`: CFR slow-plays
  JH JD AH KH 9C left of the dealer (pass, then diamonds in round 2; passing is worth
  as much in EV), so `setup-then-advise` now expects "pass". Checked in the preview:
  bots bid, the hint shows the CFR line, the coach (4h-1.1.0, Haiku) answered "should I
  order it up?" from the CFR block (it once named the wrong suit for the count: a model
  slip worth an eval case), and the review grades bids. Live run
  `CARDSIM_LIVE_COACH=4h-1.1.0 uv run pytest -m live`: **10/10** on the first run. Not
  done: pushing `coach-4h` to Langfuse, a release.
- `feature/hand-log`: **the web app logs every match hand** (owner's goal: find where
  the family loses points and rate each player; too little data to train bots).
  Evaluated first: the per-hand game log the page shows is **not** enough (display
  strings: two-handed it never names your hand or the face-up cards; four-handed the
  bots' discards are hidden; no face-down cards, settings or undone moves), but the
  human's tracker record (`tracker.to_dict()`, which the web game already keeps) **is**
  enough to re-grade: `review_hand` reads only the tracker plus the world count,
  `pass_mode` and (four-handed) the bidder, and its worlds come from `position_seed`, so
  a replayed tracker gives the Review game button's exact grades. So the log persists
  that record plus small additions: the true deal and every action (luck vs skill,
  double-dummy), every move chosen with its time including undone ones and the line
  each undo discarded (first choices), hints / reviews / coach questions by event index,
  bots, bidder, `pass_mode`, samples, scores before and after, match and hand ids,
  version and git sha, player. `web/hand_log.py` (`HandLog`, `HandRecorder` mixin),
  `analysis/hand_logs.py` (`load_hands`, `rebuild`, `review_record`, `lines`),
  `play-web --hand-log [--hand-log-dir]` (now on by default everywhere, see below),
  `/data/hand_logs/YYYY-MM-DD.jsonl` on the volume, kept indefinitely, not sent to
  Langfuse; player id as for coach traces (`CARDSIM_TRACE_NAMES=1`: invite names).
  Practice deals are not logged; unfinished hands are logged `abandoned` (new hand dealt
  over one, session expired via `SessionStore(on_drop=)`, server stopped). A finished
  hand re-written after a later review or undo gets a higher `seq`. The Deploy Action
  passes `--build-arg GIT_SHA`. Fetching: [docs/deploy.md](deploy.md), "Hand log".
  Tests round-trip a scripted hand of each variant (with a hint and an undo) and match
  the live review's grades. Takes effect at the next release deploy (owner's call).
  The owner does not want a logging notice (2026-12-10).
- `feature/hand-log-dev`: **local play is logged too** (owner: "not just prod should be
  tracked"). `play-web` logs by default (`--no-hand-log` turns it off) to
  `.cardsim-state/hand_logs/`, and every record carries `environment`:
  `$LANGFUSE_TRACING_ENVIRONMENT` (`production` from `fly.toml`), else `development`.
  `play-web` now treats SIGTERM like Ctrl-C (`_stop_on_sigterm`), so `docker stop` and
  process managers still log hands in progress as `abandoned` (Fly's default stop signal
  is SIGINT, which already did). Checked with dev games of both variants played in the
  local browser (hint, undo, review, a partner alone, a euchre): every finished hand
  logged with `environment: development`, a SIGTERM stop logged the open hand, and
  `cardsim players` (PR #77) graded them. There is no staging app: only
  `cardsim-euchre` (production) exists.
- `feature/player-stats`: **player stats from the hand logs** (`cardsim players LOGS
  [--out results/players] [--samples 200] [--workers N] [--no-grade]`;
  `analysis/players.py`, `analysis/players_page.py`). Base stats per player and variant
  (hands, matches won, points for/against per hand, call / order-up / alone rates, made
  as maker, euchres suffered and inflicted, marches) and every decision graded offline
  with the Review game's review (`review_hand(timeline=False)`, new, skips the chart):
  first choices before an undo and final moves, points given up per decision for bids,
  discards and play apart, agreement with the best move, grade mix, leaks by decision
  type (bid by round, seat and point count; lead / follow / trump in / throw off), calls
  by point count against the analysis and CFR's call probability, luck after the deal
  against points given up, trend by month; standard errors, n, and faded figures under
  30 decisions or 20 hands. Graded hands are cached per hand, so reruns are incremental.
  `play-web` shows it at **Players** (local by default; `--players-public` on a public
  server, which the hosted `CMD` does not pass). `scripts/synthetic_hand_logs.py` writes
  test logs with bots standing in for players through the web game code path. Checked on
  240 synthetic hands (3 players × 2 variants × 40). **Open for the owner:** should the
  Players page also be on the hosted site? It names family members; it is local only
  until the owner says so (then add `--players-public` to the `CMD` and copy
  `results/players` to `/data/results/players`).

In 0.8.1 (since 0.8.0):

- `feature/faq-bid-worlds`: the FAQ's "Step 1" says card-play worlds are weighted by
  the bot's bid, and "Set up a deal" says dealing can take a few seconds.

In 0.8.0 (since 0.7.0):

- `feature/pimc-bid-worlds`: `PIMCAgent(worlds="bid")`, PIMC worlds conditioned on the
  opponent's bid (off by default; gain +0.003 ± 0.007 per deal over 4,400 deals, see "Card play" and
  [docs/findings/pimc_bid_worlds.md](findings/pimc_bid_worlds.md)).
- `feature/coach-bid-worlds`: **the Hint panel, the coach and the reviews weight their
  card-play worlds by the opponent's bid** (`advise(worlds="bid")`, the new default;
  `cardsim advise --worlds uniform` gives the old analysis; bids and the bots are
  unchanged). Decided by the owner 2026-12-06. On 3,630 play decisions the best card
  changes no more often than seed noise changes it, but against a caller the quoted EV
  drops by about 0.21 early in the hand (findings section e). The FAQ's limits, the
  coach's `explain_rules` biases text, README and AGENTS say so.
- `feature/dealing-indicator`: a Dealing… spinner on the Set up a deal page.
- `feature/fly-suspend`: `auto_stop_machines = 'suspend'` in `fly.toml`.

In 0.7.0 (since 0.6.1):

- `feature/linear-suit-default`: the bots pick the suit by the linear suit rule for
  both seats, results schema 1.2, and coach 1.4.0 explaining the suit by its suit value
  (see the entry under "Studies").
- `feature/review-game`: the **Review game** button, `analysis/two_handed/review.py`, the
  `review_hand` tool and coach 2.0.0, `production` in Langfuse since 2026-12-06 (see
  below). With this release the hosted app serves 2.0.0; before it, 0.6.1 kept its
  bundled 1.x coach whatever the label said.
- `feature/status-coach-2.0.0`: docs: `rollback` cannot cross a major version.

In 0.6.1 (since 0.6.0):

- `feature/faq-page`: an FAQ page in the web app (see "Web app").
- `feature/suit-rule-playouts`: the suit-rule playouts study (scripts and findings only;
  the app is unchanged).

In 0.6.0 (since 0.5.0):

- Coach evaluation and versions (`feature/coach-evals-pr1`, `-pr2`, `coach-bid-guard`):
  versioned coach configs, scorers, eval cases and runner, tracing (JSONL, Langfuse),
  the Langfuse registry with a `production` label, and coach 1.1.0's bid guard (see
  "Coach evaluation").
- `feature/consistent-advice`: the Hint panel and the coach draw the same worlds and
  give the same figures (see "Coach").
- `feature/coach-explanations`, `feature/coach-play-explain`: coach 1.2.0 (reasons for
  bids) and 1.3.0 (reasons for card play, `production` in Langfuse); 1.4.0 (the bots'
  linear suit rule in bid reasons) is the bundled default since 2026-12-06 (see "Coach").
- `feature/coach-clear`: a **Clear** button in the web coach panel (or `/clear` typed in
  the chat box) empties the chat and starts the coach afresh on the same hand
  (`WebGame.clear_chat`, `/api/chat/clear`; no model call, so no quota is charged).
  `cardsim assistant` takes `/clear` as well as `/reset`.
- `feature/trump-badge`: the called trump shows as a small badge on the trick area.
- `feature/ci-docker-build`, `feature/cd-fly-deploy`: CI builds the image and checks
  `/healthz`; pushing a `v*` tag on `main` deploys to Fly (see "Sharing the web app").
- `feature/trace-names`: `CARDSIM_TRACE_NAMES=1` makes the invite name the trace's
  player id (and Langfuse `user_id`) instead of a salted hash; the owner wants to see
  who asked ("me", "Dad"). Langfuse traces carry an environment:
  `LANGFUSE_TRACING_ENVIRONMENT`, else `development`; `fly.toml` sets both `production`
  and names on. Eval uploads were already tagged `sdk-experiment` by the SDK. The
  `Dockerfile` `CMD` now runs `--trace both`, so the hosted app traces every question
  (JSONL on the volume and Langfuse) from the next release deploy. Without the
  Langfuse keys `--trace both` now logs a warning and keeps JSONL only (it used to stop
  the server, which the CI Docker smoke test caught).

The review game (in 0.7.0):
- `feature/review-game`: a **Review game** button beside **Next hand** (and on a
  finished practice deal). It opens a review panel: every bid and card you chose,
  graded on what you could see then (`analysis/two_handed/review.py`: best, close to best = within
  2 SE, inaccuracy, mistake from 0.15 points given up, blunder from 0.5, forced), a
  chart of your chance of winning the hand after every move (double-dummy over 100
  worlds from your view, so both sides play perfectly from each point; exact at the
  end) with your moves marked by grade and a hover tooltip, and a table of your moves.
  About 4 s a hand at 200 worlds. Then it sends the coach a fixed request; **coach
  2.0.0** (new default) has the tool `review_hand` and answers with Overall, Best moves,
  Worst moves, Turning points and Advice. The page and the tool share one cached
  analysis (`tools.hand_review`), so their figures match. New eval case
  `web-coach-reviews-the-hand`; 2.0.0 is built on 1.4.0 and passed all 112 runs of the suite (14 cases × 8). A tool
  change is a major version, so 1.x configs no longer run (the eval and registry tests
  now use 2.0.0). 2.0.0 holds the Langfuse `production` label since 2026-12-06
  (prompt version 6, promoted with `--run` the 1.3.0-vs-1.4.0 run and
  `20261206T053621Z-2.0.0`: cases passed 102/104 → 112/112, no regressions; 1.3.0 is
  `previous`). `rollback` cannot go back to 1.x: those configs no longer match the
  code's tools, so it refuses; going back means reverting the code. The hosted app
  (0.6.1) keeps its bundled 1.x coach until the next release. The review covers one hand; a whole-match review (win
  chance of the match after each hand) was considered and not built.

Done and merged: game-agnostic core, two-handed euchre, double-dummy solvers (Python +
numba), PIMC, bid/play analysis and batch studies, query API and CLI, HTML dashboard,
table tracker and `advise`, LLM coach (`cardsim assistant`), browser game
(`cardsim play-web`), pilot study findings ([docs/findings/pilot_2k_w200.md](findings/pilot_2k_w200.md)).

Study runs live in `results/` (gitignored): `pilot_2k_w200` (heuristic dealer),
`pilot_2k_w200_omni` (omniscient dealer), `pilot_300_w200_nested` (nested dealer),
`ext_8k_w200` (deals 2000–9999, heuristic dealer; pool as `pilot_2k_w200+ext_8k_w200`),
`playouts_6k_w100` (own-view playouts of seeds 0–5999; `playouts.csv`, not a bid study),
`suit_playouts_6k_w100` (the same deals with the linear suit rule where its pick differs;
needs `playouts_6k_w100`). All of these used `suit_strength` for the suit (schema < 1.2).

## Remaining work

### Priorities (reviewed 2026-12-05)

In order of expected payoff. Details are in the sections below.

1. **Card play** (see "Card play"). Three lead rules keep +0.35 of PIMC's +0.64 per deal
   over the heuristic's play (the best bidding gain is about +0.05); the rules bot, the
   player guide and the coach's card-play reasons are done. Left: measuring the rules'
   parts against PIMC, and better rules for the rest of the gap.
2. **Condition PIMC's worlds on the bid** (see "Card play"): built as
   `PIMCAgent(worlds="bid")`, off by default
   ([docs/findings/pimc_bid_worlds.md](findings/pimc_bid_worlds.md)). The worlds now
   match the opponent's real trump count, but play gains nothing measurable:
   +0.003 ± 0.007 per deal over plain PIMC (4,400 deals). Done; the bots stay uniform,
   and the advice (Hint panel, coach, reviews) uses it since `feature/coach-bid-worlds`.
3. **Coach tools for card play:** done as coach 1.3.0's play `explain` block
   (`feature/coach-play-explain`, see "Coach"): the guide's rule per decision and the
   opponent reading are computed for `get_advice` and `review_play` rather than offered
   as separate tools, so the tool specs did not change.
4. ~~**Settle the suit-choice decision**~~: done 2026-12-06, both seats use the linear
   suit rule (`feature/linear-suit-default`).
5. **Finish the deployment** (see "Sharing the web app"); only commands are left.
6. **Coach explanations** (see "Coach"): plan agreed 2026-12-05,
   [docs/coach_explanations_plan.md](coach_explanations_plan.md). Bidding (coach 1.2.0)
   and card play (coach 1.3.0) are done; the further improvements, ranked, are under
   "Coach", "More explanation work"; the Hint panel is next.
7. **Coach versioning, evals and monitoring** (see "Coach evaluation"): PR 1
   (configs, scorers, cases, runner, baseline) and PR 2 (tracing, Langfuse registry,
   eval upload) done; PR 3 left. Not
   ranked against the others by the owner yet.

### Card play

Phases 1–3 of the plan ([docs/play_strategy_plan.md](play_strategy_plan.md), agreed with
the owner 2026-12-04) are done on `feature/play-rules`, written up in
[docs/findings/play_rules.md](findings/play_rules.md) with the player guide
[docs/play_guide.md](play_guide.md):

- **Three lead rules** (`RulePlayAgent`, `cardsim play-web --bot rules`): lead trump with
  two boss trumps, or as caller with the top trump and one more; otherwise lead
  off-suit, not into a higher face-up card of the opponent's, from a covered stack
  first, lowest first. On 20,000 held-out deals they gain **+0.348 ± 0.005** per deal
  over the heuristic's play (`rules_vs_h_20k`); against PIMC +0.347 ± 0.018 (54% of PIMC's own +0.64; `rules_vs_pimc_2k_w100`). Not leading into the opponent's
  face-up cards is most of it (+0.25); preferring a covered stack between equal cards
  +0.04. Following, trumping in and discarding are already right in the heuristic:
  every alternative tried lost.
- **Reading the opponent:** a caller holds +0.29 ± 0.004 more trumps than the uniform
  odds expect (+0.47 early), a stuck dealer +0.26. Weighting each unseen trump by
  w ≈ 2.8 (called), 2.6 (stuck), 1.3 (passed), 0.84 (never bid) fixes the odds
  (`play_calibration_20k`). Player version: "after a call, assume one more trump".
- The pilot logger's duplicate decision ids are fixed (`play_study.load_log` repairs old
  runs); two pilot tables changed, not the headline.

Left:

- **Condition PIMC's worlds on the bid** (priority 2, `feature/pimc-bid-worlds`):
  `PIMCAgent(worlds="bid")` draws the opponent's hand with each trump w times as likely
  (`TRUMP_WEIGHTS` by `opponent_bid`; exact draw in sample mode, weighted worlds when
  enumerating). Off by default, bit-identical when off. The conditioned worlds remove
  the trump excess (called +0.297 → −0.016 ± 0.013, stuck +0.249 → −0.026;
  `bid_worlds_calibration_2k`). Against plain PIMC: **+0.003 ± 0.007** per deal
  (`bid_worlds_pilot_400_w100` + `bid_worlds_4k_w100`, 4,400 held-out deals, 100
  worlds), so the bot's default stays uniform. The advice uses it: `advise` defaults to
  `worlds="bid"` (`feature/coach-bid-worlds`, owner's decision 2026-12-06). On 3,630
  play decisions at 200 worlds (`advice_bid_worlds_200`) the best card changes as
  often as with a second uniform seed early (26% against 24%, close calls) and in 0.6%
  of decisions late; against a caller or a stuck dealer the quoted EV drops by
  0.21 early and 0.06 late and the caller's P(make) rises by 7 points early. Whether
  the hosted bot should use bid worlds too is open (no gain measured). Rejecting
  worlds against the count rule was considered and set aside: it needs each world's
  bid-time hand and assumes the opponent is our bot (see the findings).
- **Against PIMC, the rules' ablation and the source A/B are not measured:** effects of
  0.02–0.04 need about 10,000 deals per variant (about 1.3 h each at 100 worlds). Ask
  the owner before running. The source A/B inside `PIMCAgent` (tie-break among
  near-equal cards) is likewise open.
- Coach tools: done (coach 1.3.0's play `explain` block, see "Coach").
- Better rules for the rest of the gap: PIMC still leads differently from the rules in
  about half its leads; the trees found no further simple split that paid.

### Studies

- **Decided 2026-12-06: the linear suit rule is the bots' suit choice for both seats**
  ([suit_rule_playouts.md](findings/suit_rule_playouts.md), `feature/linear-suit-default`).
  In own-view playouts it gains +0.046 ± 0.009 per stuck deal for the dealer and
  +0.036 ± 0.008 on the non-dealer's suit choice (+0.006 ± 0.004 in the whole bid at
  count ≥ 11). Every study before this, and `playouts_6k_w100`, has a `suit_strength`
  dealer: about 0.025 per deal more generous to passing.
- Follow-ups of the switch: the dashboard's and `guides.call_guide`'s point count is still
  fitted and shown on `best_strength_suit`; for new runs it could use `linear_suit`. No
  study has been run with the linear dealer yet (a new pass-value baseline would need one;
  ask the owner before a long run).
- ~~Check the linear suit rule under own-view play~~: done (`suit_playouts_6k_w100`).
- Test a rounded, player-friendly version of the linear suit rule.
- Measure strategy fusion with ISMCTS or CFR.

### Chance flips (face-down cards as chance, not known)

- Phase 0 recommends keeping double-dummy PIMC (see the findings page). Revisit only with
  a pruned, compiled expectiminimax (Star1/Star2 on chance nodes), to measure the early
  hand and the bid.

### Coach evaluation

Plan agreed with the owner 2026-12-05: [docs/coach_eval_plan.md](coach_eval_plan.md),
on `feature/coach-evals`. Langfuse Cloud (Hobby plan, free) for traces, experiments and
feedback, built on OpenTelemetry; scorers are plain Python with no vendor import; the
hosted app also keeps a JSONL trace log on the Fly volume. Coach versions are config
files in git (prompt, model, effort, tools fingerprint), loadable by name and compared
side by side offline; Langfuse prompt labels act as the registry, so `production` can be
promoted or rolled back without a redeploy. No online A/B tests.

Done on `feature/coach-evals-pr1` (PR 1, no Langfuse): coach version `1.0.0` in
`assistant/coach_configs/` (locked; `scripts/new_coach_version.py`), `Assistant(coach=)`,
scorers (`assistant/scorers.py`), the 12 live conversations as eval cases
(`evals/coach/cases.toml`), the runner (`assistant/evals.py`, `scripts/coach_eval.py`:
repeats, several `--coach` at once, `--compare`, `--rescore`), and `pytest -m live` on
the same cases. **Baseline on Haiku, low effort: 55/60 case runs pass (91.7%), $0.08
for the whole run.** The failures are real slips: recording the bid it just
recommended (about 13% of setup turns) and once skipping `review_play` in the web
coach. Details in the plan's "Baseline" section.

Done on `feature/coach-evals-pr2` (PR 2): `assistant/tracing.py` (`NullTracer`,
`JsonlTracer` with 90-day daily files, `LangfuseTracer` on the Langfuse SDK 5.3 /
OpenTelemetry, one shared trace id; `--trace off|jsonl|langfuse|both` on `assistant`
and `play-web`, off by default), `assistant/registry.py` + `scripts/coach_registry.py`
(`push`, `status`, `promote` gated on a saved eval comparison, `rollback` via a
`previous` label), the web app following the `production` label (`--coach auto`,
bundled config only, logged fallback to the default), and `scripts/coach_eval.py
--upload` / `--upload-run` (dataset `coach-cases`, one experiment per coach replayed
from the saved run, no new model calls). The `langfuse` package is the `trace` extra,
installed in the Docker image. Details in the plan's "PR 2 as built".

Left: PR 3 (online scores, feedback buttons, weekly judge review with
its calibration, trace-to-case). Hosted tracing is already on (`--trace both` in the
`Dockerfile` `CMD`, turned on by the owner before the notice since the invites are
family); the owner does not want a logging notice (2026-12-10). For the hosted app
the owner sets the Fly secrets `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`,
`LANGFUSE_BASE_URL` (optionally `CARDSIM_TRACE_SALT`); the SDK also accepts
`LANGFUSE_HOST` for the URL. Grow the cases toward 25.
A tool spec change now needs a new major coach version (a test fails until there is
one). Open for the owner: Langfuse region, the online judge model, a feedback comment
box.

Done on `feature/coach-bid-guard`: **coach 1.1.0, the bid guard**, now the default.
`record_bid` accepts only a bid the player's current message names. On 10 runs of every
case it lifts cases passed from 95.0% to 99.2% (+4.2 ± 2.2), with no regressions; the
own-advice slip is gone (the guard blocked it in 6 of 60 setup turns, and the coach then
asked what was bid). The remaining slip: sometimes answering a look-back without
`review_play` (1 in 10 runs of a review case). Details in the plan's "Coach versions".

### Coach

Done on `feature/coach-explanations` (2026-12-05): **coach 1.2.0, explanations for
bids**, from the plan [docs/coach_explanations_plan.md](coach_explanations_plan.md)
(agreed with the owner: numbers stay as one trailing line, bidding first, the
"what has to go right" scenario contrast waits until bids and play are judged).

- `cardsim.assistant.two_handed.explain.explain_bid` adds an `explain` block to `get_advice` and
  `review_bid` for bids when the coach version has `explain = true`: each suit's point
  count part by part, the facts it leaves out (off-suit aces, the left bower, low
  trumps, opponent face-up bowers), what the count would do against what the analysis
  does, reasons when they differ, the odds in words, how often the stuck dealer is
  euchred after a pass and what calling needs to beat passing, and for a review the cost
  in words. Tool specs are unchanged (same fingerprint), so 1.1.0 still runs and sees
  the old results.
- The 1.2.0 prompt answers: the move in bold, why (the count), the risk in words, then
  one line of figures.
- Scorers `cites_reason` and `grounded_count` (monitors).
- 1.2.0 was the default and held the Langfuse `production` label from 2026-12-06
  (promoted on the saved run `20261206T003109Z-1.1.0-vs-1.2.0`) until 1.3.0 replaced
  it (below). Eval against 1.1.0 (12 cases × 10): no scorer outside its
  interval; details in [coach_eval_plan.md](coach_eval_plan.md), "Coach versions".
- `registry.push` no longer reports an old version as changed because of a later
  config field at its default (`explain` on 1.0.0 and 1.1.0).
- Card play followed in coach 1.3.0 (below). The owner should read a few 1.2.0 answers
  next to 1.1.0's.

Done on `feature/coach-play-explain` (2026-12-05): **coach 1.3.0, explanations for card
play**, the second half of phase 2 of the plan.

- `cardsim.assistant.two_handed.explain_play.explain_play` adds an `explain` block to `get_advice`
  and `review_play` for plays when the coach version has `explain_play = true` (a new
  config flag, so 1.2.0 still sees play results without it): the play guide's rule or
  following habit that applies (`guide_pick`, from `RulePlayAgent.choose`, with the
  habits named for its fallback), its wording and measured gain (`GUIDE_RULES`); facts
  about every legal card from visible cards only (trump or which off-suit, boss or how
  many cards beat it and which of those are face up on the opponent's side, hand or
  covered or bare stack, leads into a higher face-up card, wins the trick / cheapest
  winner); `agree` (equal cards, such as JH and JD when you hold both, count as
  agreeing); when the guide and the analysis differ, how the two cards differ, what the
  guide's card costs in words and how often the two differ in the study; the opponent
  reading (`read_opponent`: the chance their hand holds a trump, corrected for how they
  bid with the weights of findings section e, plus the player's habit); tricks each
  side still needs; the odds in words. A review adds the cost in words, whether the
  player's card was the guide's, and how it differs from the best card.
- `play_features` gained `TRUMP_WEIGHTS`, `opponent_bid` and `weighted_trump_odds`
  (Fisher's noncentral hypergeometric), ready for conditioning PIMC's worlds on the bid
  (priority 2).
- The 1.3.0 prompt teaches card play like bids: the card in bold, the guide's rule
  (and, when the analysis differs, one or two differing facts and the cost), the
  opponent reading when it bears on the choice, then one line of figures; facts about
  cards only from the explain block.
- New monitor scorer `cites_play_reason`; the bid scorers `cites_reason` and
  `grounded_count` now look only at bid explain blocks. New eval case
  `explains-a-lead` (13 cases).
- `cost_in_words` said "1 point every 1 hands" for losses of 0.5–0.75; it now says
  "about 2 points every 3 hands".
- 1.3.0 was the default (`DEFAULT_COACH_VERSION`) until 1.4.0. Eval against 1.2.0 (13 cases × 8 on
  Haiku, run `20261206T043206Z-1.2.0-vs-1.3.0`, rescored): cases passed 92.3% → 94.2%,
  no scorer outside its interval, `cites_play_reason` 100%; details and the two drafts
  the comparison rejected in [coach_eval_plan.md](coach_eval_plan.md), "Coach versions".
  `grounded_numbers` now accepts figures quoted in a tool's text.

Done on `feature/linear-suit-default` (2026-12-06): **coach 1.4.0, the bots' suit rule**.
The bid `explain` block names the suit the bots now pick (the linear suit rule, by suit
value) instead of the highest-count suit, and 1.4.0's prompt explains the suit by its
suit value (`explain.suit_rule`, `explain.suit_choice`) and the call by the count; the
count tie-break is gone. Tool specs unchanged. **1.4.0 is the default
(`DEFAULT_COACH_VERSION`); not promoted in Langfuse (`production` is still 1.3.0: the
owner promotes).** Eval against 1.3.0, both on the new explain code (13 cases × 8 on
Haiku, run `20261206T052050Z-1.3.0-vs-1.4.0`): cases passed 98.1% → 100% (+1.9 ± 1.3),
no gate scorer dropped; monitors `cites_reason` 98.6% → 95.6% (−3.0 ± 2.9) and
`no_tool_errors` 91.6% → 87.5% (−4.1 ± 2.9, card-recording and `review_play` calls the
prompt change does not touch), both within noise. Details in
[coach_eval_plan.md](coach_eval_plan.md), "Coach versions".

#### More explanation work (ranked 2026-12-05)

Ranked by how much each would help a player, highest first. Card play (the first item
of the list) is done above.

1. **The Hint panel in the web app.** It shows expected points and odds only. The bid
   explanation needs no model, so the panel could show the point count, its parts and
   the odds in words for free; plays likewise, now that their explain block exists.
2. **Why a close call is close** (phase 3 of the plan). Today a close call says "either
   is fine". The analysis already plays out about 200 deals; it could report which
   hidden-card fact decides it, e.g. "diamonds is better unless the opponent holds the
   left bower, about 1 deal in 4".
3. **The "strong dealer" line** still reads as analysis jargon ("against a dealer who
   always found the best suit, passing would be worth −0.12"). In plain terms: "passing
   is only safe if the dealer is likely to pick a bad trump suit". A small prompt and
   tool-wording change.
4. **The coach's rule and method text** (`explain_rules`) uses "double-dummy",
   "strategy fusion" and "standard error"; the prompt says to avoid jargon but the
   source text is full of it. A plain-language rewrite would improve answers to "how
   sure is this?".
5. **Study lookups** ("how often does a hand like mine make it?") come back as averages
   and a count; they could read "in 1,244 hands like yours, calling was right about
   half the time".
6. **The stuck dealer's choice of suit.** The point count alone picks the suit there.
   The study's suit-value rule picks the best suit more often (82% against 76%), and its
   parts would explain why off-suit aces pull toward a different trump.

Honesty caveat on 1.2.0's bid reasons: when the count and the analysis disagree about
calling versus passing, the reasons come from the suit-value table, which measures how
good a suit is, not how much calling beats passing. The off-suit-aces note says so; the
other reasons are fair but approximate.

Done on `feature/coach-review-play` (2026-12-05):

- `review_play` looks back at a card the player played ("should I have led trump
  there?"), like `review_bid`: it replays the hand to just before that play and reports
  `your_play_was_best`, `ev_lost`, the best card, `close_call`, `forced` and `you_led`.
  The model names the play by trick number or card; with neither, the most recent play.
  It is read-only, so the web coach has it too.
- `strong_dealer`: for the non-dealer's bid, when passing is best or within 2 SE of the
  best call, `get_advice` and `review_bid` also run `pass_mode=omniscient` on the same
  worlds and add its pass value and best option. The prompt has the coach add one line
  after the default figures (a real dealer falls between the two). This costs a second
  analysis only on those bids. Ask the owner if it should be more or less prominent.
- The live suite (`pytest -m live`) has 12 conversations: setup and advice, unknown
  turned-up cards (yours, and both seats at once), hypothetical moves, `review_bid`,
  `review_play` (most recent and an earlier trick, and the read-only web coach), the
  left bower, one-round bidding, not guessing a face-down card, and speaking as "you".
  All run at `low` effort (`CARDSIM_LIVE_EFFORT` to change). All 12 passed twice
  against `claude-haiku-5-5` on 2026-12-05.
- A known slip the suite can trip on: after "set up this hand", Haiku sometimes records
  the bid it just recommended, as if the player had made it. Measured on the setup turn
  alone: 1 in 35 runs on `develop`, 4 in 40 on this branch after the prompt and the
  `record_bid`/`record_play` descriptions were told never to record the coach's own
  advice (not a significant difference). Fixed in coach 1.1.0 by a code guard rather
  than the prompt (see "Coach evaluation").

Done on `feature/consistent-advice` (2026-12-05): **the Hint panel and the coach give
the same figures.** Before, the hint seeded its worlds with the hand number and the coach
with 0, and the coach could pick its own world count (and exceed the hosted 300 cap), so
the two disagreed by up to ~0.2 points per option and recommended a different bid in 5 of
40 opening decisions (all close calls). Now `advise` seeds from the position by default
(`position_seed`: a hash of the rules, the initial view and the events), the web page
sends the Hint panel's world count with each chat message, and the web coach always uses
it (`TableSession.fixed_samples`, capped by `max_samples` = the hint cap). So the hint,
`get_advice`, and `review_bid`/`review_play` looking back at the same decision draw the
same worlds. `cardsim advise --seed` now defaults to the position seed too. The coach
can still quote `strong_dealer`, which the hint panel doesn't show.

Left:

- Known model slips at low effort: speaking as the player, rules misstatements and
  recording its own advice. The prompt covers each and the live suite checks them; add a
  live test for any new slip.

### Web app

- Done on `feature/faq-page` (2026-12-06): an **FAQ** page (`/faq`,
  `web/static/faq.html`, in the nav; the Hint panel links to it): rules, using each page,
  terms (EV, P(make), ±, worlds, the point count, stuck and strong dealer, the coach's
  "1 time in 6" wording), worked puzzles (Pass's P(make) is the dealer's; call beats pass
  when P(make) > P(dealer euchred) + 1/3), method and limits. Its figures are written by
  hand: update it when the rules of thumb, the bots or the coach's wording change. Add
  questions friends actually ask. Since `feature/faq-four-handed` it covers both games
  (see "Current state"): put an answer that differs by game in a `data-v` block, keep
  shared answers outside them, and never rename an anchor (the test lists the old ones).
- Done on `feature/dealing-indicator` (2026-12-06): **Deal it** on the Set up a deal
  page shows a spinner and "Dealing…", locks Deal it and Clear, and shows a note that
  setting up takes a few seconds, until the hand opens (or an error shows).
- A stronger suit choice for the bots: the linear suit rule (both bots bid with
  `HeuristicAgent`, which now calls at count ≥ 11 but still picks the `suit_strength`
  suit).
- An auto-hint toggle, match history, saved practice setups.

### Sharing the web app

The owner wants a link friends can open, safe for the owner, with AI spending capped.
Done on `feature/hosting`: access gate, per-user sessions, coach caps, Docker and Fly
config, deploy guide, study data on the volume. Left:

- **Deployed: 0.8.1 is live at `https://cardsim-euchre.fly.dev`** (FAQ wording), by
  the `Deploy` Action (run 47721058529 on the `v0.8.1` tag push; all steps passed,
  including its `/healthz` smoke check). Checked after it from outside: `/healthz` 200
  (`/faq` is behind the invite gate, so its text was not checked from outside).
- 0.8.0 (2026-12-06; advice
  weighted by the opponent's bid, the Dealing… spinner, `auto_stop_machines =
  'suspend'`), by the `Deploy` Action (run 47699714329 on the `v0.8.0` tag push; all
  steps passed, including its `/healthz` smoke check). Checked after it from outside:
  `/healthz` 200, one machine `started`. Still to check: a visit after ~10 idle minutes
  is fast and `fly machines list` shows the machine `suspended` when idle (suspend
  resumes from a memory snapshot instead of a cold boot).
- 0.7.0 (2026-12-06, the
  Review game button and coach 2.0.0, which holds the Langfuse `production` label), by
  the `Deploy` Action (run 47615776693 on the `v0.7.0` tag push; all steps passed,
  including its `/healthz` smoke check). Checked after it from outside: `/healthz` 200.
- 0.6.1 (2026-12-06, the FAQ
  page), by the `Deploy` Action (run 47612870569 on the `v0.6.1` tag push; all steps
  passed, including its `/healthz` smoke check). Checked after it from outside:
  `/healthz` 200, and `/faq` without an invite gives the invite-only page (403) rather
  than the API's 401 for an unknown path, so the new route is served.
- 0.6.0 (2026-12-06) was the first
  release deployed by the `Deploy` Action (run 47609941992 on the `v0.6.0` tag push:
  ruff + pytest, `flyctl deploy`, `/healthz`). Checked after it: machine version 3,
  `/healthz` 200, `cardsim.__version__` 0.6.0 on the machine, the staged `LANGFUSE_*`
  secrets now deployed, the logs show "coach: version 1.3.0 from Langfuse prompt version
  4", "coach tracing: both" and both invites kept. 0.5.0 (2026-12-05, machine version
  2) was deployed by hand. The health check
  fails for about 15 s at start while the solvers warm up; that is expected.
  ([docs/deploy.md](deploy.md); how deploys work is at its top). Releases now deploy
  through the `Deploy` Action on the tag push; run any manual `fly` command from a
  clean checkout of `main` (the `hosting` worktree, `.claude/worktrees/hosting`).
  - Set up: the `euchre-sim` Anthropic workspace ($10 monthly spend limit) and its key,
    set as the only Fly secret, `ANTHROPIC_API_KEY` (the app's coach budget is $0.30 a
    day, about $9.30 a month at most). App `cardsim-euchre` (personal org, `iad`), one
    machine (`8572740b435708`, suspended when idle), volume `cardsim_data`
    (`vol_vjyjwzymyg9ydqov`, 1 GB), shared IPv4 and dedicated IPv6.
  - Checked after the first deploy: the image built on Fly's builder (255 MB); `fly logs`
    show the solvers warming up, "0 invite(s)", the coach on; `/healthz` is 200, the
    site and a bad `/join/` link give the invite-only page (403) and the API refuses
    without an invite (401). On the machine, the server runs as uid 1000,
    `/data/access` is `root:app` 750, and a `fly ssh console` shell sees
    `CARDSIM_INVITES_FILE` and `CARDSIM_URL`, so `cardsim invite` works there as
    documented.
  - Study data copied 2026-12-05: the four bid-study runs (14 MB) are in
    `/data/results`; on the machine the Dashboard built in 12.3 s with all 5 runs (the
    four plus the pilot+ext pool) and is cached, and `lookup_study_stats` answers
    (16,000 decisions). Playout runs in `results/` are not copied (the Dashboard skips
    them).
  - Next: the owner invites themself (`fly ssh console -C "cardsim invite me"`), opens
    the link and looks at the Dashboard; then invites friends.
  - What bills: the volume (cents a month) and the machine while it runs (it stops when
    nobody is playing). To pause, see the guide's "Pausing so nothing bills".
- **Dashboard when hosted:** decided 2026-12-05 (owner picked this over Postgres, a
  static page, or hiding it): the study runs are copied onto the Fly volume and the
  image runs with `--results-dir /data/results`, so the Dashboard page and the coach's
  study lookups both work. The rendered page is cached in
  `/data/results/.dashboard-cache/`, so it is built once per data change (~10 s) rather
  than on every cold start. Copy steps: [docs/deploy.md](deploy.md), "Study data".
- Done: a CI job, `docker` in `.github/workflows/ci.yml`, builds the image on every PR
  (build only, never pushed; GitHub Actions layer cache) and starts it to check
  `/healthz`, so a broken `Dockerfile`, entrypoint or dependency fails on the PR rather
  than at `fly deploy`. Only `check` is required by the ruleset; adding `docker` is the
  owner's call.
- **Automatic deploys**: `.github/workflows/deploy.yml`
  deploys on a pushed `v*` tag (or Run workflow on a tag, to redeploy or roll back),
  only for commits on `main`, after ruff + pytest, one deploy at a time, then checks
  `/healthz`; the deploy job runs in the GitHub environment `production`. It first ran
  for 0.6.0 on 2026-12-06 and succeeded. The `FLY_API_TOKEN` repository
  secret was set 2026-12-05 (a deploy token for `cardsim-euchre`, named
  `github-actions`, expiring after one year: recreate it then, see
  [docs/deploy.md](deploy.md), "Automatic deploys"). Optional: required reviewers on
  `production`.

### Later phases

- Match-level, score-aware decisions to `target_score` (`analysis/match_value.py` has
  the match-win table `W[a, b]`; nothing uses it to decide yet).
- CFR or ISMCTS to remove strategy fusion and get mixed or bluffing strategies (CFR now
  exists for four-handed bidding only: `solvers/cfr.py`, `four_handed/cfr_bidding.py`).
- Opponent modelling from bids (PIMC ignores what a pass or call signals). The card-play
  pilot measured the size of it (callers hold 0.3–0.5 more trumps than uniform worlds
  assume); the trump-count part is `PIMCAgent(worlds="bid")` (see "Card play"). Inference
  from the opponent's plays (beyond showing out) is not done.
- Faster bid analysis: quick-trick bounds, all 4 trump suits per world in one compiled call.
- More games: four-handed euchre ([docs/four_handed_plan.md](four_handed_plan.md):
  PR0–PR5 and the full-scale tournament done; follow-ups, each needing the owner's
  go-ahead: a finer CFR
  bidding abstraction (off-suit kings, second suit in round 2, learned discard) with a
  larger probe, M2/M3 against a stronger field (the web bots now bid by CFR, M2),
  M3's bid-weighted worlds for the web bots, score-aware bidding with `match_win_table`, and DMC self-play);
  3-handed euchre and other decks via `DeckSpec` are not planned.

### Decision datasets (ML data plan)

The plan (local to the owner, 2026-12-10): S1 schemas and `data check` (done), S2 log
shipping with `play-web --ship-logs`, pull and restore (done), S2b the bucket on AWS S3
instead of Tigris, set up by `scripts/aws_storage.py` with scoped IAM users (done; live
since 0.10.0); S3
human rows and `cardsim players` on the decision table (parity with today's
`players.json`; done); S4 `cardsim data forget` (built, `feature/forget`); D1 the two-handed generator (`2h-mix`: PIMC
self-play and PIMC against the heuristic and rule bots, ε = 10%, 100-world play labels,
400-world reference labels on test; built, `feature/decision-datasets`) and v1, 1M
plays (~55k deals; done and pushed 2026-12-16);
D2 ≥ 2M plays with bids labelled (the owner, 2026-12-13; done 2026-12-18, `generated/2h-mix/v2/`). Decided: coach traces are
not shipped for now; names stay in `derived/` as in `raw/`; v1 has no bid labels, D2
(v2) labels them on top of v1 (`--reuse v1`).
Local `development` logs ship with `cardsim data ship-dev` (built,
`feature/ship-dev-logs`; the first upload is the owner's). Play labels use `worlds="bid"`, the plan's default. Four-handed has an
infoset layout (human rows); a four-handed generator would use it.

## Key numbers

- Double-dummy solve of a 12-trick hand: ~2.5 ms numba, ~30 ms pure Python.
- Bid evaluation: ~17 ms per world for the non-dealer (5 solves).
- Studies at 200 worlds on 10 cores: ~1.2 s wall per deal for heuristic or omniscient
  pass mode (2k deals ≈ 40 min, 10k ≈ 3.3 h); nested with 20 inner worlds ≈ 9.7 s per deal.
- Own-view playouts (`playout_rules.py`, `PIMCAgent` on both seats, two hands per deal):
  ~7 s per deal on one core at 100 worlds per card, ~14 s at 200; ~1 s wall per deal on
  10 cores at 100 worlds (6k deals ≈ 2.3 h on a shared machine). `suit_rule_playouts.py`:
  ~3.9 s per playout on one core, ~0.4 s wall per deal on 10 cores.
- Bid-time worlds: C(12,4) × 8! = 19,958,400, so bids are always sampled; enumeration
  (`max_exhaustive`, default 2000) only happens late in a hand.
- Four-handed (PR5): a CFR bidding deal record (16 numba DD solves) ~1.1 ms on one core;
  MCCFR traversal ~12 µs per deal; 2M training deals ≈ 11 min on 10 cores. Duplicate
  pairs: the 18-match pilot (2,000 pairs each, M3 seats ~4× an M1 seat for 8 candidate
  worlds) took 23.5 min on 10 cores; heuristic-only matches are nearly free. The full
  18-match run at 20,000 pairs: 5.1 h of compute (each M3 cell ~17–21 min on 10 workers);
  the threshold run 27 min on 7 workers. Ten workers plus other sessions swapped a 16 GB
  laptop: use 7, keep it on power with the lid open.
