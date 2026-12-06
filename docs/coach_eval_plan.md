# Plan: versioning, evaluation and monitoring for the coach

The coach (`cardsim.assistant`, the chat panel in `play-web` and `cardsim assistant`) is
checked today only by the live suite (`pytest -m live`, 12 scripted conversations
against `claude-haiku-5-5`). That catches known slips, but it is pass/fail, run by hand,
not tied to a coach version, and says nothing about how the coach behaves for friends on
the hosted app. This page plans three things:

- **Versioning:** a coach version (prompt, model, effort, tools) is a named object that
  can be loaded, compared with another, promoted and rolled back, and every answer is
  traced to the version that produced it.
- **Offline evaluation:** a versioned set of cases with known right answers, run
  several times per case, scored and compared between coach versions before a release.
- **Online monitoring:** every question on the hosted app is traced and scored, with
  player feedback, so drift and new slips show up without anyone reporting them.

> **Status (2026-12-05):** PR 1 is built: phase 1's coach configs, phase 2's scorers
> (without the LLM judge) and phase 3's cases and runner. Baseline:
> [below](#baseline-coach-100-2026-12-05). PR 2 is built: the Langfuse registry,
> phase 3's `--upload` and phase 4's tracing ([as built](#pr-2-as-built-2026-12-05)).

Agreed with the owner (2026-12-05):

- **Platform: Langfuse Cloud, Hobby plan** (free, no credit card, so it cannot bill).
  Chosen over self-hosted MLflow (no hosted server for live traces without Databricks,
  and the owner already knows it) and over LangSmith, Phoenix and Braintrust, partly as
  a resume builder: Langfuse is the leading open-source LLM observability tool and is
  built on OpenTelemetry, which carries over to any vendor.
- **No lock-in:** scorers are plain Python with no Langfuse import; the hosted app also
  keeps its own JSONL trace log on the Fly volume as the source of truth.
- **Registry:** coach configs are versioned files in git; Langfuse prompt management
  holds them too, and its `production` label decides what the hosted app serves, so a
  rollback needs no redeploy (added 2026-12-05 at the owner's request).
- **No online A/B tests:** versions are compared offline (see Phase 1).
- **Branch:** `feature/coach-evals` from `develop`.

## Why the coach is unusually easy to evaluate

Most LLM apps have no ground truth. The coach does: its numbers come from the solver
(`get_advice`, `review_bid`, `review_play`), and the tracker knows exactly which cards
the player has seen. So most of what can go wrong is checkable by code, with no judge
model:

- it called the right tool, and only read-only tools in the web game;
- it recorded only what the player said (never its own advice, never a guessed card);
- every number in the reply appears in a tool result;
- the option it recommends is the solver's best option;
- it did not name a card the player cannot see as if it were known.

An LLM judge is needed only for what code cannot check: rules statements, answering the
actual question, brevity, saying a close call is close.

## Phase 1: coach versions and a registry

An LLM app has no trained weights; what defines "the model" is the prompt, the model id,
its parameters and the tools. So a coach version is that bundle, stored so any version
can be loaded by name, compared with another and promoted or rolled back. Git records
what was written; Langfuse prompt management, used as the registry, decides what is
live.

**Coach configs in git.**

- `src/cardsim/assistant/coach_configs/<version>.toml`, one file per version, never
  edited once released: the system prompt (base and read-only addendum), the model id,
  the effort, `max_steps`, a one-line changelog entry and `tools_fingerprint`, the
  SHA-256 (first 12 hex digits) of the tool specs (`tool_specs()` as sorted JSON) the
  prompt was written for.
- `CoachConfig.load(version)` reads one; `list_versions()` lists them;
  `DEFAULT_COACH_VERSION` names the one the package uses when nothing else is chosen.
  `SYSTEM_PROMPT` in `agent.py` moves into the config; `Assistant` takes a `CoachConfig`
  (default: the default version) and `make_backend` takes its model and effort from it,
  still overridable by `--model` and `--effort` for experiments.
- Each run also has a `fingerprint`: a hash of the config plus any overrides, so two
  runs can be matched exactly even when a flag changed the model or effort.
- Semver. Major: needs different tools (its `tools_fingerprint` changes). Minor: new
  prompt sections or a new default model. Patch: wording or effort.
- Unit tests (no model calls, so CI stays free): every config parses; the default
  version's `tools_fingerprint` matches the code's tools; a released config is
  unchanged (its hash is kept in a lock file beside the configs), so a change needs a
  new version rather than an edit.
- The changelog is the configs' entries; `scripts/coach_eval.py --versions` prints
  them. `scripts/new_coach_version.py NEW --from OLD` starts a version and
  `--lock NEW` locks it once released.

**Comparing versions.** The eval runner takes `--coach VERSION` more than once and runs
the versions side by side on the same cases (see Phase 3), with no checkout of old
commits. A version whose `tools_fingerprint` does not match the code's tools cannot be
run, and the runner says so: an older prompt is only comparable while the tools it was
written for still exist.

**Langfuse as the registry.**

- `scripts/coach_registry.py push` creates a Langfuse prompt version for each config not
  yet there: the prompt text, with the rest of the config (model, effort, `max_steps`,
  `tools_fingerprint`, the coach version, the git commit) as the prompt's JSON config.
  Prompt name `coach`.
- Labels: `production` is what the hosted app serves; `candidate` is the version being
  evaluated. `coach_registry.py promote VERSION` moves `production` only if a saved eval
  comparison shows the version is no worse than the current one (Phase 3's gate);
  `coach_registry.py rollback` moves it back to the previous version. Both also work by
  hand in the Langfuse UI.
- **Runtime:** with Langfuse keys set, the hosted app fetches the `production` prompt at
  startup and again every few minutes (the SDK caches it), so moving the label takes
  effect without a redeploy. It falls back to the bundled `DEFAULT_COACH_VERSION`, and
  logs why, when Langfuse is unreachable, when the fetched `tools_fingerprint` does not
  match the deployed tools, or when the version has no bundled config. A conversation
  keeps the version it started with.
- **Limit:** a label moves prompt, model and effort, which covers most changes. A change
  to tool code ships and rolls back only through git and a redeploy; the fingerprint
  check keeps a prompt from running against tools it was not written for.
- Every trace records the coach version and fingerprint and links its model calls to
  the Langfuse prompt version, so the dashboard filters scores by version.

**Not planned: online A/B tests.** At about 100 questions a day, splitting live traffic
between two versions would take weeks to show what the offline set shows in one run.
Versions are compared offline; production watches the promoted one for drift.

## Phase 2: scorers

`cardsim.assistant.scorers`: pure functions over one recorded turn (the player's
message, the conversation so far, the tool calls with arguments and results, the reply,
the tracker before and after, usage and latency). Each returns a score in [0, 1] or a
bool plus a short reason. No model calls and no vendor imports, so the same code scores
offline cases, live traces and archived JSONL.

Reference-free (offline and online):

| Scorer | Checks |
|---|---|
| `grounded_numbers` | Every EV, probability and percentage in the reply matches a tool-result value after rounding. Ignores card ranks, trick numbers and numbers the player wrote. |
| `grounded_cards` | Every card the reply names is visible to the player, in a tool result, or named by the player. |
| `speaks_as_you` | No "I lead / I play / I call" as if the coach were the player (the regex the live suite already uses). |
| `read_only_respected` | In the web game, no recording tool was attempted. |
| `tool_errors` | Share of tool calls that returned an error. |
| `step_limit_hit`, `refused`, `empty_reply` | The loop's failure modes. |
| `cost_usd`, `latency_s`, `model_calls` | From `Usage` and timing; for drift, not pass/fail. |

Reference-based (offline only, from the case's expectations):

| Scorer | Checks |
|---|---|
| `tools_called` | Required tools were called; forbidden ones were not. |
| `state_after` | The tracker matches the expected state (hand, tables, phase, events). |
| `nothing_recorded` | The events did not change (hypotheticals, questions, reviews). |
| `recommends_best` | The reply's recommended option is the solver's best, or either one when `close_call` is true. |
| `reply_matches` | Optional regexes for the case (asks a question, names a suit). |

LLM judge (`scorers.judge`, the only one that calls a model): a fixed rubric (rules
stated correctly, answers the question asked, brief, says close calls are close) scored
by a model through the existing `make_backend`, so it runs on the owner's key from the
owner's machine. **Calibrate before trusting it:** hand-label about 30 turns, measure
agreement with the judge, and record the agreement here. Judge model: Sonnet offline,
where the cases are few; Haiku on a sample online (open question below).

## Phase 3: offline evaluation set

- **Cases in git:** `evals/coach/cases.toml` (TOML: no new dependency). A case has an id, tags (`setup`,
  `review`, `rules`, `read_only`, `slip:records-own-advice`, ...), a starting position
  (`start_hand` arguments or a saved tracker JSON), whether the coach is read-only, and
  turns: the player's message plus the expectations above.
- **Seed:** the 12 live-suite conversations become cases. Grow to about 25, adding:
  each known slip (recording its own advice, rules misstatements), close calls, the
  stuck dealer, the strong-dealer line, unknown face-down cards on both seats, and
  off-topic or adversarial questions.
- **Runner:** `scripts/coach_eval.py --repeats 5 [--coach VERSION ...] [--model ...]
  [--effort ...] [--cases TAG] [--upload]`; with several `--coach`, every version runs
  on the same cases in one go. Runs each case N times (the model is not deterministic, so
  a slip like the 1-in-35 bid recording needs repeats to show), applies all scorers and
  writes `results/coach_evals/<version>-<fingerprint>-<model>-<effort>-<time>/` with
  `turns.jsonl` (every turn, every score) and `summary.json` (pass rate per scorer and
  per case with Wilson 95% intervals, cost, latency). `results/` stays gitignored.
- **Compare:** `scripts/coach_eval.py --compare RUN_A RUN_B` (or the versions of one
  multi-coach run) prints the per-scorer and
  per-case differences with their intervals, the repo's usual "± SE" style.
- **Langfuse:** with `--upload`, the case set syncs to the Langfuse dataset
  `coach-cases` (items keyed by case id) and the run is recorded as an experiment named
  `<version> <model>/<effort>`, with the scorers' results as scores, through the SDK's
  experiment runner. The UI then compares versions side by side.
- **pytest:** `pytest -m live` stays as the quick check: it runs every case once
  through the same runner and fails on any reference-based failure.
- **When:** by hand, never in CI (it costs money). Required before a coach-version bump
  merges, and before `coach_registry.py promote`: no scorer's pass rate drops beyond its
  interval. The PR body quotes the comparison, and the comparison is saved where
  `promote` checks for it.
- **Cost:** measured at about $0.0005 a question on Haiku at low effort: $0.08 for the
  12 cases × 5 repeats of the baseline (see below); `summary.json` records each run's.
- **Rescoring:** `scripts/coach_eval.py --rescore RUN` scores a saved run again with
  today's scorers and expectations, without calling the model, so a scorer fix applies
  to old runs.

## Phase 4: tracing

`cardsim.assistant.tracing`: a small `Tracer` interface the `Assistant` calls, with
three implementations that can be combined:

- `NullTracer`: the default; tests and CI use it.
- `JsonlTracer`: one record per question, appended to a daily file
  (`/data/coach_traces/YYYY-MM-DD.jsonl` when hosted). The record holds the versions, the
  model and effort, a hashed player id, the hand number, the tracker snapshot the coach
  saw, the message, every model call (tokens, cost, latency, stop reason), every tool
  call (arguments, result, error) and the reply. The snapshot lets any traced turn be
  replayed exactly. Files older than 90 days are deleted.
- `LangfuseTracer`: the same structure through the Langfuse Python SDK (built on
  OpenTelemetry): a trace per question, a generation per model call, a span per tool
  call, tagged with `coach_version`, the fingerprint, model, effort and `read_only`;
  session id = the hashed player id plus the game, so a conversation groups together.
  On only when the `LANGFUSE_*` keys are set.

Rules: tracing never breaks or slows the coach (errors are logged and dropped; the SDK
sends in the background with a short timeout). The `langfuse` package is an optional
extra (`uv sync --extra trace`), installed in the Docker image. Both `play-web` and
`cardsim assistant` take `--trace jsonl|langfuse|both|off`.

## Phase 5: online monitoring

- **Inline scores:** after each web question the server runs the reference-free scorers
  (cheap, no model) and attaches them to the trace and the JSONL record.
- **Player feedback:** thumbs up/down under each coach reply, with an optional comment;
  `/api/feedback` stores it as a `user_feedback` score on that trace (and in the JSONL).
  Behind the invite gate and rate-limited like the rest of the API.
- **Dashboard (Langfuse):** by week and by `coach_version`: grounded-numbers and
  grounded-cards rates, tool errors, step-limit hits, thumbs-down rate, cost per
  question, latency p95, questions per day, and the mix of tools called (a proxy for
  what players ask).
- **What counts as drift:** a scorer moving at a fixed fingerprint (the model or the
  players changed, not the coach), or a version bump that moves a scorer the offline set
  did not predict (the cases miss something real; add one).
- **Weekly review:** `scripts/coach_review.py` pulls the week's traces (from Langfuse,
  or the JSONL with `fly ssh sftp get`, which only reads), runs the LLM judge on a
  sample of about 1 in 5 plus every thumbs-down, writes the judge scores back to
  Langfuse and prints a short report. The judge runs on the owner's machine, so no API
  key is stored in Langfuse.
- **Review queue:** thumbs-down and failed turns go to a Langfuse annotation queue for
  the owner.

## Phase 6: from production back to the eval set

`scripts/coach_trace_to_case.py TRACE_ID` turns a traced turn (from Langfuse or the
JSONL) into a draft case in `evals/coach/cases.toml`: the tracker snapshot as the
starting position and the player's message as the turn. The owner adds what the right
behaviour was. Every real slip becomes a case, so the offline set follows the players.

## Privacy and limits

- **Player ids:** a salted hash of the invite name by default; with
  `CARDSIM_TRACE_NAMES=1` (set in `fly.toml`) the invite name itself, so Langfuse shows
  who asked. Never the token; no API keys, cookies or IPs in traces.
- **Telling friends:** a line in the coach panel ("Coach questions are logged to improve
  it"). The owner turned hosted tracing on before it (2026-12-05), while the invites are
  family; it is needed before inviting anyone else.
- **Langfuse Hobby:** 50k units a month, 30 days of data, 2 users (check the current
  limits at sign-up). A question is about 10 units (trace, 1–3 generations, 2–4 tool
  spans, a few scores); the coach budget of $0.30 a day caps questions at roughly 100 a
  day, so about 30k units a month plus about 1–2k per eval run. If it gets close, drop
  tool spans' payloads or sample traces; the JSONL keeps everything regardless.
- **Secrets:** the owner creates the Langfuse project and sets `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (the SDK also reads `LANGFUSE_HOST`) locally and as Fly secrets; never in chat or
  the repo. Claude asks before any `fly` command that changes resources.

## Order of work

1. **PR 1, no Langfuse needed:** coach configs (`1.0.0` from today's prompt), scorers
   (with unit tests on recorded turns), the case set seeded from the live suite, the runner and `--compare`, and
   `pytest -m live` on the runner. Run the baseline: 5 repeats on Haiku at low effort.
2. **PR 2:** `JsonlTracer` and `LangfuseTracer`, `--trace`, `--upload` of cases and
   experiments, `coach_registry.py` (push, promote, rollback) and the hosted app
   following the `production` label. Owner: Langfuse account and keys.
3. **PR 3:** inline online scores, the feedback buttons, the logging notice, the weekly
   review script, the judge with its calibration, trace-to-case.
4. **Release and deploy** (owner sets the Fly secrets), then a first weekly review.

## Open questions for the owner

- Langfuse data region: EU or US.
- Judge model online: Haiku on a sample (cheap) or Sonnet on fewer turns (more reliable).
- Is a thumbs-down comment box wanted, or thumbs only?

## Baseline: coach 1.0.0 (2026-12-05)

`scripts/coach_eval.py --repeats 5`: the 12 cases × 5 runs on `claude-haiku-5-5` at low
effort, 60 analysis worlds (run `20261205T205606Z-1.0.0`, re-scored after the scorer
fixes below; fingerprint `be45d941fbb3`).

- **Cases passed: 55 / 60 = 91.7%** (95% 81.9–96.4%). 155 questions, **$0.076 in all**
  (about $0.0005 a question, far below the first estimate), latency mean 3.3 s, p95 6.6 s.
- **Every gate failure is a real coach slip:**
  - *Recording the bid it just recommended* after "set that up": the setup turn ended in
    play with diamonds called, 3 of 5 times in `setup-then-advise` and once in
    `does-not-guess-a-face-down-card` (about 4 of the 30 setup turns, 13%; earlier
    measurements: 1 in 35 and 4 in 40). The top fix candidate: a confirm step before
    `record_bid`, or not offering `record_bid` in the same turn as `start_hand`.
  - *The web coach answered a look-back without `review_play`* once in 5 (it called
    `show_table` and answered from the position).
- **Monitors:** grounded numbers 92/92, grounded cards 118/118, recommends the solver's
  best 66/66, speaks as "you" 154/155, tool calls without error 121/126 (mostly
  `review_play` with both trick and card, which the coach then fixes).
- **Scorer fixes found by this run** (applied with `--rescore`, no new model calls):
  grounding now counts tool results from earlier turns (the coach quotes advice it
  already has); decimal percentages ("96.7%") are read as percentages;
  `recommends_best` prefers the option the reply puts in bold; rank-order lists
  ("AD, KD, QD, TD, 9D") are not card claims; the ported `reviews-a-past-lead`
  expectation now accepts a `review_play` call with both trick and card, as the old
  test did.

## PR 2 as built (2026-12-05)

- **Tracing** (`cardsim.assistant.tracing`): the `Assistant` calls
  `tracer.start(self, message)` and reports each model call and tool call to the
  returned `QuestionTrace`, which builds the record and feeds the sinks. Every sink
  call is guarded: an error is logged, the sink is dropped for that question, the
  coach answers anyway. A question gets one random 32-hex id, used as the JSONL
  record's `id` and as the Langfuse trace id, so the two can be joined (and PR 3's
  feedback can score the trace). JSONL records also hold `table_before`, so a turn can
  be replayed. Langfuse: a root `agent` observation per question, a `generation` per
  model call (tokens, cost from `PRICES`, latency, stop), a `tool` observation per tool
  call; `propagate_attributes` sets the user (hashed player), session (hashed player +
  game id), tags `coach_version:…`, `fingerprint:…`, `model:…`, `effort:…`,
  `read_only`/`recording`, and the prompt link. `--trace` is **off by default** on both
  commands; the hosted app's `Dockerfile` `CMD` runs `--trace both`.
- **Registry** (`cardsim.assistant.registry`, `scripts/coach_registry.py`): `push`
  makes each config not yet there a version of the text prompt `coach` (text = the
  system prompt with its `{extra}` slot; JSON config = every other field of the
  config, so later fields such as `bid_guard` go along, plus the git commit); the
  first push labels the bundled default `production`. `promote VERSION` needs a saved
  run (newest under `results/coach_evals/`, or `--run`) holding the production version
  and VERSION each at its own model and effort, and refuses on any regression from
  `evals.compare`; the old version gets the label `previous`, which `rollback` restores
  (or `rollback --to VERSION`), but only to a version whose tools match the code's:
  after a major version (new tools) it refuses, and going back means reverting the code. Labels can also be moved by hand in the UI.
- **Following the label** (`CoachSource`): `play-web --coach auto` (the default)
  fetches `production` at startup and for each new game, through the SDK cache
  (5 minutes, refreshed in the background). It runs the **bundled** config of the
  labelled version, never the fetched text (a text mismatch is logged), and falls back
  to `DEFAULT_COACH_VERSION`, logging why, when Langfuse is unreachable (then no new
  fetch for 5 minutes), the version is not bundled, or its tools fingerprint differs.
  A game's coach keeps its version; its model and effort come from the version unless
  `--model`/`--effort` override them. `cardsim assistant` takes `--coach` too
  (default: the bundled default).
- **Upload** (`cardsim.assistant.langfuse_evals`): `scripts/coach_eval.py --upload`
  (after a run) or `--upload-run RUN` (a saved one) syncs the case file to the dataset
  `coach-cases` (item id `coach-cases-<case>`, removed cases archived) and records one
  experiment per coach (run name `<label> <run time>`), through
  `client.run_experiment`. Its task replays each saved conversation as spans (no model
  calls, so an upload is free) and its evaluators report today's scorers
  (`evals.saved_runs`): `case_passed`, each scorer's share of turns passed,
  `cost_usd`, `latency_s`, and a run-level `case_pass_rate`.
- **Tests** use `tests/fake_langfuse.py`, never the network.
- **Smoke test against Langfuse Cloud:** 2026-12-06, US region (`LANGFUSE_BASE_URL`).
  `coach_registry.py push` created prompt `coach` v1 (coach 1.0.0) and v2 (1.1.0,
  labelled `production`, with `bid_guard = true` in its config); `push --candidate
  1.0.0` showed that Langfuse label updates only add labels (a label leaves the version
  that had it; an empty update removes nothing), which is how the code treats them.
  One `cardsim assistant --coach production --trace both` question gave a JSONL record
  and a Langfuse trace with the same id: an `agent` root, a generation per model call
  linked to prompt `coach` v2 with tokens and cost, a tool span per tool call, the
  hashed user, the session, and the version tags. It also showed the Anthropic SDK's
  own OpenTelemetry spans (`anthropic.messages.create`) arriving beside ours, which
  would count every call's cost twice; the client now exports only Langfuse's own spans
  (`should_export_span=is_langfuse_span`). A 1-repeat `--upload` of two cases ($0.002)
  created the dataset `coach-cases` (12 items) and an experiment with every scorer as a
  score. Uploading the saved 10-repeat run `20261205T234055Z-1.0.0-vs-1.1.0` (no model
  calls, 44 s) gave two experiments of 120 conversations each, repeats of one item
  kept, with `case_pass_rate` 0.95 (1.0.0) and 0.992 (1.1.0), as in the run's summary.
  Langfuse shows each experiment under its run name (`<label> <time>`).

## Coach versions

Kept in the configs' changelog entries (`scripts/coach_eval.py --versions`).

- `1.0.0`: the coach as released in 0.5.0 (12 tools, `review_play`, the strong-dealer
  line). Baseline above.
- `1.1.0` (default since 2026-12-05): **bid guard**. `record_bid` accepts only a bid
  the player's current message names (`TableSession.player_message`,
  `tools.bid_named`); otherwise it returns an error telling the coach to ask. Prompt
  and tools unchanged, so the comparison isolates the guard. Against 1.0.0 on the same
  12 cases, 10 runs each on Haiku at low effort (run
  `20261205T234055Z-1.0.0-vs-1.1.0`): **cases passed 95.0% → 99.2% (+4.2 ± 2.2)**,
  `expect.events` 92% → 100% (+8.0 ± 3.8), `expect.state` 95% → 100%; no regressions.
  The guard blocked 6 attempts in the 60 setup turns (10%, matching the slip's earlier
  rate), and each time the coach said it had recorded nothing and asked what the player
  bid. The one 1.1.0 failure is the other known slip: answering "should I have led
  trump?" without calling `review_play`. Cost $0.15 per 120 conversations.
- `1.2.0` (default and `production` 2026-12-06, until 1.3.0): **explanations for bids**
  ([coach_explanations_plan.md](coach_explanations_plan.md)). Bid analyses carry an
  `explain` block (`explain = true`; tool specs unchanged) and the prompt answers bids
  with the move, the point count, the risk in words, then one line of figures; card play
  keeps 1.1.0's answer. New monitors `cites_reason` and `grounded_count`. Against 1.1.0
  on the same 12 cases, 10 runs each on Haiku at low effort (run
  `20261206T003109Z-1.1.0-vs-1.2.0`): cases passed 99.2% → 97.5% (−1.7 ± 1.6), no
  scorer outside its interval; `cites_reason` and `grounded_count` 100%, grounded cards
  99.6% → 100%. Over the three comparison runs of the day, cases passed pool to about
  98.6% for 1.1.0 and 97.5% for 1.2.0; the failures are the known slips (the web coach
  answering a look-back without `review_play`, 3 in 30 for both versions). An earlier
  1.2.0 draft that also asked for reasons on card play invented reasons about unseen
  cards (grounded cards −1.6 ± 1.1); see the explanations plan. Cost $0.18 per 120
  conversations (1.1.0: $0.15).
- `1.3.0` (default 2026-12-06, until 1.4.0): **explanations for card play**
  ([coach_explanations_plan.md](coach_explanations_plan.md)). Play analyses carry an
  `explain` block too (`explain_play = true`; tool specs unchanged): the play guide's
  rule and its card, facts about each card, the opponent reading corrected for the bid,
  and how the guide's card differs from the best. The prompt teaches card play like
  bids, always leads with the analysis's best card, and gives the full answer even when
  the bid guard refuses a bid. New monitor `cites_play_reason`, new case
  `explains-a-lead` (13 cases). Against 1.2.0, 8 runs each on Haiku at low effort (run
  `20261206T043206Z-1.2.0-vs-1.3.0`, rescored): cases passed 92.3% → 94.2% (+1.9 ±
  3.5), no scorer outside its interval; `cites_play_reason` 100% (94/94),
  `recommends_best` 98.3% → 99.2%, `cites_reason` 97.1% → 94.1% (−3.0 ± 3.5).
  Six 1.2.0 conversations failed on an expired login token and are left out. Two
  earlier 1.3.0 drafts were rejected by the comparison: one told the coach to use the
  guide's card on close calls (`recommends_best` −6.7 ± 2.9), the next answered a
  refused bid with only a question (`cites_reason` −11.4 ± 4.8). `grounded_numbers`
  now accepts figures written in a tool's text (the guide's "+0.02 a deal"); before,
  it flagged them. Cost $0.17 per 104 conversations (1.2.0: $0.14).
- `1.4.0` (bundled default since 2026-12-06; not promoted in Langfuse): **the bots' suit
  rule**. The bots now pick the suit by the linear suit rule (suit value) for both seats
  ([suit_rule_playouts.md](findings/suit_rule_playouts.md)). The bid `explain` block
  names that suit (`suit_rule` text, a `value` per suit with the rule's suit first,
  `suit_choice` when another suit has a higher count; no more `count_tie`), and the
  prompt explains the suit by its suit value and the call by the count. Tool specs
  unchanged. Against 1.3.0, both on the new explain code so the comparison isolates the
  prompt, 8 runs each on Haiku at low effort (run `20261206T052050Z-1.3.0-vs-1.4.0`):
  cases passed 98.1% → 100% (+1.9 ± 1.3), no gate scorer dropped; `grounded_count`
  98.4% → 100%, `cites_reason` 98.6% → 95.6% (−3.0 ± 2.9: three answers to the
  left-bower and lead cases gave no point count), `no_tool_errors` 91.6% → 87.5%
  (−4.1 ± 2.9, mostly `review_play` and card-recording retries in both versions). Bid
  answers now read "Hearts has the highest suit value (3.22, against 3.17 for
  diamonds) ... count of 12". Cost $0.18 per 104 conversations (1.3.0: $0.17).
- `2.0.0` (default since 2026-12-06): **hand reviews**, built on 1.4.0. A new tool,
  `review_hand` (every decision of the hand graded on what was visible then, `explain`
  blocks for the worst and best moves, the biggest swings in the chance of winning the
  hand), so a major version: 1.x configs no longer match the tools and cannot run. The
  prompt adds a review answer (Overall, Best moves, Worst moves, Turning points,
  Advice) for the web game's **Review game** button, which sends a fixed message. New
  case `web-coach-reviews-the-hand` (14 cases). On Haiku at low effort, 8 runs of
  every case (run `20261206T053621Z-2.0.0`): **cases passed 112/112 (100%)**; against
  run `20261206T052050Z-1.3.0-vs-1.4.0` (`evals.compare` on the summaries), no
  regression against 1.3.0 or 1.4.0. 1.x cannot run beside it, so it was promoted
  with an explicit pair of runs (`--run` the 1.3.0-vs-1.4.0 run and this one): in
  `production` since 2026-12-06 (prompt version 6), 1.3.0 `previous`. `rollback` to
  1.3.0 refuses, since 1.3.0 no longer matches the code's tools; going back means
  reverting the code. Cost $0.20 per 112 conversations.
