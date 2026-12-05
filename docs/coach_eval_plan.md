# Plan: versioning, evaluation and monitoring for the coach

The coach (`cardsim.assistant`, the chat panel in `play-web` and `cardsim assistant`) is
checked today only by the live suite (`pytest -m live`, 12 scripted conversations
against `claude-haiku-5-5`). That catches known slips, but it is pass/fail, run by hand,
not tied to a coach version, and says nothing about how the coach behaves for friends on
the hosted app. This page plans three things:

- **Versioning:** every answer can be traced to the exact prompt, tools, model and
  effort that produced it.
- **Offline evaluation:** a versioned set of cases with known right answers, run
  several times per case, scored and compared between coach versions before a release.
- **Online monitoring:** every question on the hosted app is traced and scored, with
  player feedback, so drift and new slips show up without anyone reporting them.

> **Status (2026-12-05):** plan agreed with the owner; nothing built yet.

Agreed with the owner (2026-12-05):

- **Platform: Langfuse Cloud, Hobby plan** (free, no credit card, so it cannot bill).
  Chosen over self-hosted MLflow (no hosted server for live traces without Databricks,
  and the owner already knows it) and over LangSmith, Phoenix and Braintrust, partly as
  a resume builder: Langfuse is the leading open-source LLM observability tool and is
  built on OpenTelemetry, which carries over to any vendor.
- **No lock-in:** scorers are plain Python with no Langfuse import; the hosted app also
  keeps its own JSONL trace log on the Fly volume as the source of truth.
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

## Phase 1: coach versioning

- `cardsim.assistant.COACH_VERSION`, a semver string. Major: a tool's contract changes
  (arguments or result fields the prompt relies on). Minor: a tool or prompt section is
  added. Patch: wording.
- `coach_fingerprint(read_only, model, effort, max_steps)`: the first 12 hex digits of a
  SHA-256 over the formatted system prompt, `tool_specs(read_only)` as sorted JSON, the
  model id, the effort and `max_steps`.
- A table of fingerprints per version in the package; a unit test fails when the
  default fingerprint changes without a version bump, so a prompt edit cannot ship
  unversioned. CI stays free: the test calls no model.
- Every trace, eval run and result file carries `coach_version` and the fingerprint.
- Git stays the source of truth for prompts. `scripts/sync_coach_prompt.py` (optional)
  pushes the prompt to Langfuse prompt management with the version as its label, so the
  UI links traces to prompt versions; the coach never fetches its prompt at runtime.
- A short changelog section at the end of this page (later its own file if it grows).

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

- **Cases in git:** `evals/coach/cases.yaml`. A case has an id, tags (`setup`,
  `review`, `rules`, `read_only`, `slip:records-own-advice`, ...), a starting position
  (`start_hand` arguments or a saved tracker JSON), whether the coach is read-only, and
  turns: the player's message plus the expectations above.
- **Seed:** the 12 live-suite conversations become cases. Grow to about 25, adding:
  each known slip (recording its own advice, rules misstatements), close calls, the
  stuck dealer, the strong-dealer line, unknown face-down cards on both seats, and
  off-topic or adversarial questions.
- **Runner:** `scripts/coach_eval.py --repeats 5 [--model ...] [--effort ...]
  [--cases TAG] [--upload]`. Runs each case N times (the model is not deterministic, so
  a slip like the 1-in-35 bid recording needs repeats to show), applies all scorers and
  writes `results/coach_evals/<version>-<fingerprint>-<model>-<effort>-<time>/` with
  `turns.jsonl` (every turn, every score) and `summary.json` (pass rate per scorer and
  per case with Wilson 95% intervals, cost, latency). `results/` stays gitignored.
- **Compare:** `scripts/coach_eval.py --compare RUN_A RUN_B` prints the per-scorer and
  per-case differences with their intervals, the repo's usual "± SE" style.
- **Langfuse:** with `--upload`, the case set syncs to the Langfuse dataset
  `coach-cases` (items keyed by case id) and the run is recorded as an experiment named
  `<version> <model>/<effort>`, with the scorers' results as scores, through the SDK's
  experiment runner. The UI then compares versions side by side.
- **pytest:** `pytest -m live` stays as the quick check: it runs every case once
  through the same runner and fails on any reference-based failure.
- **When:** by hand, never in CI (it costs money). Required before a coach-version bump
  merges: no scorer's pass rate drops beyond its interval. The PR body quotes the
  comparison.
- **Cost:** a few cents per conversation on Haiku at low effort, so about $1–3 for 25
  cases × 5 repeats; `summary.json` records the real figure.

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
JSONL) into a draft case in `evals/coach/cases.yaml`: the tracker snapshot as the
starting position and the player's message as the turn. The owner adds what the right
behaviour was. Every real slip becomes a case, so the offline set follows the players.

## Privacy and limits

- **Player ids:** a salted hash of the invite name, never the name or token; no API keys,
  cookies or IPs in traces.
- **Telling friends:** a line in the coach panel ("Coach questions are logged to improve
  it") before tracing goes live on the hosted app.
- **Langfuse Hobby:** 50k units a month, 30 days of data, 2 users (check the current
  limits at sign-up). A question is about 10 units (trace, 1–3 generations, 2–4 tool
  spans, a few scores); the coach budget of $0.30 a day caps questions at roughly 100 a
  day, so about 30k units a month plus about 1–2k per eval run. If it gets close, drop
  tool spans' payloads or sample traces; the JSONL keeps everything regardless.
- **Secrets:** the owner creates the Langfuse project and sets `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` locally and as Fly secrets; never in chat or
  the repo. Claude asks before any `fly` command that changes resources.

## Order of work

1. **PR 1, no Langfuse needed:** versioning, scorers (with unit tests on recorded
   turns), the case set seeded from the live suite, the runner and `--compare`, and
   `pytest -m live` on the runner. Run the baseline: 5 repeats on Haiku at low effort.
2. **PR 2:** `JsonlTracer` and `LangfuseTracer`, `--trace`, `--upload` of cases and
   experiments, the prompt sync script. Owner: Langfuse account and keys.
3. **PR 3:** inline online scores, the feedback buttons, the logging notice, the weekly
   review script, the judge with its calibration, trace-to-case.
4. **Release and deploy** (owner sets the Fly secrets), then a first weekly review.

## Open questions for the owner

- Langfuse data region: EU or US.
- Judge model online: Haiku on a sample (cheap) or Sonnet on fewer turns (more reliable).
- Is a thumbs-down comment box wanted, or thumbs only?

## Coach changelog

- `1.0.0`: the coach as of 0.5.0 (12 tools, `review_play`, the strong-dealer line).
