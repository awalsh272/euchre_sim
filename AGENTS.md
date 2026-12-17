# AGENTS.md

A guide for AI agents (and people) working on or querying `cardsim`. Start with
[README.md](README.md) for the rules as implemented and the methodology.

## Commands

```bash
uv sync                       # install (Python >= 3.12)
uv sync --extra agent         # + anthropic/openai SDKs for the LLM assistant
uv sync --extra trace         # + langfuse SDK: coach traces, registry, eval upload
uv sync --extra data          # + pydantic/pyarrow: decision datasets (cardsim data check/generate/assemble/profile/push)
uv sync --extra storage       # + boto3: hand-log backups to AWS S3 (play-web --ship-logs, cardsim data pull/restore/restore-drill/ship-dev/status)
uv run pytest                 # tests (live-model tests are skipped)
uv run pytest -m live         # coach against a real model: every eval case once (needs --extra agent + credentials)
CARDSIM_LIVE_COACH=4h-1.1.0 uv run pytest -m live   # the four-handed coach on evals/coach/cases_4h.toml
uv run python scripts/coach_eval.py --repeats 5   # coach eval: pass rates per scorer, compare versions (costs money)
uv run python scripts/coach_eval.py --upload-run RUN   # record a saved eval run in Langfuse (dataset + experiment)
uv run python scripts/coach_registry.py status    # coach versions in Langfuse; push / promote VERSION / rollback
uv run ruff check .           # lint
uv run ruff format .          # format
uv run pre-commit install     # once per clone: ruff on every commit
uv run cardsim --help         # CLI (simulate, analyze-deal, study, summarize, list-runs, dashboard, table, advise, assistant, play-web, invite, players, data)
uv run cardsim dashboard      # rebuild results/dashboard.html after any new study
```

## Code layout

The layers are generic (`core`, `solvers`, `games`, `analysis`, `assistant`, `web`).
Inside a layer, code that only applies to one variant lives in that variant's
subpackage (`games/euchre/two_handed/`, `analysis/two_handed/`, `assistant/two_handed/`,
`web/two_handed.py`, `tests/two_handed/`, `scripts/two_handed/`); generic code stays at
the top of its layer. **Rule of two:** code moves from a variant package to a shared
module only once a second variant needs it, and shared modules never import from a
variant package: they look the variant up in `cardsim.variants` (`get_variant(name)`,
`Variant.load(part)`, `variant_for_game(name)`).

## Architecture map

| Path | What it holds |
|---|---|
| `src/cardsim/core/cards.py` | `DeckSpec` (card ids are suit-major: `card = suit * n_ranks + rank`, plus `copy * deck_size` for multi-copy decks), `Deck`, bitmask helpers. Sets of cards are Python int bitmasks everywhere. |
| `src/cardsim/core/game.py` | The `Game` protocol: `new_state`, `current_player`, `legal_actions`, `apply`, `is_terminal`, `returns`, `observation`, `determinize`, `state_key`, `action_name`. States are immutable; actions are ints. |
| `src/cardsim/core/registry.py`, `config.py` | `register_game(name, config_cls, factory)`; `load_game(path)` builds a game from TOML and rejects unknown keys. |
| `src/cardsim/core/agents.py`, `simulate.py` | `RandomAgent`, `HumanAgent`; `play_hand` / `run_many` (hand *i* uses `seed + i`). |
| `src/cardsim/variants.py` | `Variant` (name, label, registry `game`, `parts` as `"module:attr"` paths loaded lazily by `load`: `game_cls`, `tracker`, `advise`, `review`, `web_game`, `warm_up`, `coach_tools` (the line's `TOOL_SPECS`), `coach_session` (`TableSession` / `FourHandedSession`); `coach_line`, `coach_prompt`, study `roles`) and `VARIANTS` / `get_variant` / `register_variant`; `DEFAULT_VARIANT`. |
| `src/cardsim/games/euchre/rules.py` | Euchre deck, `trump_tables(trump)` (effective suit, strength, suit masks, `beats`), `legal_follow_mask`. Shared by every euchre variant. |
| `src/cardsim/games/euchre/two_handed/game.py` | `TwoHandedEuchre` and `TwoHandedState`. Actions: `0..23` play a card, `24..27` call suit (`CALL_BASE = 24`), `28` pass. `count_worlds` / `determinize` / `enumerate_worlds` handle hidden information; `determinize_trump_weighted` draws the opponent's hand with each trump `w` times as likely (exact Fisher noncentral hypergeometric). |
| `src/cardsim/games/euchre/two_handed/config.py` | `TwoHandedEuchreConfig` rule options and `score()`. |
| `src/cardsim/games/euchre/two_handed/agents.py` | `suit_strength` (visible-card heuristic, picks the suit), `call_count` (point count: 3 per trump, +2 right bower, +2 per void, −2 per opponent face-up trump; `COUNT_WEIGHTS`), `suit_features` / `suit_value` / `pick_suit` (the linear suit rule: per-role weights `SUIT_RULE_WEIGHTS`, fitted on study deals 6000–9999, baked in; `SUIT_RULES = ("linear", "strength")`), `HeuristicAgent(call_rule="count", count_threshold=11, suit_rule="linear")` (both seats pick the suit by `suit_rule`, the non-dealer calls it at count ≥ 11; `suit_rule="strength"` is the old `suit_strength` pick, `call_rule="strength"` the old `suit_strength >= call_threshold=6.0`; `rule_name` labels it in study manifests), `PIMCAgent(n_worlds=50, bidder=None, worlds="uniform")` (plays each card by `recommend_play` from its own view; bids with `bidder`, default `HeuristicAgent`; `worlds="bid"` weights each world by `TRUMP_WEIGHTS[opponent_bid]` to the power of the opponent's trumps, `PIMC_WORLDS`, off by default: [docs/findings/pimc_bid_worlds.md](docs/findings/pimc_bid_worlds.md)), `RulePlayAgent(rules=DEFAULT_PLAY_RULES, source="covered")` (plays by the player guide's rules, `PLAY_RULES`, each a function of a `PlayView` whose docstring is the guide's wording; falls back to the heuristic's play, `play_fallback`; `source` breaks ties between equal cards from hand / covered / bare stacks). |
| `src/cardsim/games/euchre/two_handed/tracker.py` | `TableTracker`: follows a real hand from one seat (`new`, `bid`, `play`, `reveal`, `pending_reveals`, `summary`, `to_dict`/`from_dict`). Unseen cards are placeholders, re-dealt when an event contradicts them, so `tracker.state` works with every analysis function. |
| `src/cardsim/games/euchre/two_handed/dd.py` | Pure-Python double-dummy solver (reference), plus `with_call`, `make_solver(backend)`, `play_metrics`, `evaluate_play`. |
| `src/cardsim/games/euchre/two_handed/chance.py` | `ChanceSolver`: expectiminimax with both hands known and face-down cards drawn at random when revealed (respects `flip_timing`); expected caller net points per card. Pure Python, exact, practical up to about 7–8 tricks left; `chance_depth` and `chance_samples` give cheaper approximations (measured, not better than double-dummy). |
| `src/cardsim/games/euchre/two_handed/dd_numba.py` | Compiled double-dummy solver with the same API (the default backend). |
| `src/cardsim/games/euchre/four_handed/game.py` | `FourHandedEuchre` and `FourHandedState` (partnership euchre, seats 0/2 vs 1/3, `side`, `next_seat` skips a lone maker's partner, `trick_seats`, `trick_winner`). Phases `BID_R1`, `DISCARD`, `BID_R2`, `PLAY`, `DONE`. Actions: `0..23` play or discard a card, `ORDER_UP` 24, `ORDER_ALONE` 25, `CALL_BASE + s` 26–29, `CALL_ALONE_BASE + s` 30–33, `PASS` 34. The dealer may not discard the upcard. `observation` hides the discard from other seats (`HIDDEN` in the history); `determinize` is exactly uniform (per-suit counts drawn from their exact distribution via `_count`; with `world_weight=` it keeps one of `candidates` uniform worlds in proportion to its weight, sampling-importance resampling, for M3), `count_worlds`, `enumerate_worlds`. |
| `src/cardsim/games/euchre/four_handed/config.py` | `FourHandedEuchreConfig` (`stick_the_dealer`, `allow_alone`, `tricks_to_make = 3`, `points_make`, `points_march`, `points_alone_march = 4`, `points_euchre`, `target_score`), `score(maker_tricks, alone)`, `maker_value`. |
| `src/cardsim/games/euchre/four_handed/dd.py`, `dd_numba.py` | Partnership double-dummy solver: `DoubleDummySolver` (pure Python reference) and `NumbaDoubleDummySolver` (same API, ~11× faster), `make_solver(backend)`, `maker_tricks`, `action_values`, `with_call(game, state, trump, maker, alone, discard)`, `play_metrics`, `evaluate_play`. |
| `src/cardsim/games/euchre/four_handed/agents.py` | `hand_count` / `bid_count` (hand-set point count, `COUNT_WEIGHTS`, with round-1 upcard adjustments per seat), `choose_discard`, `heuristic_play` (partner-aware), `HeuristicAgent(order_threshold=12, call_threshold=11, alone_threshold=17)` (method M0; optional per-seat overrides `dealer_order_threshold`, `partner_call_threshold`, `dealer_alone_threshold`, all None by default), `PIMCAgent(n_worlds=50)` (M1: heuristic bids, PIMC play), `CFRBidderAgent(strategy="", worlds="uniform" \| "cfr")` (M2: CFR bids from `strategy.npz`, the shipped policy when `strategy` is empty; falls back to the heuristic below `min_visits`; `worlds="cfr"` is M3), `AGENTS`. |
| `src/cardsim/analysis/four_handed/play.py` | `recommend_play` for four-handed euchre (PIMC + `four_handed/dd.evaluate_play`; `ev` is the player's side's net points, plus `win`); `world_weight=` (M3) samples worlds with `determinize(world_weight=, candidates=)` and weights enumerated ones. |
| `src/cardsim/games/euchre/four_handed/cfr_bidding.py` | M2's bidder: the bidding abstraction (`bid_key`: step = round and position from the dealer, which is also the bid history; hand buckets for the suit that would be trump: right, left, ace of trump, trumps, off aces ≤ 2, voids ≤ 2, plus the upcard rank or next/jack flags; `best_suit` for round 2; `ABSTRACTION = "buckets-1"`), `DealRecord` / `deal_record(s)` (16 numba DD leaf payoffs per deal, dealer in seat 3, parallel with bounded prefetch), `BiddingGame` (the `CFRGame`), `probe` (single-seat best response per position, fit and held-out gains), `call_curves`, `bid_likelihood` (M3 world weight: the other seats' bids under the policy, floor 0.01), `save_strategy` / `load_strategy` (cached) / `load_solver` (`strategy.npz`), `train_bidding` (writes `results/<run>/` with `kind = "cfr_bidding"`, `curve.csv`, `calls.json`), `DEFAULT_STRATEGY` / `default_policy()` (the shipped `strategies/4h_cfr_2m.npz`, provenance in `4h_cfr_2m.json`; the default bidding of the four-handed bots, hint, review and coach) and `bid_distribution` (probabilities over the legal bids). A new strategy replaces the shipped one only with the owner's say-so: copy the file, write its `.json`, and check the coach evals. |
| `src/cardsim/solvers/cfr.py` | Generic external-sampling MCCFR: `CFRGame` protocol (`sample_root`, `is_terminal`, `utility`, `current_player`, `infoset`, `num_actions`, `child`), `MCCFR(game, weighting="linear" \| "vanilla" \| "plus")` with `iterate` / `train(roots=)` / `average_strategy`, `InfosetNode` (regret, strategy sum, visits), `regret_match`, exact `exploitability` for small two-player games with `root_outcomes` (tested on Kuhn poker in `tests/test_cfr.py`). |
| `src/cardsim/storage.py` | Hand-log backups (`storage` extra for S3): `ObjectStore` (put, get, head, list; no delete), `LocalStore` (a folder, `.meta` sidecars), `S3Store` (boto3; env credentials, as `scripts/aws_storage.py` sets them: it creates the bucket and the scoped IAM users), `open_store(url)` (`s3://bucket/prefix` or a path; default `$CARDSIM_STORE`, else `s3://$BUCKET_NAME`), the key layout (`sealed_key`: `raw/hand_logs/env=<env>/<yyyy>/<day>.jsonl.gz`, deterministic gzip; `snapshot_key`: `raw/hand_logs_today/...`), `pull` (mirror `raw/` to a folder) and `restore` (a hand-log folder back; sealed days byte for byte, plus lines only conflict copies or snapshots hold). Every object carries its SHA-256 in metadata. |
| `src/cardsim/web/log_shipper.py` | `LogShipper`: one background thread seals closed days once (read back to check; a changed sealed day goes beside it as `.conflict-<n>`, never overwritten) and uploads today's file at most every 15 min (`notify`, from `HandLog(on_write=)`) and at shutdown (`close`, 10 s limit). Never raises into the game or blocks a request. Behind `play-web --ship-logs` / `CARDSIM_SHIP_LOGS=1` (off by default); without a store or the extra it prints `ship logs: off (...)` and the server runs on. |
| `src/cardsim/data/` | Decision datasets, schema 1 ([docs/datasets.md](docs/datasets.md); `data` extra). `schemas.py`: pydantic row models with their invariants and the matching Arrow schemas (`DealRow`, `DecisionRow`, `Infoset2H`, `ReferenceRow`, `DatasetCard`, `RawHandRecord` for hand-log lines), `split_for` (hash of variant and deal seed, 90/5/5), `make_decision_id`, `infoset_key`, `N_ACTIONS`, reserved seed ranges. `replay.py`: `replay_deal`, `infoset_from_state` (the decider's view only), `decision_context`, `legal_moves`. `rows.py`: `selfplay_rows` (deal and unlabelled decision rows from a played hand), `write_table`. `check.py`: `check_paths` behind `cardsim data check` (and `check_against`, `--against`: drift). `profile.py`: `profile_dataset` (streamed `profile.json`: distributions, grade mix, per-policy `ev_lost`, gate agreement), `compare_profiles` and `TOLERANCES` behind `cardsim data profile` and `--against`. `provenance.py`: `code_provenance` (git describe, package versions, `uv.lock` hash) for `done.json` and the card's `provenance`; `LABEL_CODE`/`label_code_sha256`, guarded by `tests/test_label_code.py` (change the label code, bump `LABEL_VERSION`). `human.py`: `human_rows` (a hand log graded as the review does, every line of play: `final`/`first`/`undone` rows with labels; four-handed bids keep the CFR bidder in `advice_action`/`advice_p`), `positions_from_rows` (what the player stats read), `LABEL_VERSION`. Four-handed has its own infoset (`Infoset4H`) and extra columns (`VARIANT_COLUMNS`). `generate.py`: `GenConfig`, `MIXES`, `label_play` (PIMC labels per legal card, bid-weighted worlds), `label_seed`, `generate_deal`, `generate` (chunked, resumable, worker processes; work files in `<dataset>/_work/<version>/`), `assemble` (tables, gate, card, profile, README, manifest; built in `_work/<version>/_assembling/` and renamed into place), `render_card`; `storage.push_folder` behind `cardsim data push` (immutable `generated/`; runs `data check` first unless `--skip-check`, recorded in `push.json`); `cardsim.forget` (`plan_forget`/`apply_forget`/`redact_files` behind `cardsim data forget` and `data redact`: one person's hand-log lines out of `raw/` and every version holding them, their `derived/human/` rows, `derived/players/`, local copies, and their coach traces on the volume (`data redact` defaults to `$CARDSIM_STATE_DIR`'s `hand_logs/` and `coach_traces/`; each file is rewritten under `cardsim.locks.folder_lock`, the `flock` the hand-log and trace writers take for each append, waiting 1 s at most); dry run by default, `--apply` needs the owner's `aws login` and `CARDSIM_FORGET_SALT`; stores gained `versions`/`get_version`/`delete`, which no IAM key may use); `storage.sync_folder` behind `cardsim players --push` (rebuildable `derived/human/` and `derived/players/`: replaces changed files, manifest last, reports leftovers it cannot delete). |
| `src/cardsim/analysis/tournament.py` | Duplicate-deal harness for any game with two equal sides (`side_seats`): `Match(team_a, team_b, names_a, names_b, group)`, `duplicate_pair` (same deal twice, teams swapped; agents' randomness from a separate stream per game), `cross_play(agents, reference)` (unfamiliar-partner matrix), `summarize` (points per deal with paired SE, control-variate adjustment, single-game comparison, match win), `run_tournament` (`results/<run>/manifest.json` with `kind = "tournament"`, `pairs.csv`, `summary.json`). |
| `src/cardsim/analysis/match_value.py` | `hand_distribution`, `match_win_table` (`W[a, b]`, the chance to win a match to 10 from each score, independent hands), `match_win_prob`. |
| `src/cardsim/analysis/four_handed/methods.py` | The M0–M3 lineup (`method_agents`), `THRESHOLD_VARIANTS` (`H-pilot`, `H-mid`: the bidding pilot's thresholds as `HeuristicAgent` overrides) and `dd_deal_value` (control variate: side 0's DD value under heuristic bids). Driver: `scripts/four_handed/methods.py` (`train`, `tournament`, `thresholds`, `probe`, `show`). |
| `src/cardsim/games/euchre/four_handed/tracker.py` | `FourHandedTracker` (one seat's view: `new(seat, dealer, hand, upcard)`, `bid`, `discard(card=None)` (another dealer's discard is a placeholder), `play` (re-deals placeholders with `determinize(holds=, no_suits=)` when a card or a show-out contradicts them), `summary()` with seats relative to the player: `you`/`left`/`partner`/`right`), `to_dict`/`from_dict`, `bid_name`, `parse_bid`. |
| `src/cardsim/analysis/four_handed/bidding.py`, `advice.py`, `review.py` | `evaluate_bid` (a pass runs the rest of the bidding with `HeuristicAgent`), `evaluate_discard`; `advise(tracker)` (bid, discard or play; same output shape as two-handed, `ev` for the player's side, `p_win`); `review_hand(tracker)` and `win_chance` (the side's chance of winning the hand). Uniform worlds only. |
| `src/cardsim/analysis/seeds.py` | `position_seed(tracker)`: the world seed for a position, shared by the hint, coach and review of both variants. |
| `src/cardsim/solvers/minimax.py` | Generic alpha-beta + transposition table over any `Game`; the test reference. Two-player games, or partnership games with `side(seat)` (side 0 maximizes). |
| `src/cardsim/solvers/pimc.py` | Generic PIMC: `pimc(game, state, player, evaluate_actions, mode=...)` returns `PIMCResult`; `sample_world` / `world_weight` give a non-uniform world distribution (drawn in sample mode, weighted in exhaustive mode). |
| `src/cardsim/analysis/two_handed/bidding.py` | `evaluate_bid` (calls + pass, `pass_mode`). |
| `src/cardsim/analysis/play.py` | `recommend_play`. |
| `src/cardsim/analysis/two_handed/review.py` | `review_hand(tracker)`: replays a hand and runs `advise` at each of the player's decisions as it stood then (`ev_lost`, a grade: best, good = within 2 SE, inaccuracy, mistake ≥ 0.15, blunder ≥ 0.5, forced; worst and best moves), and `win_chance` after every move (double-dummy over worlds from the player's view; exact at the end) for the web game's win-chance chart. |
| `src/cardsim/analysis/two_handed/advice.py` | `advise(tracker, worlds="bid")`: bid or play analysis for the tracked player's turn, as a compact JSON-safe dict (`best`, `ranked`, `margin_in_se`, `options`, `worlds`, `notes`); `options_table`. Play worlds are weighted by the opponent's bid by default (`ADVICE_WORLDS`; `worlds="uniform"` is the old analysis, `cardsim advise --worlds`); bids always use uniform worlds. The Hint panel, the coach and the reviews all go through it. |
| `src/cardsim/analysis/two_handed/play_features.py` | Visible-card features of a play decision (`decision_features`, `candidate_features`), `card_source` (hand / covered / bare stack), `card_class`, `opponent_trump_odds` (uniform-model chance the opponent's hand holds trump), `opponent_bid` and `weighted_trump_odds` with `TRUMP_WEIGHTS` (the same chance corrected for how the opponent bid, findings section e). Used by `scripts/two_handed/play_study.py` (PIMC decision log; `load_log` repairs the pilot's duplicate decision ids) and `scripts/two_handed/play_rules.py` (rule fits, regret, playouts against the heuristic and PIMC, trump-odds calibration). |
| `src/cardsim/analysis/two_handed/features.py` | `hand_features` (visible-card features per candidate trump). |
| `src/cardsim/analysis/study.py` | `run_study` writes `results/<run_id>/manifest.json` + `records.csv`. `StudySpec.game` picks the variant (default `two_handed_euchre`); other variants supply records through their `study_records` / `study_manifest` parts. |
| `src/cardsim/analysis/four_handed/study.py` | Four-handed study records: `ROLES` (`r1_seat1` … `r1_dealer`, `r2_seat1` … `r2_dealer_stuck`), each reached by forcing the earlier seats to pass (random hands per role; `reached` marks rows a table of heuristic bots reaches), `OPTIONS` (`order_up`, `order_up_alone`, `<suit>`, `<suit>_alone`, `pass`), features (`count_<suit>`, `bid_suit`, `bid_count`, `bid_right`), `deal_records`, `manifest_extras` (`worlds`, `roles`). |
| `src/cardsim/analysis/four_handed/dashboard.py` | Four-handed dashboard data (`dashboard_data`, `run_summary`, `role_summary`, `count_curve` for order-up / call thresholds on `bid_count`, `alone_summary`; the Methods section from `tournament_summary` and `cfr_summary`, run kinds `METHOD_KINDS`); drawn by the shared `render_html`. |
| `src/cardsim/analysis/dashboard.py` | `dashboard_data(results_dir, variant="two_handed")` (JSON-safe summaries of every finished run of that variant's game, plus pools from `pooled_groups` and player guides for runs of `GUIDE_MIN_DEALS`+; other variants go to their `dashboard_data` part) and the self-contained HTML dashboard written by `cardsim dashboard [--variant four_handed]` (`_JS_HEAD` chart helpers shared, `_JS_TWO` / `_JS_FOUR` sections). |
| `src/cardsim/analysis/two_handed/guides.py` | Player guides from study records: `suit_features` (visible features per candidate trump), `suit_guide` (linear suit rule), `call_guide` (integer point count, chart, ±1 thresholds), `count_rule`, seed-hashed `folds`. Scored out of fold. The `scripts/` analyses import it via `scripts/two_handed/study_common.py`. |
| `src/cardsim/analysis/query.py` | `list_runs(results_dir, game=None)`, `run_game` (missing `game` = `two_handed_euchre`), `load_run`, `load_pooled` (`"a+b"`; refuses runs of different games), `load_manifest`, `apply_filters`, `call_success_rate`, `hand_state`, `best_call_for` (two-handed runs only). |
| `src/cardsim/assistant/two_handed/tools.py` | `TableSession` (tracked hand + settings) and the LLM tools: `show_table`, `get_advice`, `review_bid` and `review_play` (re-analyze the player's own bid, or a card they played, as the hand stood then; bid advice adds a `strong_dealer` view when passing is in contention), `review_hand` (every decision of the hand graded, `explain` for the worst and best, the biggest win-chance swings; `hand_review` caches the full review per position so the web chart and the coach share it), `start_hand`, `record_bid`, `record_play`, `reveal_card`, `undo`, `current_hand_features`, `lookup_study_stats`, `explain_rules`. `tool_specs(read_only)` gives provider-neutral JSON schemas; `run_tool` returns `{"error": ...}` instead of raising. With `TableSession.explain` (set from the coach version's `explain`), bid analyses carry an `explain` block; with `TableSession.explain_play` (`explain_play`), play analyses do too. |
| `src/cardsim/assistant/four_handed/tools.py` | The four-handed coach's tools over a `FourHandedSession` (the player at seat 0; other seats `left`/`partner`/`right`): `show_table`, `get_advice` (bid, discard or card), `review_bid` (`round` 1 or 2), `review_play` (a card by trick 1-5, or the dealer's discard by card), `review_hand` (`hand_review` caches it for the web chart too), `start_hand(dealer, hand, upcard)`, `record_bid` (with the four-handed `bid_named` guard: order up / pick it up, suits, alone, pass), `record_discard` (no card for another dealer's unseen discard), `record_play`, `undo`, `explain_rules` (`RULES_TEXT`). No study lookups yet (no four-handed studies). |
| `src/cardsim/assistant/four_handed/explain.py` | Reasons from the bots' rules: `count_parts` (the point count part by part from `COUNT_WEIGHTS`, equal to `bid_count`), `explain_bid` (counts per suit, the lines `ORDER_THRESHOLD` 12 / `CALL_THRESHOLD` 11 / `ALONE_THRESHOLD` 17 with the right bower, what `HeuristicAgent` would bid vs the analysis, odds in words, the alone option), `explain_discard` (`choose_discard`'s card and why), `explain_play` (`heuristic_play`'s card, which branch of the rule, who is winning the trick, tricks needed). |
| `src/cardsim/assistant/words.py` | `odds_in_words`, `cost_in_words`: shared by both coach lines (moved from the two-handed explain module, which re-exports them). |
| `src/cardsim/assistant/two_handed/explain.py` | Reasons a player can learn from, for bid advice: `explain_bid` (each suit's point count part by part via `count_parts`, the facts the count leaves out sized with `SUIT_VALUE_WEIGHTS`, `count_says` vs `analysis_says`, `beyond_the_count` when they differ, odds in words, the stuck dealer's euchre chance and what calling needs to beat passing), `odds_in_words`, `cost_in_words`, `COUNT_BANDS` (the findings' table). Plan: [docs/coach_explanations_plan.md](docs/coach_explanations_plan.md). |
| `src/cardsim/assistant/two_handed/explain_play.py` | The same for card play: `explain_play` (the play guide's rule or habit and its card via `guide_pick`, wording and measured gain in `GUIDE_RULES`, `card_facts` for every legal card from visible cards only, `equal_cards`, `contrast_cards` where the guide and the analysis differ, `read_opponent` corrected for the bid, tricks needed, odds in words). |
| `src/cardsim/assistant/backends.py` | `AnthropicBackend` (default `claude-haiku-5-5`, effort low), `OpenAICompatBackend` (Ollama/OpenRouter/any compatible URL), `ScriptedBackend` (tests); `make_backend(kind, effort=...)` (`EFFORTS`). SDKs are optional and imported lazily. |
| `src/cardsim/assistant/agent.py` | `Assistant(session, backend, coach=..., tracer=...).ask(text)`: the tool-use loop over the session's own tools (`session.tool_specs()`, `session.run_tool()`; a `TableSession` or a `FourHandedSession`, the `CoachSession` protocol), with the session line's default coach unless one is given (the coach's line must match); records `last_stop`, `last_model_calls` and `last_trace_id`; `trace_context` carries the player, conversation, hand and Langfuse prompt link to the tracer. |
| `src/cardsim/assistant/coaches.py` | Coach versions in **coach lines**, one per variant (`lines()`: `two_handed`, `four_handed`): `CoachConfig` (prompt, read-only addendum, model, effort, `max_steps`, `tools_fingerprint`, the later flags `bid_guard`, `explain` and `explain_play`, and `line`, set from the folder) loaded by version from `coach_configs/<line>/<version>.toml` (`line_of(version)` finds it; four-handed versions are `4h-X.Y.Z`); `DEFAULT_COACH_VERSION` (two-handed) and `default_version(line)`; `tools_fingerprint(line)` hashes the line's specs (the variant's `coach_tools` part); `fingerprint()` of a config as run; `check_locks(line)` against each line's `lock.json`. New versions: `scripts/new_coach_version.py` (same line as `--from`). |
| `src/cardsim/assistant/scorers.py` | `Turn` (one question: tool calls, reply, table before/after; `tracker_from` rebuilds either variant's table from its `variant` key) and scorers (`MUTATING_TOOLS` is the union over lines; the count and play-reason monitors read four-handed explain blocks too): reference-free `score_turn` (gates: answered, read-only, records only named cards; monitors: grounded numbers and cards, speaks as "you", recommends the solver's best, cites the point count and states only counts the tools gave; after a play explanation, cites a play-guide reason) and `check_expect` (a case's `expect.*`). No model calls. |
| `src/cardsim/assistant/tracing.py` | `Tracer` (`start(assistant, message)` returns a `QuestionTrace`; the `Assistant` reports each model and tool call to it): `NullTracer` (default), `JsonlTracer` (one record per question in a daily `YYYY-MM-DD.jsonl`, 90-day retention), `LangfuseTracer` (trace, generation per model call, tool span per tool call; tags, session, prompt link; trace `coach question` or `coach review` with tag `kind:question` / `kind:review` from `trace_context["kind"]`, also `kind` in the JSONL record), `CombinedTracer`; `make_tracer(kind)` for `--trace off\|jsonl\|langfuse\|both`; `hash_player`, `load_salt`, `langfuse_client`. Sink errors are logged and dropped. |
| `src/cardsim/assistant/registry.py` | One Langfuse prompt per coach line (`prompt_name(line)`: `coach`, `coach-4h`) as the registry; `push`, `rollback`, `remote_versions` and `CoachSource` take a `line`, `promote` takes it from the version: `push` (each config as a prompt version, the rest of the config as its JSON config), `promote` (moves `production` only when `find_comparison` + `evals.compare` show no regression; old one gets `previous`), `rollback`; `CoachSource.current()` picks a new conversation's coach: a fixed version or the `production` label, always the bundled config, falling back to the default (logged) when Langfuse is down, the version is not bundled or the tools differ. CLI `scripts/coach_registry.py`. |
| `src/cardsim/assistant/langfuse_evals.py` | `upload_cases` (cases → dataset `coach-cases`, archived when removed), `upload_run` (a saved run → one experiment per coach, replayed as traces with no model calls; today's scorers as scores). |
| `src/cardsim/assistant/evals.py` | Offline evals: `load_cases` (`evals/coach/cases.toml`, or `CASES_4H` = `evals/coach/cases_4h.toml` whose top-level `variant = "four_handed"` sets each `Case.variant`: its tracker and coach session), preludes, `{text}`, `run_case`, `run_suite` (repeats, threads, `results/coach_evals/<time>-<coaches>/turns.jsonl` + `summary.json` with Wilson intervals), `saved_runs` / `rescore` (score a saved run again), `compare` (regressions beyond 2 SE). CLI `scripts/coach_eval.py`. |
| `src/cardsim/web/two_handed.py` | `WebGame` (true deal + the human's `TableTracker`, bot moves (`BOTS`: `pimc` = `PIMCAgent`, `heuristic`; `set_bot`, `/api/bot`), match score, log, `hint`, `chat` with a read-only coach, practice deals via `new_hand(setup=...)` that pause the match hand, `undo(to)` back to any of the human's decisions this hand from per-move snapshots in `history`), `warm_up`. |
| `src/cardsim/web/four_handed.py` | `FourHandedWebGame`: the human at South (seat 0), bots on seats 1–3 (`BOTS`: `pimc`, `heuristic`; an unknown name such as `rules` falls back to `pimc`), side scores `{"us", "them"}`, 3- or 4-card `last_trick` with `our_side`, `hint`, `review` (the coach's cached `hand_review`), `undo`, practice deals (`hand`, `upcard`, `left`, `partner`, `right`, `dealer`), and the four-handed coach (`chat` with a read-only `FourHandedSession`, `coach_source` for the `four_handed` line). Same interface as `WebGame`. |
| `src/cardsim/web/hand_log.py` | `HandLog` (one JSON line per match hand in daily `YYYY-MM-DD.jsonl`, never raises, player id = invite name or salted hash as for coach traces; `environment` `development` locally, `production` hosted; `play-web` logs by default, `--no-hand-log` turns it off) and `HandRecorder`, the mixin both web games use: `_log_hand_start` after the deal, `_log_move`, `_log_undo` (keeps the discarded events), `_log_help` (hint, review, coach = typed question, coach_review = write-up; `SCHEMA` 2), `_log_hand_end` (finished; again with a higher `seq` if a review or undo follows), `_log_leave_hand` / `close_hand_log` (abandoned; `SessionStore(on_drop=)` calls it). Practice deals are not logged. Each variant provides `_deal_record`, `_score_view`, `_log_settings`, `_is_done`; `deal_record` / `deal_from_record` in `web/<variant>.py` (variant part `deal_from_record`). |
| `src/cardsim/analysis/hand_logs.py` | Reading hand logs offline: `load_hands` (last `seq` per `hand_id`), `rebuild` (the tracker and the true game replayed and cross-checked), `review_record` (the variant's `review_hand` with the record's samples, `pass_mode` and bidder: the live Review game's grades; `timeline=False` skips the win-chance chart for batch grading), `lines` (every line of play, undone ones first, for first choices), `help_events` (hints, reviews, typed `coach` questions and `coach_reviews` for any schema; schema 1 write-ups told apart by timing). |
| `src/cardsim/analysis/players.py`, `players_page.py` | Player stats from hand logs: `hand_facts` (a finished hand's outcome from the player's seat, no analysis), `grade_hand` (positions built from `cardsim.data.human` rows: one per position with `first` and `final` graded moves and features: bid round, seat, point count, CFR call probability; play type), `grade_all` (grades into decision-table rows, `graded/{deals,decisions}/variant=<v>/<hand_id>-<seq>-w<samples>-<LABEL_VERSION>.parquet`, process pool; needs the `data` extra), `player_stats` (per player and variant: base stats, per-kind `ev_lost` / agreement / grade mix, leaks, calls by count, undo, hinted against unhinted, luck, trend, pace, a per-hand `series`; every figure `{value, se, n, few}`; `min_decisions=`/`min_hands=`, defaults 10 and 5, CLI `--min-decisions`/`--min-hands`; output gains `league`), `build_players` (leaves out `exclude`, default `TEST_PLAYERS` = Claude's `overlord_claudius`; CLI `--exclude NAME`, `--keep-test-players`); `player_league.py`: `league` (per variant: shrunk rankings with `shrink`, Wilson intervals, luck centred on the pool, skill and results ratings on the Elo scale against the bot = 1500 via `match_win_prob` (pool hand outcomes made symmetric, `tilt`ed to the edge, race to the target by DP) and `elo`; methods in `docs/player_analytics_plan.md`); `render_players_html` (the page) with `league_page.py` (`render_league`: leaderboard, forest plots, luck-vs-skill scatter, stacked bars as server-rendered SVG with `<title>` tooltips and a table per chart; players are not coloured). `cardsim players`; `play-web` serves `/players` (`make_server(players_dir=)`, local by default, `--players-public` when hosted). |
| `src/cardsim/web/coach.py` | `CoachChat`: the coach conversation both web games mix in (`_init_coach`, `chat`, `clear_chat`, `_reset_coach` after a new hand, undo or resumed hand, `_coach_view`). `chat(kind=)`: `"question"` (typed) or `"review"` (the write-up after Review game: the page sends `kind`, the server asks its own `REVIEW_PROMPT`, one per `review()` call via `_review_done`; logged as `coach_review`, traced as `kind: review`). |
| `src/cardsim/web/variants.py` | `VariantGames`: one game per variant in a session (built on first use), `set_variant` (`/api/variant`), `view()` adds `variant` and `variants`; other attributes pass through to the current game. `cardsim play-web` (and each `SessionStore` session) serves one; `--variant` picks the first. |
| `src/cardsim/web/server.py` | `make_server`/`serve`: stdlib HTTP. Pages `/` (play) and `/setup` (deal setup) share `web/static/index.html` (vanilla JS, client-side routing, no build step); `/faq` is the static `web/static/faq.html` (no script) with the shared `NAV` bar; `/dashboard` is `render_html` with the same bar (plus links to each variant's page), for `?variant=` or else the session's current variant, rebuilt when a manifest changes and cached in `<results-dir>/.dashboard-cache/` (`.dashboard-cache-<variant>/` for others) so restarts serve it at once (hosted, `--results-dir /data/results` on the Fly volume). JSON API `/api/state`, `/api/new` (`reset` or `setup`), `/api/act`, `/api/undo` (`to`), `/api/hint`, `/api/chat`, `/api/review` (the review behind the **Review game** button, which then sends the coach a review write-up request, `kind: "review"`), `/api/variant`; `/join/<token>`, `/healthz` (`?deep=1`: the log shipper's state, from `make_server(health=...)`). `make_server` takes one game (`WebGame` or `VariantGames`; local, open) or a `SessionStore`, plus an optional `HostConfig`. The page draws the two-handed board (`#board2`) or the four-seat board (`#board4`) from the view's `variant`. |
| `src/cardsim/web/hosting.py` | What `play-web --public` adds: `Invites` (name → token; `/join/<token>` sets a cookie HMAC-signed with that token, so changing a token revokes it), `SessionStore` (one `WebGame` per `cardsim_sid` cookie, LRU cap + idle expiry, `on_drop` hook, `close`), `HostConfig` (body size, hint-sample cap, a semaphore on concurrent hints/bot moves, error detail, `coach`), `CoachGuard` (daily dollar budget, per-friend daily and per-minute limits, length cap, off switch; `admit(kind="review")` checks only the switch, length and budget; persisted to a JSON file in the state dir). Coach cost comes from `Usage` counted by each backend and `PRICES` in `assistant/backends.py`; `trim_history` bounds the resent conversation. Deployment: `Dockerfile`, `deploy/entrypoint.sh`, `fly.toml`, [docs/deploy.md](docs/deploy.md). |
| `src/cardsim/cli.py` | The `cardsim` command. |
| `configs/` | TOML rule sets (`two_handed_euchre.toml` = house rules, `two_handed_euchre_chellman.toml` = per-trick scoring). |
| `docs/results_schema.md` | Every manifest field and records column. |

## Studies

For running, extending, analysing or writing up a study, follow the project skill
[.claude/skills/study/SKILL.md](.claude/skills/study/SKILL.md) (seeds, cost, pooling,
statistical rules, findings format).

## How to answer questions

| Question | Call |
|---|---|
| "Should I call or pass with this hand?" / "Which suit?" | `query.best_call_for({"hand": ..., "up": ..., "opp_up": ..., "role": "non_dealer"})`, or `uv run cardsim analyze-deal --hand "..." --up "..." --opp-up "..." --json`. It uses stored study rows when the same visible cards were studied, else evaluates fresh. |
| "I'm the stuck dealer, which suit?" | Same, with `"role": "dealer_stuck"` / `--role dealer_stuck`. |
| "What are the odds for each option on this deal?" | `evaluate_bid(game, state, n_samples=400, seed=...)`; read `options[name].metrics["make"/"march"/"euchred"/"ev"]`. |
| "Which card should I play?" | Real table: keep a `TableTracker` (or `cardsim table ...`) and call `advise(tracker)` / `cardsim advise --json`. From a simulated state: `recommend_play(game, state)`. |
| "What should I do now?" (any phase) | `advise(tracker)`: picks bid or play analysis; `margin_in_se < 2` means a close call. |
| "How often does calling with ≥ 3 trumps and a bower succeed?" | `query.call_success_rate(run_id, decision_role="non_dealer", trumps_hearts=(3, None), right_hearts=1)`. For "the hand's best suit", filter on `best_strength_suit` or work with `load_run` + pandas. |
| "How often should the non-dealer pass?" | `uv run cardsim summarize RUN_ID --json` → `roles.non_dealer.best_action_counts`, `call_rate`. |
| "How good is the heuristic agent?" | `summarize` → `heuristic_matches_best`, `heuristic_ev_loss`. |
| "Show me the results" / "Update the dashboard" | `uv run cardsim dashboard` → `results/dashboard.html`; for data, `dashboard_data("results")`. |
| "What studies exist?" | `query.list_runs()` / `uv run cardsim list-runs --json` (`--game four_handed_euchre` for one variant). |
| "Which four-handed bot is strongest? Does CFR bidding help?" | `docs/findings/four_handed_methods.md`; `uv run python scripts/four_handed/methods.py show 4h_methods_20k` (or `4h_thresholds_20k`, `4h_cfr_2m`; pilots `4h_methods_2k`, `4h_thresholds_3k`), `cardsim.analysis.four_handed.dashboard.tournament_summary` / `cfr_summary`. New runs: `methods.py train / tournament / thresholds / probe` (ask the owner before long runs; `--resume` continues a stopped tournament). |
| "When should I order up / go alone in four-handed?" | `docs/findings/four_handed_pilot.md`; data from `uv run python scripts/four_handed/analyse_bid_study.py 4h_pilot_2k_w200` or `cardsim.analysis.four_handed.dashboard.run_summary`. |
| "How do these rules play out between agents?" | `uv run cardsim simulate --n 10000 --agents heuristic,random --json`. |
| A question the stored data can't answer | Run a targeted study: `uv run cardsim study --n N --samples S --pass-mode ... --run-id ...`, then query it. |

When reporting numbers, include the sample size and standard error, and mention the
relevant bias: `pass_mode` for pass values, strategy fusion for play and bid values (see
the README's Methodology section, or the `notes` field in results and manifests).

## Design notes and gotchas

- **Player league is relative to the pool:** luck and the skill rating are measured
  against the mean of every logged hand of the variant (all players), not against the
  analysis' own view, because the analysis models the bots as strong: against the
  heuristic bot "luck after the deal" averages well above 0. So adding a player's hands
  moves everyone's figures slightly, a variant with one player rates skill = results,
  and results compare only players who faced the same bot (the page names it).
- **Local vs public web app:** plain `play-web` must stay open and single-game for local
  development (tests rely on it: no cookies, any Content-Type, full error text). Anything
  that only matters online goes behind `--public` / `HostConfig`. Page scripts run under a
  nonce CSP: no inline `on...=` attributes, and put server or error text in the DOM with
  `textContent`, never `innerHTML`.
- **Shown-out inference:** a player who fails to follow suit has no card of that effective
  suit in *hand*; their face-down cards still might. `determinize` applies this only to
  the opponent's hand.
- **Pending flips:** with `flip_timing = "after_trick"`, a played stack keeps its card in
  `down[p][i]` until the trick ends; the observation's `hidden_down` marks it unseen. In
  `TableTracker`, a turned-up card the player has not given yet is a placeholder: never
  show it (summary prints `??`).
- **Uniform determinization:** draw the opponent's hand uniformly from the allowed cards,
  then a uniform permutation of the rest into the down slots. `recommend_play(...,
  trump_weight=w)` is the only non-uniform path: `advise` (Hint panel, coach, reviews)
  uses it by default since 0.8.0, `PIMCAgent(worlds="bid")` only when asked. Pass
  `worlds="uniform"` to `advise` wherever results must match older runs.
- **Minimax sign:** `Minimax` has seat 0 maximize `value_fn`; negate for seat 1 (see
  `minimax_caller_tricks` in `tests/test_solvers.py`).
- **numba cache table:** one process-wide transposition table, entries tagged by a
  per-solver generation; collisions only lose cached work. The first call per process
  costs ~1 s of compilation (cached in `__pycache__`).
- **Pass values depend on the dealer's suit rule.** Since 2026-12-06 (schema 1.2) the
  bots and the `heuristic` pass mode pick the suit by the linear rule
  (`suit_rule="linear"`); every run before that, and `playouts_6k_w100`, used
  `suit_strength`, whose dealer is about 0.025 per deal more generous to passing. Pool or
  compare pass values only across runs with the same manifest `suit_rule` (missing means
  `strength`); `query.best_call_for` already does. `StudySpec(suit_rule="strength")` /
  `--suit-rule strength` reproduce old runs, and the playout scripts pin the rule their
  runs used.
- **Studies evaluate both roles on every deal**; deal *i* uses `seed + i`, so any row is
  reproducible and a study can be extended by running more deals from a later seed.
  Four-handed studies evaluate all eight roles per deal the same way (earlier seats
  forced to pass), so per-role rows are random hands, not the hands that reach that seat
  at a table; filter on `reached == 1` for those.
- **Never pool or compare across variants.** Runs carry their manifest `game`;
  `list_runs(game=...)`, `pooled_groups` and `load_pooled` keep games apart, and the
  dashboard has one page per variant. Code that picks "the latest run" must filter by game.
- **The coach only sees the player's view.** Model-facing code is unit-tested with
  `ScriptedBackend`; behaviour against a real model is checked by the eval cases
  (`evals/coach/cases.toml`), run once each by `pytest -m live` and with repeats by
  `scripts/coach_eval.py`; they check the tracked state and tool calls, and only the
  few words a correct reply must contain.
- **The coach's prompt lives in versioned configs** (`assistant/coach_configs/two_handed/`).
  A released config never changes (a test checks `lock.json`): copy it to a new
  version with `scripts/new_coach_version.py` (`--set bid_guard=true` and the like
  change a field), lock it with `--lock`, and only then change `DEFAULT_COACH_VERSION`:
  the package loads the default at import, so naming a missing version breaks every
  import, the script included. Fields added after 1.0.0 (`LATER_FIELDS`: `bid_guard`,
  `explain`, `explain_play`) default to off and stay out of the fingerprint when off.
  Changing a tool spec changes the tools fingerprint, so the default version's test
  fails until a new major version is made for the new tools. Older versions then
  cannot run: `promote` across a major version needs `--run` with one saved run per
  version, and `rollback` to an older major version refuses (revert the code instead).
  Run it after any change to the system prompt, tool descriptions or tool results.
- **Coach lines:** each variant has its own coach line (`coach_configs/<line>/`, its own
  `lock.json`, default version, tools fingerprint and Langfuse prompt). Changing a
  four-handed tool spec changes only `tools_fingerprint("four_handed")`, so only the
  four-handed default needs a new major version (`4h-2.0.0`). `CoachConfig.line` is a
  later field (left out of the fingerprint at `two_handed`), so the two-handed
  fingerprints did not change. `cardsim assistant --variant four_handed` and
  `play-web`'s four-handed game use the four-handed line; `--coach` naming a version of
  the other line gives this line its default.
- **Which coach runs where:** `cardsim assistant` runs `--coach` (default the bundled
  default version); `play-web` defaults to `--coach auto`, which follows the Langfuse
  `production` label when the `LANGFUSE_*` keys are set. The label only chooses among
  bundled configs: the fetched prompt text is never run, so a version reaches the app
  only by a release. Model and effort come from the version unless `--model`/`--effort`
  override them. A web conversation keeps its version for the life of its game.
- **Tracing never breaks the coach:** every tracer call is guarded (`QuestionTrace`),
  and unit tests use `tests/fake_langfuse.py`, never the network. By default traces hold a
  salted hash of the player name (`trace_salt` in the state dir, or `CARDSIM_TRACE_SALT`);
  with `CARDSIM_TRACE_NAMES=1` (set in `fly.toml`) they hold the invite name itself, so
  the Langfuse Users page shows who asked. Never the token, cookies or IP. `--trace` is
  `off` by default everywhere.
- **Langfuse environments:** `langfuse_client` sets the environment from
  `LANGFUSE_TRACING_ENVIRONMENT`, else `development`; `fly.toml` sets `production`. Eval
  uploads (`run_experiment`) are tagged `sdk-experiment` by the SDK. Filter by
  environment in Langfuse to keep live play, local testing and evals apart.
- **Long runs on the owner's Mac get throttled:** a `data generate` (or study) started
  from a background shell can later be moved to macOS background QoS: priority 4 in
  `ps -o pid,pri,nice`, efficiency cores only, ~24% CPU a worker, chunks ~5× slower.
  Check `pri` on the workers now and then; `taskpolicy -B -p PID` (each worker and the
  parent) lifts it in place, and `renice -n 20` keeps the owner's apps first. The owner
  wants these runs in the background (high nice, a few cores left free). Only one
  session should drive a run: restarting it orphans the old pool's workers, which can
  write the same chunk folders as the new run (this generator has no lock).

## How to add a new game

1. Write a frozen config dataclass of rule options with validation in `__post_init__`.
2. Implement the `Game` protocol (`src/cardsim/core/game.py`) with immutable states and
   int actions. For PIMC, also implement `determinize`, and optionally `count_worlds` and
   `enumerate_worlds` for exhaustive mode. Add `summary(state)` if `run_many` should
   record game-specific fields.
3. Register it in the game package's `__init__.py`:
   `register_game("my_game", MyConfig, MyGame)`, and import that package from
   `src/cardsim/games/__init__.py`.
4. Add `configs/my_game.toml` (`game = "my_game"` and a `[rules]` table).
5. Add tests in `tests/`: rules, random-play invariants, determinization consistency,
   and the generic `Minimax` against any fast solver you write.

A new euchre variant goes in its own subpackage in each layer (see "Code layout"):
`games/euchre/<variant>/` (game, config, tracker, agents, solvers),
`analysis/<variant>/`, `assistant/<variant>/` with its own coach line in
`assistant/coach_configs/<variant>/`, `web/<variant>.py`, `tests/<variant>/`,
`scripts/<variant>/`. It reuses `games/euchre/rules.py` and registers a `Variant` in
`cardsim/variants.py` so the web shell, CLI, studies and dashboard can find it.

## Conventions

- **uv** for everything; **ruff** for lint and format (rules `E,F,I,B,UP,NPY,D,SIM,RUF`,
  line length 100).
- **numpy-style docstrings** on every public object (tests are exempt).
- Keep hot paths on int bitmasks. Keep the pure-Python solver as the reference whenever
  you add a compiled one, and test that they agree.
- **Gitflow**: `main` and `develop`; one `feature/*` branch and one PR into `develop` per
  section. Stack branches when a section depends on an unmerged one.
- **No AI attribution** in commit messages or PR bodies (no `Co-Authored-By`, no
  "Generated with" lines).
- Merge only through a PR whose CI `check` job (`.github/workflows/ci.yml`: ruff check,
  ruff format --check, pytest) has passed; a ruleset blocks direct pushes to `develop`
  and `main`. Never bypass it (`gh pr merge --admin` is denied); only the owner may.
  The same workflow's `docker` job builds the web app's image and checks `/healthz`
  on each PR (not required by the ruleset, but a red X there means the image is broken).
- **Deploys** are automatic and release-only: pushing a `vx.y.z` tag on `main` runs
  `.github/workflows/deploy.yml` (on-`main` guard, ruff + pytest, `flyctl deploy
  --remote-only --ha=false`, `/healthz` check). Never push a release tag, run
  `fly deploy` or change Fly secrets without the owner's say-so; see
  [docs/deploy.md](docs/deploy.md).
- Fill in `.github/pull_request_template.md` for every PR; delete checklist lines that
  do not apply rather than ticking them.
- Study outputs go to `results/` (gitignored). Bump `SCHEMA_VERSION` in
  `analysis/study.py` and update `docs/results_schema.md` when the records layout changes.
