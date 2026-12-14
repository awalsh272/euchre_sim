# Decision datasets: schema 1

One set of tables holds every decision, whoever made it: people in the web app, bots,
and the solver's self-play. The solver's labels (PIMC values of every legal move) train
a policy and value network; the same tables feed analytics (player stats, bot
comparisons) in DuckDB, pandas or Polars. Code: `src/cardsim/data/` (`schemas.py` is
the authority; this page explains it). Needs the `data` extra:
`uv sync --extra data` (pydantic, pyarrow).

```bash
uv run cardsim data check results/datasets/2h-mix/v1   # a dataset version
uv run cardsim data check /path/to/hand_logs           # raw web hand logs
```

## Layers

| Layer | What | Format |
|---|---|---|
| raw | web hand logs, one JSON line per hand (`cardsim.web.hand_log`, `schema` 1 or 2) | JSONL, as written |
| canonical | `deals`, `decisions`, `reference` tables, one schema for every source | Parquet, validated by `cardsim data check` |
| derived | training shards (tensors), analytics marts, `players.json` | rebuilt from canonical, never edited |

The canonical tables are lossless and replayable: a deal row holds the whole deal and
every action, so a position is rebuilt by replaying `actions[:at]`, and a new feature
encoding or a new label never needs new games. Training-specific encodings (one-hot
planes, padded histories, dense label vectors) belong in the derived layer, versioned
with the model code that reads them.

## Why Parquet, and these types

- **Columnar and typed**: queries read only the columns they need; DuckDB, pandas,
  Polars, Spark, Hugging Face `datasets` and PyTorch data loaders (via pyarrow) read it
  directly, with no export step.
- **Hive partitions**: `decisions/split=train/kind=play/part-00000.parquet`. A training
  job reads one split and kind; DuckDB's `read_parquet(..., hive_partitioning=true)`
  exposes `split` and `kind` as columns.
- **Fixed-shape view**: `infoset` is an Arrow struct of int8 card ids, int32 card
  bitmasks and fixed-size lists, so a batch converts to dense numpy arrays without
  parsing (`tests/test_data.py::test_infoset_reads_as_dense_arrays`).
- **Dense action space** per variant (`N_ACTIONS`: two-handed 29). Labels are lists
  aligned with `legal` (compact, no padding); scatter them into a 29-vector with a
  legal-move mask for training.
- **Immutable, hashed versions**: every file's SHA-256 is in the card and
  `MANIFEST.sha256`; a version is never rewritten, a new one names its `parent`.

Cards are ids 0–23, suit-major (`EUCHRE_SPEC`: suits `C D H S`, ranks `9 T J Q K A`,
`card = suit * 6 + rank`), -1 for none; a set of cards is a bitmask of ids. Two-handed
actions: 0–23 play a card, 24–27 call clubs/diamonds/hearts/spades, 28 pass.

## Dataset layout

```
generated/<dataset>/<version>/            (local mirror: results/datasets/<dataset>/<version>/)
  card.json            the dataset card (DatasetCard)
  README.md            the card, rendered
  profile.json         statistical profile of the tables (cardsim.data.profile)
  MANIFEST.sha256      "<sha256>  <path>" for every other file
  push.json            written by data push: whether data check ran first (not in the manifest)
  deals/split=<s>/part-NNNNN.parquet
  decisions/split=<s>/kind=<k>/part-NNNNN.parquet
  reference/part-NNNNN.parquet
```

Work files of a run in progress (chunks, the run's config) live beside the version, in
`<dataset>/_work/<version>/`, so a version folder only ever holds what is published.

## `deals`

| Column | Type | Meaning |
|---|---|---|
| `deal_id` | string | `<dataset>/<version>:<deal_seed>`; the hand log's `hand_id` for human hands |
| `variant` | string | `two_handed` or `four_handed` |
| `source` | string | `solver`, `bot` or `human` |
| `rules` | JSON text | the game's config fields; `rules_hash` is its SHA-256 |
| `deal_seed` | int64 | seed the deal was dealt from (`numpy.random.default_rng(deal_seed)`), null for human hands |
| `dealer` | int8 | dealer seat |
| `deal` | JSON text | every card, as `deal_record` writes it (two-handed: `hands`, `up`, `down`) |
| `actions` | list of [seat, action] | every action of the hand |
| `complete` | bool | the actions end the hand |
| `policy` | list of string | policy per seat |
| `points` | list of float | points per seat (`game.returns`) |
| `tricks` | list of int16 | `state.tricks_won` |
| `split` | string | `train` / `val` / `test`, null for human hands |
| `cardsim_version`, `git_sha`, `environment`, `created_at` | string | provenance |
| `raw_sha256` | string | human rows: SHA-256 of the hand record as canonical JSON (the raw source); null for generated deals |

`raw_sha256` was added after schema 1 shipped. It is optional: files written before it
(v1, D2's chunks, older graded hands) lack the column and read as null, and `assemble`
fills it with nulls in chunks that lack it. To find a row's record, hash each line of
the hand logs as `canonical_json(json.loads(line))` (`cardsim.data.human.record_sha256`).

## `decisions`

| Column | Type | Meaning |
|---|---|---|
| `decision_id` | string | SHA-256 of `deal_id\|line\|line_no\|at`: the join key |
| `variant`, `deal_id`, `deal_seed` | | the deal |
| `at` | int16 | index of the decision in the line's actions |
| `seat` | int8 | seat to act |
| `kind` | string | `bid`, `discard` or `play` |
| `round` | int8 | bidding round (bids only) |
| `trick` | int8 | trick number, 0-based (plays only) |
| `line`, `line_no` | string, int16 | `selfplay`; for people `final`, `first` or `undone` (several undone lines: `line_no`) |
| `split` | string | the deal's split |
| `source`, `policy`, `actor` | string | who decided: source, the seat's policy, the player id for people |
| `infoset` | struct | the decider's view only (below) |
| `infoset_key` | string | SHA-256 of the infoset's canonical JSON: same view, same key |
| `legal`, `legal_names` | list | legal action ids (sorted) and their names |
| `action`, `action_name` | int16, string | the move made |
| `forced` | bool | one legal move |
| `ev`, `ev_se`, `ev_std` | list of float | per legal move: mean net points for the decider over worlds, its standard error, its standard deviation |
| `tricks`, `p_make` | list of float | per legal move: expected tricks, chance the caller makes it |
| `label_engine`, `n_worlds`, `world_mode`, `worlds`, `pass_mode`, `suit_rule`, `label_seed`, `label_git_sha`, `label_version` | | label provenance |
| `pimc_action`, `value` | int16, float | argmax `ev` (ties as `PIMCAgent`) and `max(ev)`: policy and value targets |
| `ev_lost`, `grade`, `close_call` | | the move made, graded as the review does |
| `seat_role`, `point_count`, `alone`, `play_type` | | analytics features, as the player stats use them |
| `cardsim_version`, `git_sha`, `environment`, `created_at` | string | provenance |
| `advice_action`, `advice_p` | int16, list of float | four-handed tables only: the move the advice recommends when another policy picks it (the CFR bidder's most likely bid, which can differ from `pimc_action`), and that policy's probability of each legal move |

`ev` is in the decider's net points for the hand (four-handed: the decider's side's), as
the review's `ev`; `|ev|` is at most 2 two-handed, 4 four-handed. Unlabelled rows
(forced moves, unlabelled sources) have null labels. The two-handed `decisions` schema
has no four-handed columns, so a two-handed file is the same whatever four-handed adds.

### Two-handed `infoset` (version 1)

Seats are relative to the decider: 0 the decider, 1 the opponent.

| Field | Type | Meaning |
|---|---|---|
| `am_dealer` | bool | the decider dealt |
| `phase` | int8 | 0 non-dealer bids, 1 dealer bids, 2 play |
| `trump` | int8 | suit 0–3 or -1 |
| `caller` | int8 | -1, 0 or 1 |
| `hand` | int32 | the decider's hand (bitmask) |
| `my_up`, `opp_up` | int8[4] | face-up card per stack, -1 for none |
| `my_covered`, `opp_covered` | bool[4] | a face-down card still under that stack |
| `opp_hand_size` | int8 | |
| `trick_lead` | int8 | card led to this trick when the decider follows, else -1 |
| `leader` | int8 | who leads this trick (-1 while bidding) |
| `tricks_won` | int8[2] | decider, opponent |
| `played` | int32 | every card played (bitmask) |
| `shown_out` | int8[2] | 4-bit masks of suits each failed to follow |
| `hist_seat`, `hist_action` | list of int8 | every action so far (all public) |

`cardsim data check` proves each stored infoset equals the one derived from its replayed
position, and a test proves that resampling every card the decider cannot see leaves it
unchanged.

### Four-handed `infoset` (version 1)

Seats are relative to the decider: 0 the decider, 1 the left opponent, 2 the partner,
3 the right opponent; sides: 0 the decider's, 1 the other.

| Field | Type | Meaning |
|---|---|---|
| `dealer` | int8 | the dealer |
| `phase` | int8 | 0 bidding round 1, 1 the dealer's discard, 2 bidding round 2, 3 play |
| `upcard`, `picked_up` | int8, bool | the turned-up card; the dealer picked it up |
| `trump`, `maker`, `alone`, `out` | int8, int8, bool, int8 | trump suit (-1 none), maker (-1 none), the maker goes alone, the seat sitting out (-1 none) |
| `hand` | int32 | bitmask of the decider's hand |
| `discard` | int8 | the decider's own discard when they dealt and picked up, else -1 |
| `hand_sizes` | 4 × int8 | cards in each seat's hand |
| `trick` | list of int8 | cards played to the current trick, in order |
| `leader` | int8 | who leads the current trick (-1 before play) |
| `tricks_won` | 2 × int8 | [the decider's side, the other side] |
| `played` | int32 | bitmask of every card played |
| `shown_out` | 4 × int8 | per seat, 4-bit mask of effective suits it failed to follow |
| `hist_seat`, `hist_action` | list of int8 | every public action so far; another seat's discard is -1 |

The same check and resampling test hold four-handed.

## Human rows (`cardsim players`)

`cardsim players` grades every decision in the web hand logs into these tables
(`cardsim.data.human.human_rows`): one `deals` row per hand (`deal_id` the `hand_id`,
`source="human"`, `policy` `human` for the player's seat and the bot's name for the
others) and one labelled `decisions` row per position the player decided at, with
`actor` the player. Labels are the Review game button's, on what the player could see:
`ev`, `ev_se` and `p_make` per legal move from the advice (200 worlds by default;
two-handed plays with bid-weighted worlds, bids and four-handed uniform), `grade` and
`close_call` as the review, `label_version` `review-2`. Every line of play counts,
undone ones too, and each position once:

- `final`: a move of the hand as it ended (`at` indexes the deal's `actions`, so the
  check replays it);
- `first`: the first move made at a `final` position when an undo changed it (same
  `at`, right after its `final` row);
- `undone`: a position only an undone line reached (`line_no` is the undo, `at`
  indexes that line's actions).

They live in `results/players/graded/deals/variant=<v>/` and `.../decisions/variant=<v>/`,
one file per hand named `<hand_id>-<seq>-w<worlds>-<label_version>.parquet`; a hand
counts as graded once its decisions file exists, and a later copy of a hand (higher
`seq`) replaces the older files. The player stats are computed from these rows
(`positions_from_rows`); `cardsim data check results/players/graded` checks them.

`cardsim players ... --push` (with the laptop key from `.env` and the `storage` extra)
then checks the rows and mirrors them to the bucket: `graded/` to `derived/human/`
(`deals/`, `decisions/` and a `MANIFEST.sha256` written last) and `players.json` /
`players.html` to `derived/players/`. `derived/` is rebuilt from `raw/`, so a changed
file is replaced (the bucket keeps the old version 30 days), unlike `generated/`. No key
can delete, so a file the laptop pruned (an older copy of a re-logged hand) stays in
the bucket: it is left out of the manifest and the push says how many there are;
readers go by the manifest. A hand that fails to grade is left out, counted in
`players.json` (`ungraded`, with each `hand_id` and error in `ungraded_hands`) and
printed; `--fail-on-ungraded` makes it exit 1 (after writing the page, before
`--push`). `derived/human/` holds player names, as `raw/` does
(`cardsim data forget` covers both: [deploy.md](deploy.md#deleting-one-persons-data)).

## `reference`

Independent labels for test decisions, joined by `decision_id`: `ref_ev`, `ref_ev_se`
(aligned with the decision's `legal`), `ref_n_worlds`, `ref_worlds`, `ref_seed` (a seed
stream apart from the label's), `label_git_sha`, `label_version`, `created_at`. Measuring
a model's regret against these, not against the labels that chose PIMC's move, avoids the
winner's curse.

## Generating a version (`2h-mix`)

```bash
uv sync --extra data
uv run cardsim data generate --version v1 --seeds 1000000:1056000 --workers 7 \
    --out results/datasets            # resumable: rerun the same command after a stop
uv run cardsim data check results/datasets/2h-mix/v1
uv run cardsim data check results/datasets/2h-mix/v2 --against results/datasets/2h-mix/v1
uv run --extra storage cardsim data push results/datasets/2h-mix/v1   # with .env loaded
```

`cardsim.data.generate` plays each deal with one matchup drawn per deal (`policy_mix`):
PIMC against PIMC, against the heuristic bot or against the guide-rules bot, PIMC's seat
drawn too. With chance `epsilon` (0.1) a card play is a random legal card, so the data
holds positions good play never reaches. Bids come from each seat's policy (PIMC bids as
the heuristic does).

Every card play with a choice, of both seats, is labelled by PIMC: `n_worlds` (100)
sampled deals of the hidden cards, weighted by the opponent's bid (`worlds="bid"`, as the
Hint panel, coach and grader), each solved double-dummy; positions with few enough
consistent worlds are enumerated exactly (`world_mode="exhaustive"`). The PIMC seat plays
its own label's best card, so one solve serves both. Labelled test plays also get a
`reference` label at 400 worlds from another seed stream. Forced moves stay unlabelled;
bids are unlabelled in v1.

From v2, `--bid-worlds N` labels every bid with a choice by `evaluate_bid`, as the Hint
panel values bids: `N` uniform worlds (nothing is known of the opponent's hand yet), a
pass valued by what a model dealer then does (`pass_mode`, `heuristic` by default, and
`suit_rule`, both on the row), with the same label columns as plays (`tricks` are the
bidder's: after a pass the dealer is the caller). The bids themselves are still made by
each seat's policy, so the labels change no trajectory. Test bids get a reference label
too. `--reuse v1` takes the parent version's finished chunks for the same seeds and only
labels their bids (`relabel_bids`): deals and play labels are kept, renamed into the new
version. The parent's play config must be the same, and a reused chunk's rows equal
what generating it afresh would give. Everything is seeded (deal, matchup and exploration, each label by
`label_seed(deal_seed, at, stream)`), so a version rebuilds from its card.

Deals run in chunks of consecutive seeds (`--chunk`, 200) on worker processes; a chunk
counts as done once its `done.json` is written, so a stopped run resumes. A rerun with
another config is refused. `assemble` (run at the end, or `cardsim data assemble`)
streams the chunks into the partitioned tables (≤ 100k rows a file), picks the gate (the
2,000 lowest unforced test `decision_id`s), and writes the card, its rendered README, the
profile and the manifest. It builds all of this in `_work/<version>/_assembling/` and
renames it to the version folder at the end, so a crash leaves no half-built version
(rerun it); a version folder that holds files but no `card.json` (a partial build by
older code) is refused until removed. Chunks written by older code (no `raw_sha256`
column, no `provenance` in `done.json`) assemble as they are. An assembled version is
immutable: `generate` and `assemble` refuse it, and `data push` refuses to replace a
different object in the bucket (it uploads the manifest and card last, so a reader that
waits for `card.json` sees a whole version).

`data push` runs `data check` on the folder first and refuses if it fails. That replays
every decision, which takes a while at full size; `--skip-check` pushes without it. Either
way the push writes `push.json` into the folder and uploads it with the version:
`checked`, `skip_check`, the check's summary, and the code's `git describe`. Its content
depends only on those, so rerunning an interrupted push resumes; rerunning with another
choice is refused as a different object.

### Provenance

The card's `provenance` (optional; cards from before it lack it) records the code and
environment (`cardsim.data.provenance.code_provenance`): `assemble` (at assembly) and
`generate` (each distinct one the chunks recorded in their `done.json`; chunks from
older code recorded none), each with `git_sha`, `git_describe` (`--dirty` marks
uncommitted changes), `dirty`, `python`, `packages` (numpy, pyarrow, numba, pydantic),
`uv_lock_sha256` and `label_code_sha256`; and `row_git_sha`, the distinct `git_sha` of
the deal rows. Rows keep their plain `git_sha` (no dirty flag on rows: that would change
the schema of every table for a fact the card already holds per chunk). The README's
"Code" line summarises it.

`label_code_sha256` hashes the modules that compute labels (`LABEL_CODE`: PIMC, the
double-dummy solvers, `evaluate_bid`, and for human rows the advice and review).
`tests/test_label_code.py` records each hash beside its `LABEL_VERSION`, so CI fails a
PR that changes those modules without bumping the label version (or, if labels cannot
change, updating the recorded hash and saying why).

### Profile and drift

`profile.json` (`cardsim.data.profile.profile_dataset`, streamed a batch at a time,
quantiles from 0.001-point histograms) holds:

- `deals`: count per split and split shares (the rule gives 0.90/0.05/0.05);
- `labels_per_deal`;
- `groups`: decisions grouped as `play` and `bid/<pass_mode>` (bid labels are new in v2
  and depend on the dealer model, so they are profiled apart). Per group: `rows`,
  `unforced`, `labelled`, `labels_per_deal`, `value` and `ev_lost` (n, min, max, mean,
  p01, p05, p25, p50, p75, p95, p99), `grade` (count and share of each), `ev_lost_by_policy`
  (n and mean) and `exhaustive_share`;
- `gate`: per group, `agreement` (the label's best move is the reference's best) and the
  reference `regret` of the label's best move (mean, p95, max), on the gate's decisions.

`assemble` writes it. `cardsim data profile VERSION` prints a summary and adds
`profile.json` to a version assembled before profiles existed (the manifest need not
list it; `data check` recomputes it from the tables and fails if it differs, so it
cannot go stale). `cardsim data check VERSION --against OTHER` compares the two
profiles and fails on any of these differences (`cardsim.data.profile.TOLERANCES`):

| statistic | tolerance |
|---|---|
| split share, each split | 0.01 |
| labels per deal, per group | 10% (relative) |
| `value` mean | 0.05 points |
| `value` p05, p50, p95 | 0.10 points |
| `ev_lost` mean | 0.01 points |
| `ev_lost` mean per policy | 0.02 points |
| grade share, each grade | 0.03 |
| exhaustive share | 0.05 |
| gate agreement | 0.05 |
| gate regret mean | 0.005 points |

A statistic is compared only when both versions have at least 200 rows behind it
(`MIN_N`; fewer is a note), and a group only one version has (v1 has no bid groups) is a
note. The tolerances are several times the sampling error at v1's size, so a breach
means the labels or the play changed, not noise; when that is intended (a new label
config), say so in the new version's card instead of loosening them.

## Splits and seeds

`split_for(variant, deal_seed)`: SHA-256 of `"<variant>:<deal_seed>"`, buckets 0–89
train, 90–94 val, 95–99 test. Splits are by deal, so no deal straddles two; any seed
range yields all three, and a later version over more seeds extends each split. Opening
positions can repeat across splits (same view, different deals); the check reports the
`infoset_key` overlap. Generated deal seeds start at 1,000,000; 0–9,999 (the bid studies
the rule bots were fitted on) and 200,000–299,999 (evaluation tournaments) are never
used. The card's `gate` is a frozen list of unforced test decisions for the evaluation
gate.

## What `cardsim data check` checks

Raw logs: JSON, the record schema, and that every hand rebuilds. Tables: every row's
types and invariants (`action` in `legal`, labels aligned with `legal`, finite EVs within
the variant's bound, `ev_se >= 0`, `value == max(ev)`, `pimc_action` best), every deal
replays to its outcome, every self-play or final decision matches its replayed position
(seat, move, legal moves, kind, round, trick, infoset), unique ids, one split per deal,
Hive folders match rows, no human rows in generated data. Datasets: the card, file
hashes and manifest, counts, gate, reference rows (test decisions only), and that
`profile.json` is the profile of the tables. With `--against OTHER`, the drift checks
above.
