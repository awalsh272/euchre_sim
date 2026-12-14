# Data pipeline audit (2026-12-14)

The owner asked: "Has the entire data pipeline been rigorously tested? Does it align to
DE best practices?"

**Short answer.** The happy paths are well tested. Each stage's own code is mostly well
tested, including many failure paths, and one end-to-end test (`test_data_lifecycle.py`)
runs the real pieces in production order on a versioned S3 mock. For a one-person
project that is good work.

The pipeline is **not** rigorously tested in five ways:

1. It has never run at production scale past the pilot.
2. Nothing tells anyone when backups stop.
3. Data quality is checked row by row, never statistically.
4. Several "never" guarantees are kept by our code, not by the bucket.
5. The forget procedure misses two copies of a person's data.

This PR fixes three generator gaps (concurrent runs, a torn `done.json`, overlapping
chunks) and adds 15 tests for untested failure paths. Everything else is proposed below
with an estimate.

Method:

- Read every module of the seven stages and its tests.
- Measured line and branch coverage (`pytest-cov` through `uv run --with`, so no
  dependency was added) on those tests only.
- Checked each suspected gap in the code. Gaps that could be reproduced cheaply got a
  test.

Nothing touched the real bucket.

## Coverage (before this PR)

Branch coverage of the data modules, from the eight data test files (169 s):

| Module | Cover | What the misses are |
|---|---|---|
| `web/hand_log.py` | 85% | `prune` (retention, off in production), git-sha fallbacks |
| `web/log_shipper.py` | 91% | read-back failure after a seal, a second conflict copy |
| `storage.py` | 94% | `LocalStore.delete`/`versions`, S3 errors other than 404 |
| `analysis/players.py` | 94% | a hand that fails to grade, a torn cache file |
| `data/human.py` | 94% | option-id edge cases |
| `data/schemas.py` | 88% | many validator error branches |
| `data/check.py` | **82%** | **most of its failure branches** (see below) |
| `data/generate.py` | 93% | the parallel failure path, an empty work folder |
| `forget.py` | 96% | — |
| total | 90% | |

The number flatters `data check`. Its passing path runs on every dataset test, but most
of the branches that *report* a problem had never fired:

- a deal repeated across files;
- a deal seed outside the card's ranges;
- rules that differ from the card;
- a missing `MANIFEST.sha256`;
- a file the card lists but that does not exist;
- legal moves that are not the replayed position's;
- an infoset that differs from the one derived from the replay.

A validator that has never been seen to fail is half tested. This PR adds a test for
each of the first five. The last two need a schema-valid row that disagrees with the
replay, which is not cheap to build, so they stay open.

## Verdict per stage

| # | Stage | Verdict | Evidence |
|---|---|---|---|
| 1 | Game writes hand logs (`hand_log.py`) | **Tested well** | A logged hand rebuilds and regrades. Write failures never break the game. Dropped sessions log unfinished hands, and undo after the end rewrites the hand. The producer/consumer contract is tested: logs the game writes pass `data check`. Not tested: two processes appending to one day's file (one process per machine today). |
| 2 | Log shipper (`log_shipper.py`) | **Tested well**, not observable | Tested: sealing, idempotency, no overwrite, conflict copies, throttling, wall-clock gap, a failing store and a hanging store (game unaffected), and restore round trips. *Added:* recovery after an outage, a torn read-back retried, and a second conflict copy. Missing: anything that *tells* someone it is failing (gap 1). |
| 3 | Storage (`storage.py`) | **Tested well** | Tested: local and S3 stores, `push_folder` immutability and resume, `sync_folder` replace and leftovers, `pull`, and `restore` merging conflicts and snapshots. IAM was tested only statically (the policies name no `Delete`) and by hand (`aws_storage.py --check`). *Added:* the two keys' policies enforced by moto's IAM. |
| 4 | Grading (`players.py`, `human.py`) | **Partly** | Tested: rows for every line kind in both variants, parity with the pre-S3 code, the cache reused, `--push` refusing rows that fail the check. *Added:* a torn cache file is regraded, and a hand that fails to grade is left out. Weak spot: such a hand is reported only as a log warning, and `players.json` doesn't count it (gap 10). |
| 5 | Schemas and `data check` | **Partly** | Structure and meaning are strong: types, row invariants, every decision replayed against its deal, ids, splits, manifests and card counts. Two things are missing: statistical checks (gap 4), and any run at full scale (gap 3). Several failure branches were never exercised (see above). |
| 6 | Generator (`generate.py`) | **Partly → mostly**, with this PR | Tested before: determinism, resume, config mismatch, immutability, failing chunks, `--reuse` giving the same rows as fresh generation. *Fixed and tested:* a lock (gap A), an atomic and validated `done.json` (gap B), refusing overlapping chunks (gap C). Not tested: `assemble` at full scale (gap 3), and `data push` without `data check` (gap 5). |
| 7 | Forget/redact (`forget.py`) | **Tested well for what it covers** | Tested end to end on versioned moto S3: no version names the person afterwards, `raw_sha256` matches, the shipper makes no conflict copy, and the stats rebuild. What it does *not* cover is the problem (gap 2). |

## Best-practice scorecard

Scale: **good** / **fair** / **weak** / **missing**, judged for a one-person project with
kilobytes of human data a day and up to a few GB of generated data. It is not judged
against a data-platform team.

| Practice | Score | Evidence |
|---|---|---|
| Schema contracts | **good** | Pydantic models plus Arrow schemas for `deals`, `decisions` and `reference`, and one test that keeps them in step. `RawHandRecord` accepts schema `Literal[1, 2]`, so a schema-3 line fails loudly. A producer/consumer test covers the hand log. |
| Schema versioning and migration | **fair** | Versions are explicit: `SCHEMA_VERSION`, `INFOSET_VERSION`, generator `LABEL_VERSION`, grader `LABEL_VERSION = "review-2"`, `GRADE_VERSION`, and hand-log `SCHEMA`. Readers accept raw schemas 1 and 2. The card refuses another `schema_version`. **No migration path for tables.** Schema 2 means regenerating (fine, since versions are immutable and rebuildable from seeds) or regrading (the cache file name changes). Write that rule down. |
| Idempotency | **good** | Tested idempotent: sealing, `push_folder`, `sync_folder`, `pull`, grading (cache) and `generate` (resume). `forget` applied twice finds nothing the second time. |
| Resumability | **good** | `generate` resumes by chunk, and v1 really did resume after a failure at chunk 19 of 278. A failed chunk doesn't stop the others. Grading resumes by hand. Shipper state is rebuilt from `head` after a restart. |
| Atomic writes and publish order | **fair → good** | Good: `LocalStore.put` and grade files use temp+rename, `done.json` now does too, `push_folder` puts `MANIFEST` then `card.json` last, and `sync_folder` puts its manifest last. Weak: `assemble` writes the tables straight into the version folder (no temp folder plus rename), so a crash leaves a half-built folder without `card.json`; readers must treat `card.json` as the commit marker. `derived/` is not atomic across files (gap 7). `restore` writes in place. |
| Immutability of released data | **fair** | Code refuses to overwrite: sealed keys get `.conflict-n` and `push_folder` raises `FileExistsError`. Bucket versioning keeps every overwritten version, and `raw/hand_logs/` and `generated/` have no noncurrent expiry. **The bucket does not enforce it**: the shipper key may `PutObject` over a sealed day and the laptop key over a released version (gap 6). |
| Lineage and provenance | **good** | Every row carries `git_sha`, `cardsim_version` and `created_at`; labels add `label_seed`, `label_version` and `label_git_sha`. The card records `parent`, seed ranges, config, timings, machine and known biases; sealed days carry `raw_sha256`. Gaps: graded rows don't record the raw object (version or hash) they came from, and `git_sha` doesn't flag a dirty tree (gap 9). |
| Reproducibility | **good** | Deterministic seeding (deal, matchup, `label_seed`), tested: same deal gives the same rows, and `--reuse` equals fresh generation. Missing: dependency versions in the card (numpy, pyarrow and Python change RNG or float paths rarely, but they can). Repeat gzip runs give the same bytes. |
| Data quality, structural | **good** | `data check`: types, invariants (action in legal, aligned label lists, finite EVs within bounds, `value == max(ev)`, `ev_se >= 0`), a full replay of every decision, unique ids, one split per deal, Hive folders, human rows kept out of `generated/`, manifest and card hashes, counts and gate. |
| Data quality, statistical | **missing** | Nothing automated checks label distributions, grade mix, per-policy `ev_lost`, label/reference agreement, the 90/5/5 split shares, or drift between versions. The pilot's numbers (agreement 77.5%, regret 0.003) were computed by hand once (gap 4). |
| Partitioning and file sizes | **good** for now | `generated/`: Hive `split=`/`kind=`, 100k-row parts (~25 MB at the pilot's density). `raw/`: one gzip per day. `derived/human/`: two small Parquet files per hand, fine to ~10k hands, after which `sync_folder`'s per-file `HEAD`s and small files call for compaction. |
| Observability and alerting | **weak → good** (gap 1 fixed: heartbeat, `/healthz?deep=1`, daily alert) | The shipper logs `sealed`, `snapshot` and warnings, and counts `errors`, but nothing reads the counter: `/healthz` says `ok` regardless. If the store is misconfigured the app keeps serving with one warning line. No freshness check (gap 1). |
| Orchestration | **fair** | Manual CLI steps, documented in `docs/deploy.md` and `docs/datasets.md`. Fine at this cadence. The risk is a skipped step: `data push` does not run `data check` (gap 5). |
| Access control and IAM | **good** | Two least-privilege users with no delete; TLS-only bucket policy; deletes only under the owner's `aws login`; keys only in env and `.env`. *Added:* a moto test that enforces both policies (13 allow/deny cases). Still unenforced: overwrite (gap 6). |
| Deletion and privacy | **fair** | `forget` is thorough for `raw/` (every version), `derived/` and local copies. It logs a salted hash and runs in the documented order. It misses the volume's coach traces (names on, `CARDSIM_TRACE_NAMES = '1'`) and Fly's automatic volume snapshots, and it can race the app appending (gap 2, since fixed). |
| Backups and DR | **fair** | Two copies: the Fly volume (one machine, `--ha=false`) and one versioned S3 bucket (one region, one account). The restore drill ran once (2026-12-13). Loss window: up to 15 min of play if the machine dies without a clean shutdown and the volume is lost. No scheduled drill, no second region (gap 8). |

## Gaps, ranked by severity × likelihood

Estimates are hours of Claude-paced work including tests, as ranges.

| Rank | Gap | Sev. | Lik. | Fix | Estimate |
|---|---|---|---|---|---|
| 1 | ✅ **Fixed** (`feature/backup-alert`): the heartbeat, `/healthz?deep=1`, `ERROR` logs, a loud disable and the daily `Backup alert` workflow (`cardsim data status`), as proposed; set-up steps in `docs/deploy.md`, "Backup alert". **Was: backups can stop silently.** Shipper failures are only logged, `/healthz` ignores `errors`, and a missing store disables shipping with one warning. Worse: `raw/hand_logs_today/` expires after 30 days, so a sealing failure that runs unnoticed for a month loses the only off-volume copy of those days. | high | medium | The shipper writes a heartbeat object each pass, `raw/_status/env=<env>.json` (last ok, last error, errors, last sealed day), and `/healthz?deep=1` reports it. A scheduled GitHub Action with a read-only key fails, which emails the owner, when the heartbeat shows an error newer than the last success, or is older than the last hand. Log failures at `ERROR`. | 3–6 h |
| 2 | ✅ **Fixed** (`feature/forget-copies`): see below. **Forget misses copies.** The volume's `coach_traces/` name players. Fly keeps automatic volume snapshots for days. `redact` reads the live file, then replaces it, so a hand appended in between is lost. | high | low (nobody asked yet) | Redact `coach_traces/` the same way. Document the snapshot retention: delete the volume's snapshots, or wait the retention out and say so in the reply. Take an `flock` in both `HandLog.write` and `redact_files`. | 2–4 h |
| 3 | **`assemble` and `data check` have never run at full scale.** The pilot was 25k decisions; v1 is about 1M labelled plays, and D2 at least 2M. `check_tables` holds every decision id and every `DealRow` in memory and replays every decision in one process, so time and peak memory are unknown and could be hours or out of memory. | medium | medium-high | Assemble and check a *copy* of v1 under `/usr/bin/time -l` once the run ends, and record the numbers. If too slow, add `--replay-sample p` (replay a seeded sample) and keep only `(split, kind, forced, n_legal)` tuples. | 2–5 h |
| 4 | **No statistical quality checks or drift detection.** | medium | medium | `cardsim data profile VERSION` writes `profile.json` into the card: label ranges and quantiles, grade mix, `ev_lost` per policy, label/reference agreement and regret on the gate, split shares, exhaustive share, labels per deal. `data check --against v1` compares two versions with set tolerances and fails on breach. | 4–8 h |
| 5 | **`data push` doesn't run `data check`**, and a pushed version can never be replaced under its name. One skipped step makes a bad version permanent. | medium | medium | Gate `data push` on a passing check of the folder (`--skip-check` to override, logged in the card's README). Depends on 3 for speed. | 1–2 h |
| 6 | **Fixed** (`feature/storage-integrity`; policy applied by the owner after the next deploy). **Immutability is enforced by our code, not the bucket.** Both keys may overwrite: the shipper a sealed day, the laptop a released version. Versioning keeps the old object, so nothing is lost, but nothing is refused either. | medium | low | Send `IfNoneMatch="*"` on `put` for sealed keys and `push_folder` (S3 conditional writes), and add a bucket-policy deny on `PutObject` to `raw/hand_logs/*` and `generated/*` unless `s3:if-none-match` is `*`. Test on moto if it supports the condition, else by `--check`. | 2–4 h |
| 7 | **Fixed** (`feature/storage-integrity`). **`derived/` sync is not atomic across files.** A reader during a push can see new files under the old manifest. | low | low (only the laptop reads it) | Readers verify file hashes against the manifest; or push to `derived/human/run=<ts>/` and write `latest.json` last. | 1–4 h |
| 8 | **Drill fixed** (`feature/storage-integrity`; replication written up, not built). **One bucket, one region, one account; one restore drill.** | medium | very low | A quarterly `make restore-drill`: restore to a temp folder and compare each day's SHA-256 with the volume's over `fly ssh`. Optionally, replication or a monthly Glacier copy of `raw/` to a second region. | 1–3 h (drill), +2 h (replication) |
| 9 | **Reproducibility details.** `git_sha` doesn't flag a dirty tree, and the card lacks Python, numpy and pyarrow versions and the `uv.lock` hash. | low | medium | Record `git describe --dirty` and the dependency versions in the card and rows. | 1 h |
| 10 | **A hand that fails to grade is a log line only.** | low | low | Count `ungraded` in `players.json` and print it, with an exit status option. | 1 h |
| 11 | **Graded rows don't name their raw source**; the grade cache key is `LABEL_VERSION` and worlds, not the engine's code. | low | low | Add `raw_sha256` of the hand's line to the deal row, and bump `LABEL_VERSION` in any PR that changes PIMC or `evaluate_bid` (a CI grep or a hash of those modules). | 1–2 h |
| 12 | **Restore part fixed** (`feature/storage-integrity`). **Leftovers that are minor:** `restore` writes in place and sorts `.conflict-10` before `.conflict-2` (it only changes line order); `assemble` has no temp folder; the infoset and legal-move replay checks have no failing test. | low | low | As listed. | 1–3 h |

### Fixed later (gaps 4, 5, 9, 10, 11, and 12's assemble part)

| Gap | Now |
|---|---|
| 4. Statistical checks and drift | `cardsim data profile VERSION` and `profile.json` (written by `assemble`, recomputed and verified by `data check`): split shares, labels per deal, per group (`play`, `bid/<pass_mode>`) the value and `ev_lost` distributions, grade mix, `ev_lost` per policy and exhaustive share, and gate agreement and regret. Streamed, with histogram quantiles. `data check VERSION --against OTHER` fails beyond `TOLERANCES` (in `cardsim.data.profile` and [datasets.md](datasets.md#profile-and-drift)). |
| 5. `data push` without `data check` | `data push` checks the folder first and refuses on failure; `--skip-check` overrides. Either way `push.json` (checked or skipped, the check's summary, `git describe`) goes up with the version. |
| 9. Reproducibility details | The card's optional `provenance`: `git describe --dirty`, Python, numpy, pyarrow, numba and pydantic versions, the `uv.lock` hash and the label-code hashes, at assembly and per chunk (new chunks record it in `done.json`), plus the rows' distinct `git_sha`. Not on rows: it would change every table's schema for what the card already holds. |
| 10. Ungraded hands | Counted in `players.json` (`ungraded`, `ungraded_hands` with id and error), printed, and `players --fail-on-ungraded` exits 1. |
| 11. Raw source and label code | Human deal rows carry `raw_sha256` (the record as canonical JSON; an optional column, null in older files). `tests/test_label_code.py` fails CI when the PIMC, double-dummy, `evaluate_bid` or review modules change without a `LABEL_VERSION` bump. |
| 12 (assemble). No temp folder | `assemble` builds in `_work/<version>/_assembling/` and renames it into place; a crash leaves no version folder. A non-empty folder without `card.json` is refused. |

All of it works on chunks and `done.json` files from the older generator (v1, D2): a
test assembles a chunk in the old format beside a new one, checks it and pushes it.

### Fixed in this PR

| Gap | Was | Now |
|---|---|---|
| A. Two `generate` runs on one version | No lock. Both play the same chunks, and one `rmtree`s a chunk folder the other has just marked done, leaving a `done.json` beside missing tables. `assemble` during a run publishes a partial version. | `generate` and `assemble` take an exclusive `flock` on `_work/<version>/.lock` and fail at once if another process holds it. The lock is released if the process dies. |
| B. A torn `done.json` | Written in place. A crash mid-write left a chunk that `generate` skipped as done and `assemble` crashed on. | Written via temp+rename. An unreadable marker counts as not done, so the chunk replays, and `assemble` refuses with a clear message. |
| C. Overlapping chunks | A rerun with a different seed list but the same config cuts different chunks. `assemble` took them all, so deals appeared twice (only `data check` would notice). | `assemble` refuses chunks whose seed spans overlap. |

### Fixed since

| Gap | Was | Now |
|---|---|---|
| 2. Forget misses copies | `data redact`/`forget` read only hand logs; the volume's `coach_traces/` (names on) were left. Fly's volume snapshots were not mentioned. `redact` read a file and replaced it, so a hand appended in between was lost. | `redact` and `forget` drop the person's coach traces too (same `player` match; the dry run counts them), and `data redact` without paths covers `$CARDSIM_STATE_DIR`'s `hand_logs/` and `coach_traces/`. `HandLog.write`, `JsonlTracer.write` and the redact take a `flock` on the folder (`cardsim.locks.folder_lock`); the redact re-reads each file under it, so an append waits and is kept. Writers wait 1 s at most and then write anyway with a warning. `docs/deploy.md` covers the snapshots: 5 days by default, no command deletes one, so wait them out and give the person the date. Traces are not shipped, so the bucket needs nothing new. Tests: `tests/test_redact.py` (traces, a thread and a second process appending during redact, a held lock). |

The running v1/D2 jobs use their own worktrees' code and are unaffected. Their work
folders gain a `.lock` file only when the new code runs on them.

### Fixed later: storage integrity (`feature/storage-integrity`)

| Gap | Now |
|---|---|
| 6. Immutability | Sealed days, their `.conflict-<n>` copies and `push_folder` (`generated/`) write with `If-None-Match: *` (`put(..., if_none_match=True)`; `LocalStore` refuses the same way). A `412` raises `FileExistsError`, handled like "already there": the shipper decides again (identical: sealed; different: the next conflict copy), `push_folder` skips an identical object and refuses another. The bucket policy's `WriteOnceOnly` denies the `/cardsim/` IAM users any `PutObject` under `raw/hand_logs/*` and `generated/*` where `s3:if-none-match` is absent. Snapshots, `derived/`, `admin/` and the owner's `aws login` (so `forget`'s redaction) are not affected. Tested on moto (which honours `If-None-Match`, not bucket-policy conditions) and with a small evaluator of the statement that every shipper, `push` and `sync` write goes through. `--check` probes it with new keys. Applying it is the owner's step, after a deploy (`docs/deploy.md`). |
| 7. `derived/` reads | `pull_verified` (`data pull --prefix derived/...`) reads the manifest first, copies only the files it lists, checks each one's SHA-256 and, on a mismatch, starts again (3 tries, 5 s apart) before failing with the file named. The manifest is written last locally too. Chosen over run folders plus `latest.json`: a reader-only change, where run folders would keep a full copy per push (nothing can delete) and make `forget` search every run. |
| 8. Restore drill | `cardsim data restore-drill --against volume.sha256` restores to a temporary folder and compares each day with a `sha256sum` listing taken over `fly ssh` (or a copied folder): `match`, `behind` (the newest day only), `differs`, `missing`, `extra`; it exits 1 on a problem. Quarterly, in `docs/deploy.md`. Cross-region replication and a Glacier copy are written up there with costs, not built. |
| 12. `restore` | Writes each day via a temporary file and a rename; conflict copies merge in number order (`-2` before `-10`). The infoset and legal-move failing tests are left to the session that owns `check.py`. |

## Tests added (15)

- `test_generate.py`: a broken `done.json` is played again; markers written by the older generator (v1, the first D2 chunks) still count as done; overlapping chunks are
  refused; one writer per version.
- `test_storage.py`:
  - a store that recovers gets everything on the next pass;
  - a sealed day that doesn't read back is an error and retried;
  - each later change gets its own conflict copy, and restore merges them;
  - the IAM policies hold on a mocked account (moto with auth enforced: 4 allowed, 9
    denied, including `DeleteObject` with a version id for both keys).
- `test_data.py`: `data check` finds a repeated deal, a seed outside the card's ranges,
  rules differing from the card, a missing listed file, a missing manifest and an
  unreadable card (6 cases).
- `test_players.py`: a torn grade-cache file is regraded alone; a hand that fails to
  grade is left out, with only a log line to say so.

## What to do first

1. ~~Gap 1 (alerting). It is the only gap that can quietly lose data.~~ Done; the owner
   still has to make the monitor key and turn the workflow on (`docs/deploy.md`).
2. Gap 3 (measure at full scale), as soon as the v1 run ends, before `data push`. Then
   gap 5.
3. Gap 2 before anyone asks to be forgotten.
4. Gap 4 before D2 is compared with v1.
