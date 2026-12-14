# Putting the web app online for friends

`cardsim play-web --public` (README, "Sharing it with friends") is the app with invite
links, one game per browser and capped coach spending. This page gets it onto the
internet on [Fly.io](https://fly.io) with the repository's `Dockerfile` and `fly.toml`.
Where this deployment currently stands is in [STATUS.md](STATUS.md) ("Sharing the web
app").

## How deployment is handled

- **Fly.io, one small machine** (`shared-cpu-1x`, 1 GB) in `iad`, app `cardsim-euchre`
  at `https://cardsim-euchre.fly.dev`. Exactly one machine, always: games live in its
  memory, so a second machine would split a friend's requests between two servers.
  Hence `fly deploy --ha=false`.
- **A 1 GB volume** (`cardsim_data`, mounted at `/data`) keeps the coach's daily
  spending and counts across restarts, and holds a copy of the study results in
  `/data/results` for the Dashboard page and the coach's study lookups (see
  "Study data" below).
- **Releases are what get deployed, automatically.** Work happens on `develop` and
  feature branches; a release (`release/x.y.z`, PR into `main`, tag `vx.y.z`) deploys
  when its tag is pushed: the `Deploy` GitHub Action (`.github/workflows/deploy.yml`)
  refuses commits not on `main`, reruns ruff and pytest, runs `flyctl deploy
  --remote-only --ha=false` from a clean checkout and checks `/healthz`. See
  "Automatic deploys" below. Pushes to `develop`, `main` or a feature branch deploy
  nothing; on PRs, CI only builds the image (job `docker`, which starts it and checks
  `/healthz`) and pushes nothing. By hand, `fly deploy` uploads the folder it runs in,
  uncommitted changes included, so never deploy by hand from a checkout with local edits.
- **Secrets live only in Fly** (`fly secrets`): `ANTHROPIC_API_KEY`, optionally
  `COACH_ENABLED`, and for the coach registry and traces `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (or the older `LANGFUSE_HOST`; plus `CARDSIM_TRACE_SALT` if the salt
  should not live in `/data/trace_salt`). Never in the repo, the image or a chat. The
  owner sets them.
- **Invites live on the volume**, in `/data/access/invites.txt`, and are edited on the
  machine with `cardsim invite` over `fly ssh console` (see "Day to day"). The server
  re-reads the file when it changes: a new link works as soon as it is printed and a
  revoke ends that friend's access at once, with no restart. Only Fly account holders
  can reach the machine's shell, so turn on two-factor sign-in for the Fly account. The
  folder is root's; the app can read the invites but not change them.
- **Spending has two caps.** The `euchre-sim` workspace in the Anthropic Console has a
  $10 monthly spend limit, which no bug can pass. The app's own coach budget, $0.30 a
  day (about $9.30 a month at most), runs out first so friends see "the coach is resting
  until tomorrow" instead of errors. If you raise the daily budget, raise the Console
  limit to at least 31 times it.
- **Cost:** while the machine runs, a few dollars a month at most; it is suspended when
  nobody is playing (`auto_stop_machines = 'suspend'`) and resumes on the next visit. A
  suspended machine (its disk and memory snapshot) and the volume cost cents a month. An
  app with no machines and no volume costs nothing.
- **Idle and resume:** suspend saves the machine's memory, so the next visit resumes in
  well under a second with games in progress intact. With `'stop'`, used until 2026-12-06, each
  visit after a quiet spell was a cold boot of a few seconds plus the solver warm-up,
  and games in memory were lost. The first start after a deploy is still a cold boot,
  and Fly falls back to a cold boot if a snapshot cannot be restored.

## First deployment

Run every `fly` command from a checkout of `main` that has `fly.toml` (for example the
`hosting` worktree, `.claude/worktrees/hosting`, switched to `main`), not from a
checkout of another branch.

1. **Coach key with a hard cap.** In the Anthropic Console, create a workspace for the
   app with a monthly spend limit of **$10**, and an API key in that workspace. To start
   without the coach, skip this and set `COACH_ENABLED=false` in step 5.
2. **Fly account and CLI.** Sign up at fly.io (it needs a card), install `flyctl`
   (`brew install flyctl`, or the installer, which puts it in `~/.fly/bin`) and run
   `fly auth login`.
3. **The app.** `fly.toml` already names `cardsim-euchre`, which exists. For a new app
   (another name or account), run `fly launch --no-deploy --copy-config`, pick the name
   (it becomes `https://<name>.fly.dev`) and region, decline the databases, and commit
   the `fly.toml` it writes.
4. **The volume.** Answer **y** to the warning about a single volume (one machine is the
   design):

   ```bash
   fly volumes create cardsim_data --size 1
   ```

5. **The API key.** Set it with `fly secrets import`, which reads the lines you paste
   (finish with Ctrl-D) and keeps the key out of your shell history:

   ```bash
   fly secrets import
   ```

   ```text
   ANTHROPIC_API_KEY=sk-ant-...
   ```

6. **Deploy** (the first deploy also builds the image for the first time) and check it:

   ```bash
   fly deploy --ha=false
   fly logs        # "warming up the solvers...", "0 invite(s)", then the coach summary
   ```

   Open `https://cardsim-euchre.fly.dev`: you should see the invite-only page. Then
   invite yourself (it prints your link; keep it private) and open it to check you get
   in:

   ```bash
   fly ssh console -C "cardsim invite me"
   ```

7. **Study data.** Copy the bid-study runs to the volume, as in "Study data" below.

## Automatic deploys

`.github/workflows/deploy.yml` deploys a release when its tag is pushed. It has two
jobs: `check` (refuses a commit that is not on `main`, then ruff and pytest, as in CI)
and `deploy` (needs `check`; `flyctl deploy --remote-only --ha=false`, building on
Fly's builder, then `curl --fail` on `/healthz` for about two minutes). Deploys never
overlap: a second one waits for the first.

### One-time setup (the owner)

Done 2026-12-05 (token `github-actions`, one year); redo steps 1-2 together to rotate
or replace it.

1. **A deploy token, straight into GitHub.** Create a token that can only deploy this
   app (not the whole account) and pipe it into the repository secret
   `FLY_API_TOKEN`, so it never shows on screen:

   ```bash
   fly tokens create deploy -a cardsim-euchre -x 8760h --name github-actions | gh secret set FLY_API_TOKEN
   ```

   `-x` is how long it lasts (8760h is one year). Never paste it in a chat or commit it.
2. **Check it:** `gh secret list` shows `FLY_API_TOKEN`.
3. **Optional: approve each deploy.** The `deploy` job runs in the GitHub environment
   `production` (created on the first run if it does not exist). To make each deploy
   wait for your click: Settings -> Environments -> `production` -> Required reviewers,
   add yourself, and under "Deployment branches and tags" allow only tags `v*`. To
   keep the token there instead of in the repository, add `FLY_API_TOKEN` as an
   environment secret and delete the repository one.

To revoke the token: `fly tokens list -a cardsim-euchre`, then
`fly tokens revoke <id>`, and set a new one as above.

### How a release now deploys

1. Merge the `release/x.y.z` PR into `main` as before.
2. Tag the merge commit on `main` and push the tag:

   ```bash
   git switch main && git pull
   git tag vx.y.z && git push origin vx.y.z
   ```

3. The Actions tab shows the `Deploy` run (approve it if you set up reviewers). A
   green run means the site answered `/healthz`; `fly logs` shows the start-up.
4. Merge `main` back into `develop` (a PR) as before.

**Redeploy or roll back:** Actions -> Deploy -> Run workflow, and pick the tag (an
older one, `v0.4.1` say, to roll back) under "Use workflow from". Picking `main`
deploys its tip. Anything not on `main` is refused.

### Deploying by hand (if the Action is broken)

From a clean checkout of `main` (or of the tag) with no local edits, signed in with
`fly auth login`:

```bash
git status                 # must say "nothing to commit, working tree clean"
fly deploy --ha=false
curl --fail https://cardsim-euchre.fly.dev/healthz
```

## Study data

The site reads study results from `/data/results` on the volume (`--results-dir` in the
`Dockerfile`'s `CMD`): the Dashboard page and the coach's `lookup_study_stats` use them.
They are not in the image or the repository (`results/` is gitignored), so copy them over
by hand after the first deploy and again after any new study. Only bid-study runs
(`manifest.json` + `records.csv`) are needed. From your main clone, which has `results/`:

```bash
COPYFILE_DISABLE=1 tar --no-xattrs -czf /tmp/results.tgz \
  results/pilot_2k_w200 results/ext_8k_w200 results/pilot_2k_w200_omni results/pilot_300_w200_nested
fly machine start -a cardsim-euchre                  # if it stopped while idle
fly ssh sftp put -a cardsim-euchre /tmp/results.tgz /data/results.tgz
fly ssh console -a cardsim-euchre -C "sh -c 'rm -rf /data/results && tar xzf /data/results.tgz -C /data && rm /data/results.tgz && chown -R 1000:1000 /data/results'"
```

The next visit to `/dashboard` builds the page (about 10 s at 1 CPU, longer on a shared
one) and saves it in `/data/results/.dashboard-cache/`, so later visits and restarts
serve it at once until the runs change. Without the copy, the site works and the
Dashboard page says there are no runs.

## Day to day

- **Ship a new version:** cut a release into `main` and push its `vx.y.z` tag; the
  `Deploy` Action does the rest ("Automatic deploys" above). Your own work on
  `develop` or feature branches never touches the site.
- **Undo a bad deploy:** Actions -> Deploy -> Run workflow on the previous release tag
  (`v0.3.0`, say). By hand: `git switch --detach v0.3.0` in a clean checkout and
  `fly deploy --ha=false`.
- **A deploy or restart ends games in progress**, and so does the machine stopping when
  nobody is playing. Coach spending and counts survive both.
- **Add, list or remove friends** (each takes effect at once, no restart; the machine
  starts for the command if it was stopped):

  ```bash
  fly ssh console -C "cardsim invite alice"           # prints her link to send her
  fly ssh console -C "cardsim invite --list"
  fly ssh console -C "cardsim invite --revoke alice"  # her link and sign-in stop working
  ```

  Running `cardsim invite alice` again prints her existing link. If the shell does not
  see the image's settings, give them in full: `/app/.venv/bin/cardsim invite alice
  --file /data/access/invites.txt --url https://cardsim-euchre.fly.dev`.
- **Turn the coach off:** `fly secrets set COACH_ENABLED=false` (back on with `true`).
- **Change or roll back the coach version** (with the `LANGFUSE_*` secrets set): move
  the Langfuse `production` label, from a laptop with the same keys:
  `uv run python scripts/coach_registry.py promote VERSION` (refused without a saved
  eval run showing no regression) or `... rollback`, or by hand in the Langfuse UI. The
  app picks it up within 5 minutes for new conversations, no redeploy. Only versions
  bundled in the deployed release can run; anything else falls back to the default,
  and `fly logs` says why ("coach: using the bundled ...").
- **Coach traces:** on. The `CMD` runs `--trace both`: one record per question in
  `/data/coach_traces/YYYY-MM-DD.jsonl` (90 days) and a trace in Langfuse (typed
  questions are `coach question` traces tagged `kind:question`; the write-up after
  Review game is a `coach review` trace tagged `kind:review`, `kind` in the JSONL;
  0.9.0's traces have no kind and are all `coach question`). The owner
  turned this on before the coach panel's logging notice (coach eval plan, PR 3) because
  the invites are family; add the notice before inviting anyone else. `fly.toml` sets
  `CARDSIM_TRACE_NAMES=1`, so traces and the Langfuse Users page show the invite name
  ("Dad") rather than a hashed id, and `LANGFUSE_TRACING_ENVIRONMENT=production`, so
  hosted traces sit apart from local ones (`development`) and eval uploads
  (`sdk-experiment`) in Langfuse's environment filter. Copy the files with
  `fly ssh sftp get` (read-only); `--trace off` in the `CMD` turns it off.
- **Test player:** `overlord_claudius` is Claude's own invite, for smoke tests after a
  release (owner's decision, 2026-12-11). Its hands are real `production` records under
  that name; leave them out of family stats. Review game also asks the coach for a
  write-up automatically: from schema 2 on it is logged in `coach_reviews`, apart from
  typed questions in `coach` (in 0.9.0's schema 1 records a coach event right after a
  review is that write-up; `help_events` splits them).
- **Hand log:** on. The `CMD` runs `--hand-log`: one JSON line per match hand played
  (practice deals are not logged), in `/data/hand_logs/YYYY-MM-DD.jsonl` beside the
  coach traces, kept indefinitely (a few kB a hand). It holds the deal, every move
  (including ones undone), hints, reviews, typed coach questions, the coach's review
  write-ups, and the player's invite
  name (`CARDSIM_TRACE_NAMES=1`, as for the traces). Records carry
  `environment: production` (`LANGFUSE_TRACING_ENVIRONMENT` in `fly.toml`); local play
  logs too, as `development`, under `.cardsim-state/hand_logs/`. Nothing is graded on
  the server; grading and the player stats run locally on a copy. Fetch a copy (read-only;
  the machine starts for it if it was suspended):

  ```bash
  mkdir -p hand_logs && fly ssh console -a cardsim-euchre -C "ls /data/hand_logs"
  fly ssh sftp get -a cardsim-euchre /data/hand_logs/2026-12-10.jsonl hand_logs/2026-12-10.jsonl
  ```

  or every file at once (the archive goes to the machine's `/tmp`, not the volume):

  ```bash
  fly ssh console -a cardsim-euchre -C "tar czf /tmp/hand_logs.tgz -C /data hand_logs"
  fly ssh sftp get -a cardsim-euchre /tmp/hand_logs.tgz hand_logs.tgz && tar xzf hand_logs.tgz
  ```

  Then build the player stats locally: `uv run --extra data cardsim players hand_logs --workers 4`
  and open `results/players/players.html` (or **Players** in a local `play-web`); see
  README, "Player stats". The hosted app does not show that page (it names players)
  unless the `CMD` adds `--players-public` and the stats are copied to
  `/data/results/players`.
  The files rotate at midnight UTC; a hand is written when it ends, and an unfinished
  one when its session expires (2 idle hours), a new hand is dealt over it, or the
  server stops. A deploy that kills the server mid-hand can lose that hand. Remove
  `--hand-log` from the `CMD` to turn it off.
- **Change limits:** edit the `CMD` in the `Dockerfile`, adding `play-web` options such
  as `--coach-daily-budget`, `--coach-per-friend` or `--max-hint-samples`, then release
  and deploy. Defaults: $0.30 a day for the coach across everyone, 30 questions per
  friend per day and 4 a minute, 1000-character questions, 2000 output tokens per model
  call, the last 6 questions kept in the conversation, effort fixed at `low`.
- **Watch spending:** each coach answer logs one line (`fly logs`) with the friend, its
  cost and the day's total; the Console shows the workspace's spend.
- **Check what exists (and could bill):** `fly status`, `fly machines list` and
  `fly volumes list`.

## Hand-log backups (object storage)

The hand logs live on one volume. With shipping on, the server keeps a second copy in a
private AWS S3 bucket (us-east-1, next to Fly's `iad`), and `cardsim data pull` keeps a
third on the laptop. The game stays on Fly; only the data goes to AWS (Tigris, Fly's own
storage, needs Fly's paid plan). It costs cents a month at this size. Code: `cardsim.storage`, `cardsim.web.log_shipper`; needs the `storage`
extra (boto3, in the image).

- **What is uploaded:** each closed day once, gzip'd, to
  `raw/hand_logs/env=production/<yyyy>/<day>.jsonl.gz` (checked by reading it back; never
  overwritten, which the bucket enforces too: a day that changed after sealing goes
  beside it as `.conflict-<n>`), and
  today's file to `raw/hand_logs_today/env=production/<day>.jsonl`, after a hand ends
  if the last upload is 15 minutes old or more (wall-clock time, so the first hand after
  an idle spell always uploads), and at every shutdown (`fly logs`: `log shipper:
  snapshot ...`). The machine suspends when idle, so a closed day is sealed the next time
  the server starts or a hand ends. At most about 15 minutes of play exist only on the
  volume.
- **It cannot hurt the game:** uploads run in one background thread; a down or hanging
  bucket is logged at `ERROR` (`log shipper: ... failed` in `fly logs`) and retried at
  the next hand, and shutdown waits at most 10 s for it. Local files are never changed
  or deleted.
- **It tells on itself:** after every pass the shipper overwrites a heartbeat,
  `raw/_status/env=production.json` (last success, last error and its message, error
  count, last sealed day, newest local hand). `https://cardsim-euchre.fly.dev/healthz?deep=1`
  shows the same from inside the app (without the error message; HTTP 503 when
  shipping is in error or disabled). Plain `/healthz`, Fly's health check, is
  unchanged. A daily GitHub Action reads the heartbeat and fails, so GitHub emails you,
  when backups stop: see [Backup alert](#backup-alert).

### Turning it on (the owner, once)

1. **An AWS account** (aws.amazon.com; turn on MFA for the root user), and the AWS CLI on
   the laptop. Sign in from a terminal; this opens the browser and leaves short-lived
   credentials, so no admin key is ever stored:

   ```bash
   brew install awscli
   aws login
   ```

2. **The bucket and its two users**, from a checkout with `fly` logged in and **without**
   `.env` sourced (its laptop key would win over the `aws login` session):

   ```bash
   uv run --extra storage --with "botocore[crt]" python scripts/aws_storage.py \
       --bucket cardsim-euchre-data \
       --fly-app cardsim-euchre --env-file .env --check
   ```

   It creates (or updates; it is idempotent) the bucket: private, TLS only, write-once
   under `raw/hand_logs/` and `generated/` (see "What the bucket enforces" below),
   encrypted, versioned (an overwrite keeps the old version), with a lifecycle (today's snapshots
   expire after 30 days). And two IAM users with one inline policy each, neither able to
   delete:

   | User | Can | Key goes to |
   |---|---|---|
   | `cardsim-shipper` | list; read and write `raw/` only | the app's Fly secrets, staged (live at the next deploy, nothing restarts now) |
   | `cardsim-laptop` | read everything, old versions too; write `derived/`, `generated/` and the `env=development` hand logs (and their heartbeat) in `raw/` (never `env=production`) | `.env` (gitignored, mode 600) |
   | `cardsim-monitor` | list `raw/`; read `raw/_status/` only (no hand log, no write) | the repository's Actions secrets, with `--github-repo` (see [Backup alert](#backup-alert)) |

   The variables are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`,
   `BUCKET_NAME`. Secrets are never printed. `--check` tries each new key against what it
   should and should not do. `--rotate` replaces the keys; `--dry-run` prints the
   policies. Deleting (`cardsim data forget`, later) runs under your own `aws login`.
   (`botocore[crt]` lets boto3 use `aws login`'s credentials. If `aws login` sends the
   browser to a "projects" page instead of the approval page, `aws login --remote` and
   pasting the code works.) **Done 2026-12-13:** the bucket `cardsim-euchre-data` and both
   users exist, `--check` passed, and the app's key is staged on Fly.
3. **Shipping is on** in `fly.toml` (`CARDSIM_SHIP_LOGS = '1'` under `[env]`) from the
   release that brought it. Without the secrets the server prints
   `ship logs: off -- BACKUPS DISABLED (...)`, logs it at `ERROR`, reports
   `"state": "disabled"` on `/healthz?deep=1`, and plays on. After the deploy, `fly logs` shows
   `ship logs: /data/hand_logs -> S3Store(...)` at start and `log shipper: sealed ...` for
   each closed day.
4. **The laptop's copy**, now and then:

   ```bash
   uv sync --extra storage
   set -a; source .env; set +a
   uv run cardsim data pull --to data/mirror
   ```

### Backup alert

`.github/workflows/backup-alert.yml` runs `cardsim data status` once a day (13:17 UTC)
and can be run by hand (Actions tab, "Backup alert", "Run workflow"). The command reads
the heartbeat with a read-only key and exits 1, which fails the run and makes GitHub
email you, when:

- there is no heartbeat (shipping never ran with this version, or cannot write);
- the heartbeat's last error is newer than its last success (sealing or the snapshot is
  failing now; the message is in the output);
- a hand written on the server had not shipped by the last success;
- the newest hand log in the bucket is newer than the heartbeat (heartbeats are not
  being written);
- with `CARDSIM_APP_URL` set, the app says shipping is off, disabled or in error, or
  its last hand is newer than the heartbeat's last success. This is the check that
  catches a server running with no store at all, since such a server writes nothing to
  the bucket. It wakes the suspended machine once a day (seconds of compute).

A quiet spell with no play is not an alert: a healthy shipper only passes when hands are
written. Why it matters: `raw/hand_logs_today/` expires after 30 days, so sealing that
fails unnoticed for a month loses the only off-volume copy of those days.

Run the same check from the laptop (the laptop key can do it too):

```bash
set -a; source .env; set +a
uv run --extra storage cardsim data status --url https://cardsim-euchre.fly.dev
```

**Setting it up (the owner, once, after the release with the heartbeat is deployed):**

1. Re-run the setup script (signed in with `aws login`, `.env` not sourced, `gh` logged
   in). It is idempotent: it adds the `cardsim-monitor` user, gives the laptop key the
   development heartbeat, adds a lifecycle rule that expires the heartbeat's old
   versions after 7 days, and stores the monitor key as the repository's Actions
   secrets `CARDSIM_MONITOR_AWS_ACCESS_KEY_ID` and
   `CARDSIM_MONITOR_AWS_SECRET_ACCESS_KEY`, plus the variable `CARDSIM_BUCKET`. The other
   keys are left alone (they exist; no `--rotate`):

   ```bash
   uv run --extra storage --with "botocore[crt]" python scripts/aws_storage.py \
       --bucket cardsim-euchre-data --github-repo awalsh272/euchre_sim --check
   ```

   By hand instead: create the IAM user `cardsim-monitor` with the inline policy that
   `--dry-run` prints, make an access key, and add the two secrets and the variable
   under Settings -> Secrets and variables -> Actions.
2. Add the repository variables `CARDSIM_APP_URL` = `https://cardsim-euchre.fly.dev`
   (optional, recommended) and `CARDSIM_BACKUP_ALERT` = `on` (turns the daily run on;
   until then only "Run workflow" runs it):

   ```bash
   gh variable set CARDSIM_APP_URL --body https://cardsim-euchre.fly.dev
   gh variable set CARDSIM_BACKUP_ALERT --body on
   ```

3. Run it once by hand and check it is green. Make sure GitHub emails you about failed
   runs: Settings (your account) -> Notifications -> Actions.

GitHub turns scheduled workflows off after 60 days without a commit to the repository
(it emails first); re-enable it on the Actions tab.

**When it fires:** read the run's output (it lists each problem), then `fly logs` for
`log shipper:` lines at `ERROR`, and `/healthz?deep=1`. Common causes: the Fly secrets
missing or the key rotated (`BACKUPS DISABLED` at start), a bucket policy change
(`AccessDenied`), or AWS down (it retries at the next hand; the alert clears by itself
after a pass succeeds).

### Restoring

`cardsim data restore` rebuilds a hand-log folder (`YYYY-MM-DD.jsonl`) from the bucket
or the laptop mirror: each sealed day comes back byte for byte, plus any lines only a
conflict copy or today's snapshot holds.

```bash
uv run cardsim data restore --from data/mirror --to restored/hand_logs     # or --from s3://cardsim-euchre-data
uv run cardsim data restore --from data/mirror --to restored/hand_logs --day 2026-12-12
```

To put a lost volume back, restore to a folder, then copy it to the new volume's
`/data/hand_logs` with `fly ssh sftp shell` (`put`).

`restore` writes each day to a temporary file and renames it, so an interrupted restore
never leaves a half-written day; conflict copies merge in number order (`-2` before
`-10`).

### Restore drill (quarterly)

Once a quarter (January, April, July, October), and after any change to the storage
code, prove the backup restores: `cardsim data restore-drill` restores every day from
the bucket to a temporary folder and compares each day's SHA-256 with the volume's. The
volume's hashes come over `fly ssh`, so no player data has to leave the machine for the
check:

```bash
fly machine start -a cardsim-euchre                  # if it is suspended
fly ssh console -a cardsim-euchre -C "sh -c 'sha256sum /data/hand_logs/*.jsonl'" > volume.sha256
set -a; source .env; set +a
uv run --extra storage cardsim data restore-drill --from s3://cardsim-euchre-data --against volume.sha256
rm volume.sha256
```

It prints `restore drill (production): N of N day(s) match` and exits 0, or lists each
day that is not as it should be and exits 1:

| Status | Meaning |
|---|---|
| `match` | Restored byte for byte. |
| `behind` | The newest day only: today's snapshot lags the volume by up to 15 minutes. Expected. |
| `differs` | The backup's copy of a closed day is not the volume's. Look at that day's conflict copies and `fly logs` for `log shipper:` warnings. |
| `missing` | A day on the volume was never sealed: the shipper is not running, or failing. |
| `extra` | A day in the backup is not on the volume (the volume was replaced, or a file was removed by hand). |

`--against` also takes a folder copied from the volume (as in "Hand log" above), and
`--from` a pulled mirror (`data/mirror`) to check the laptop's copy too. `-v` lists the
matching days. To also check the stats rebuild the same, build them from a `data
restore` folder and from the volume copy and compare (`cardsim players ... --no-grade
--json`, dropping the `generated` field).

Write the date and the result in `docs/STATUS.md` (under the backups line) each time.
First full run with this command: not yet (the manual drill ran 2026-12-13).

### What the bucket enforces (write once)

Sealed days (and their `.conflict-<n>` copies) under `raw/hand_logs/` and released
dataset versions under `generated/` are written with S3 conditional writes
(`If-None-Match: *`): the bucket refuses to replace an object that exists (`412`), which
the code treats as "already there" (identical: done; different: the shipper writes the
next conflict copy, `data push` stops). The bucket policy's `WriteOnceOnly` statement
denies the two keys any `PutObject` there **without** that header, so not even a bug can
overwrite one. Today's snapshots (`raw/hand_logs_today/`), `derived/` (rebuilt in
place) and `admin/` are not affected, and neither is your own `aws login` session, so
`cardsim data forget` can still replace a day with its redacted copy.

**Applying it (the owner, once; not done yet).** The order matters: the deployed app
must already send the header, or its sealing is denied (logged and retried, never lost,
but noisy).

1. Deploy a release with this code (the next release after it lands in `main`), and
   wait for `log shipper: sealed ...` or a quiet `fly logs`.
2. Check what will be applied, then apply it (idempotent; makes no new keys without
   `--rotate`):

   ```bash
   aws login
   uv run --extra storage --with "botocore[crt]" python scripts/aws_storage.py --bucket cardsim-euchre-data --dry-run
   uv run --extra storage --with "botocore[crt]" python scripts/aws_storage.py --bucket cardsim-euchre-data
   ```

3. Prove it with the laptop key (one probe object; delete it after under `aws login`):

   ```bash
   set -a; source .env; set +a
   echo probe > /tmp/probe
   aws s3api put-object --bucket cardsim-euchre-data --key generated/_probe/x --body /tmp/probe --if-none-match '*'   # allowed
   aws s3api put-object --bucket cardsim-euchre-data --key generated/_probe/x --body /tmp/probe                       # AccessDenied
   ```

   `--check` runs the same probes for both keys whenever `--rotate` makes new ones.

Run `data push` and `ship-dev` only from code that has this change (not from an older
worktree), or the policy refuses their writes.

### Reading `derived/` safely

`sync_folder` replaces `derived/` files one by one and writes `MANIFEST.sha256` last, so
a reader during a push could see a new file beside the old manifest. Read it with

```bash
uv run --extra storage cardsim data pull --prefix derived/human --to data/mirror
```

which reads the manifest first, copies only the files it lists, checks each against it,
and, on a mismatch (a push in progress), starts again after 5 s, three times, before
failing with the file named. Files land through a temporary name, and the manifest is
written last, so a local copy with a manifest is complete.

Why this and not versioned run folders (`derived/human/run=<ts>/` plus a `latest.json`):
the manifest is already written last, so checking it is a reader-only change; run
folders would keep a full copy per push (no key can delete the old ones), and `forget`
would have to find a person's rows in every run.

### A second region (optional; not built)

Everything is in one bucket, one region (us-east-1) and one account. Versioning and
the no-delete keys cover mistakes and a leaked key; they do not cover losing the
account or the region. Two ways to add a copy, should the data come to matter more:

- **Cross-region replication** of `raw/hand_logs/` and `generated/` to a versioned
  bucket in us-west-2 (S3 Replication, a role it assumes, and the destination's own
  write-once policy). At list prices, a few GB costs about $0.02/GB a month to store
  plus $0.02/GB once to transfer: under $0.25 a month for 5 GB of datasets, and under a
  cent for the hand logs alone (kilobytes a day). Adds about 2 h (setup in
  `aws_storage.py`, a `--check` probe, docs).
- **A monthly Glacier Deep Archive copy** of `raw/` only (an `aws s3 sync` to a second
  bucket by a scheduled GitHub Action with its own write-only key): about $0.001/GB a
  month, so effectively free, with a 12-hour restore and a 180-day minimum.

A second **account** guards against losing the account itself (billing, a compromised
root user); replication can target a bucket there.

### Local development logs

Hands played in the local app (`play-web`, records `environment: development`, in
`.cardsim-state/hand_logs/` or `$CARDSIM_STATE_DIR/hand_logs/`) are not shipped unless
you ask. `cardsim data ship-dev` uploads them once, the way the server ships its own:
closed days sealed to `raw/hand_logs/env=development/<yyyy>/<day>.jsonl.gz`, today's
file to `raw/hand_logs_today/env=development/<day>.jsonl` (run it again later to seal
it). With the laptop key from `.env`:

```bash
set -a; source .env; set +a
uv run --extra storage cardsim data ship-dev --dry-run    # what would go up
uv run --extra storage cardsim data ship-dev
uv run --extra storage cardsim data restore --from s3://cardsim-euchre-data --to restored/dev --env development
```

Production and development never mix, three ways over:

- **The keys:** the laptop key can write only the two `env=development/` prefixes of
  `raw/` (and `derived/`, `generated/`); only the app's key can write
  `env=production/`. (This needs `scripts/aws_storage.py` re-run once, as in step 2
  above, to update the laptop user's policy; no new key is made.)
- **The records:** `ship-dev` refuses to upload anything if any line of any file in
  the folder is not `environment: development` (a fetched production copy, an older
  record without the field), and says which files.
- **The server:** `play-web --ship-logs` works locally too (with `.env` loaded, its
  logs go under `env=development`, file by file only if every record is development),
  but it ships `production` logs only on Fly (`FLY_APP_NAME` set): a local server with
  `LANGFUSE_TRACING_ENVIRONMENT=production` prints `ship logs: off (...)`.

`cardsim data forget` covers development logs as it does production ones (it reads all
of `raw/`), and its default local copies include the local app's hand logs, so a later
`ship-dev` neither makes a conflict copy nor puts the person's lines back.

## Deleting one person's data

When someone asks to be forgotten, their hands (hand-log lines whose `player` is their
name, any case) are in the volume, the bucket's `raw/` (with old versions), `derived/`
and local copies; their coach questions are in the volume's `/data/coach_traces/`
(also by `player`, since `CARDSIM_TRACE_NAMES=1`) and in Langfuse; and Fly's own daily
snapshots of the volume hold both for a few days. Order matters: the invite first, so
they play no more hands meanwhile, then the volume, or the shipper puts today's lines
back in the next snapshot.

0. **Revoke their invite:** `fly ssh console -C "cardsim invite --revoke NAME"`.

1. **The volume**: a dry run, then apply. Needs a release after 0.10.1 (0.10.1's
   `data redact` takes only paths and skips coach traces). Without paths it covers `$CARDSIM_STATE_DIR` (`/data`): `hand_logs/` and
   `coach_traces/`. It drops only their lines and keeps the files' owner, so the app
   keeps appending. Each file is rewritten under a `flock` on its folder
   (`.append.lock`), which the app takes for each append too, so a hand finished during
   the redact is kept, not lost. The app waits at most a second for it and then writes
   anyway with a `writing anyway` warning in `fly logs`; if you see one, run the redact
   again.

   ```bash
   fly ssh console -C "cardsim data redact --player NAME"
   fly ssh console -C "cardsim data redact --player NAME --apply"
   ```

   Only lines with their invite name are found. A hand or trace written while names
   were off (before `CARDSIM_TRACE_NAMES=1`) has a salted hash instead and is not.

2. **The bucket and the laptop**, from the main checkout, signed in with `aws login`
   (the laptop key cannot delete; do not load `.env`). `CARDSIM_FORGET_SALT` is a secret
   of the owner's (keep it in a password manager): the log keeps only a salted hash of
   the name.

   ```bash
   uv run --extra storage --with "botocore[crt]" cardsim data forget NAME \
       --from s3://cardsim-euchre-data --local results/players --local data/mirror
   CARDSIM_FORGET_SALT=... uv run --extra storage --with "botocore[crt]" cardsim data forget NAME \
       --from s3://cardsim-euchre-data --local results/players --local data/mirror --apply
   ```

   This rewrites the sealed days and snapshots without their lines (a sealed day's
   `raw_sha256` then matches the redacted volume file), deletes every version that held
   them, deletes their `derived/human/` rows and every version of `derived/players/`,
   redacts or deletes the local copies (without `--local`: `data/mirror`,
   `results/players` and the local app's hand logs, where they exist), and appends `{name_sha256, date, counts}` to
   `admin/deletions.jsonl`. `generated/` never holds human rows.

3. **The rest:** rebuild and push the stats without them
   (`uv run --extra data --extra storage cardsim players LOGS --push` with `.env`
   loaded), and delete their user in Langfuse if the coach traced them.

4. **Fly's volume snapshots: wait them out.** Fly snapshots every volume daily and keeps
   each snapshot for a set number of days: 5 by default, settable from 1 to 60
   ([Fly docs](https://docs.fly.io/volumes/snapshots), checked 2026-12-14). Our volume
   was created with the default (`fly volumes create cardsim_data --size 1`, and no
   `snapshot_retention` in `fly.toml`), so 5 days. The snapshots taken before step 1
   still hold their lines, and they can't be redacted:

   - no command deletes one snapshot (flyctl 0.5.27 has `fly volumes snapshots list`
     and `create` only, and the docs name no API or support route for it);
   - `fly volumes update <id> --snapshot-retention 1` applies to *new* snapshots only
     ("it won't affect existing snapshots");
   - `--scheduled-snapshots=false` stops new ones but removes none;
   - destroying the volume loses everyone's data, and its snapshots stay restorable
     for the retention anyway.

   So check the dates (read-only), and wait:

   ```bash
   fly volumes list                         # the volume id (vol_...)
   fly volumes snapshots list <volume id>   # each snapshot's creation time
   ```

   The last snapshot holding their data is the newest one taken before step 1. It
   expires 5 days after its creation time: run `snapshots list` again after that date
   to confirm it has gone. Nothing restores from a snapshot unless the owner runs
   `fly volumes create --snapshot-id`, which you must not do for such a snapshot
   meanwhile.

   **What to tell them**, once steps 0 to 3 are done: "Your games and coach questions
   are deleted from the app, our storage and our analysis. Our host keeps rolling
   backups of the server's disk for 5 days, which nobody reads. The last one that
   includes your data expires on DATE, after which nothing of yours is left." DATE is
   that snapshot's creation time plus 5 days. Mention Langfuse if the coach traced
   them and you deleted their user there.

## Pausing so nothing bills

Delete the machine and the volume; the app itself (and its name) costs nothing:

```bash
fly machines list          # note the machine id
fly machines destroy <id> --force
fly volumes list           # note the volume id
fly volumes destroy <id> --yes
```

The volume holds the coach's counts for the current day, the invites and the copy of
the study results. To resume, recreate the volume (step 4), deploy (step 6), invite
everyone again (they get new links) and copy the study data again (step 7); the
secrets stay set. To stop the coach spending without taking the game down, use
`COACH_ENABLED=false` instead.

## What the image contains

`pyproject.toml`, `uv.lock`, `README.md`, `src/` and `configs/` only (`.dockerignore`),
with dependencies pinned by `uv.lock`. It runs as an unprivileged user; the entrypoint
starts as root only to hand the `/data` volume to that user. Study results are not in
the image; they go on the volume ("Study data" above).
