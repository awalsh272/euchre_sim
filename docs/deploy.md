# Putting the web app online for friends

`cardsim play-web --public` (README, "Sharing it with friends") is the app with invite
links, one game per browser and capped coach spending. This page gets it onto the
internet on [Fly.io](https://fly.io) with the repository's `Dockerfile` and `fly.toml`.
It costs roughly $5–10 a month for the machine, plus the coach's model use (capped below).

## One-time setup (you)

1. **Coach key with a hard cap.** In the Anthropic Console, create a workspace for the app,
   set a monthly spend limit of **$10** on it, and create an API key in that workspace.
   Even a bug in the app cannot spend past that limit. The app's own daily budget
   ($0.30, at most about $9.30 a month) runs out first, so friends normally see "the
   coach is resting until tomorrow" rather than errors. If you raise the daily budget,
   raise the Console limit to at least 31 times it. To start without the
   coach, skip this and set `COACH_ENABLED=false` below.
2. **Fly account and CLI.** Sign up at fly.io (it needs a card), install `flyctl`
   (`brew install flyctl`) and run `fly auth login`.
3. **Create the app** from the repository root:

   ```bash
   fly launch --no-deploy --copy-config
   ```

   Pick your own app name (it becomes `https://<name>.fly.dev`) and a region near you;
   say no to databases. Then make the volume that keeps the coach's daily spending:

   ```bash
   fly volumes create cardsim_data --size 1
   ```

4. **Invites.** Make one per friend (use your app's address):

   ```bash
   uv run cardsim invite alice --url https://<name>.fly.dev
   ```

   It prints `alice=<token>` and her link. Collect the `name=token` entries.

5. **Secrets** (never in the repo or the image). `fly secrets import` reads
   `NAME=value` lines you paste (end with Ctrl-D), which keeps the key out of your shell
   history:

   ```bash
   fly secrets import
   ```

   ```text
   ANTHROPIC_API_KEY=sk-ant-...
   CARDSIM_INVITES=alice=<token>,bob=<token>
   ```

6. **Deploy** and check it:

   ```bash
   fly deploy --ha=false   # one machine: games live in its memory
   fly logs        # "warming up the solvers...", then the invite and coach summary
   ```

   Open `https://<name>.fly.dev`: without an invite you should see the invite-only page.
   Then send each friend their link.

## Day to day

- **Your own work is unaffected.** The site only changes when you run `fly deploy`. Deploy
  from `main` after a release; working on `develop` or feature branches touches nothing.
- **A deploy (or a restart) ends games in progress**, and the machine sleeps when nobody
  is playing, which also ends games. Coach spending and counts survive both.
- **Add or remove a friend:** change `CARDSIM_INVITES` with `fly secrets set` (this
  restarts the app). A removed or changed token stops working at once, cookie included.
- **Turn the coach off:** `fly secrets set COACH_ENABLED=false` (back on with `true`).
- **Change limits:** edit the start command in `fly.toml` (`[processes]`, or the
  `Dockerfile` `CMD`) with the `--coach-*` and `--max-*` options of `play-web`, then
  `fly deploy`. Defaults: $0.30 a day for the coach across everyone, 30 questions per friend
  per day and 4 a minute, 1000-character questions, 2000 output tokens per model call,
  the last 6 questions kept in the conversation, effort fixed at `low`.
- **Watch spending:** each coach answer logs one line (`fly logs`) with the friend, its
  cost and the day's total; the Console shows the workspace's spend.

## What the image contains

`pyproject.toml`, `uv.lock`, `README.md`, `src/` and `configs/` only (`.dockerignore`),
with dependencies pinned by `uv.lock`. It runs as an unprivileged user; the entrypoint
starts as root only to hand the `/data` volume to that user. The dashboard page is empty
because `results/` is not in the image.
