# cardsim

A general card-game simulator and solver. The first game is **two-handed euchre**;
**four-handed partnership euchre** is being added (rules, solver, bots and the web game
with hints, reviews and the coach so far; see [docs/four_handed_plan.md](docs/four_handed_plan.md)). The analysis engine answers
questions like:

- Should the non-dealer call trump or pass? Which suit?
- When the dealer is stuck, which suit should they call?
- Which card should a player play?
- For each choice: expected points, P(make), P(march = all 12 tricks), P(euchred).

Results are structured (JSON and CSV with a documented schema, see
[docs/results_schema.md](docs/results_schema.md)) and reproducible (seed + config + git
SHA), so an agent can query them. See [AGENTS.md](AGENTS.md) for the code map and a
"how to answer questions" guide.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync                                    # install
uv run pytest                              # tests
uv run cardsim simulate --n 1000           # heuristic vs heuristic
uv run cardsim analyze-deal --seed 7       # value every bid for one random deal
uv run cardsim analyze-deal --hand "JH JD AH 9C" --up "KH TS QD 9S" --opp-up "AS KC 9H TD"
uv run cardsim study --n 2000 --samples 200 --run-id pilot   # batch study -> results/pilot/
uv run cardsim summarize pilot
uv run cardsim list-runs
uv run cardsim dashboard                   # rebuild results/dashboard.html from every finished study
```

Rerun `cardsim dashboard` after each `cardsim study`: it rebuilds a self-contained HTML
dashboard (no server needed) of every finished run in `results/`. Runs with the same
settings and non-overlapping deals are also shown pooled (e.g. `pilot_2k_w200+ext_8k_w200`),
and runs of 1,000+ deals get **player guides**: the call/pass point count with its gain at
each total, the trump x bower chart, cautious/aggressive thresholds and the suit-choice
weights, all fitted on that run and scored out of fold. The same dashboard is a
page of the web app (`cardsim play-web`, below), which rebuilds it when a run finishes.

### Advice for a real hand

Track a hand from your seat in a JSON file, then ask for advice at any of your turns:

```bash
uv run cardsim table new --seat 1 --dealer 0 --hand "JH JD AH 9C" --up "KH TS QD 9S" --opp-up "AS KC 9H TD"
uv run cardsim advise                      # bid: EV and odds for each suit and pass
uv run cardsim table bid pass              # record bids and plays as they happen
uv run cardsim table bid hearts
uv run cardsim advise                      # play: EV and odds for each legal card
uv run cardsim table play KH
uv run cardsim table play 9H               # the opponent's card
uv run cardsim table reveal QH --seat 1 --stack 0   # a face-down card turned up
uv run cardsim table show
```

Stacks are numbered 0–3 in the order you gave the face-up cards. Cards you cannot see
are kept as placeholders consistent with everything recorded so far, and the analysis
resamples them, so the advice depends only on what you could know.

### LLM coach

`cardsim assistant` puts a cheap chat model in front of the same tracker and analysis.
Tell it what happened and ask what to do in plain language. It records the events,
runs the analysis and explains the result. Every number comes from the tools.

```bash
uv sync --extra agent                      # anthropic + openai SDKs (optional)
ant auth login                             # or: export ANTHROPIC_API_KEY=...
uv run cardsim assistant                   # Claude Haiku 5.5 (default), chat in the terminal
uv run cardsim assistant --ask "I'm seat 1, dealer is 0. Hand JH JD AH 9C, my up KH TS QD 9S, theirs AS KC 9H TD. Call or pass?"
uv run cardsim assistant --backend openai --model llama3.1                 # free, local Ollama
uv run cardsim assistant --backend openai --base-url https://openrouter.ai/api/v1 --model <model>   # with OPENAI_API_KEY
```

In the chat, `/table` shows the hand, `/clear` (or `/reset`) clears the conversation
and `/quit` exits. The hand lives in `table.json`, the same file `cardsim table` and `cardsim advise`
use, so you can switch between them. The tools are listed in
[AGENTS.md](AGENTS.md). Haiku 5.5 at low effort costs a fraction of a cent per question;
`--effort medium|high|max` makes it think harder (slower, dearer), and the web app's coach
panel has the same setting.
Smaller local models work, but they handle multi-step tool calls less reliably.

The coach is versioned (`--coach VERSION`; see [docs/coach_eval_plan.md](docs/coach_eval_plan.md)).
`--trace jsonl|langfuse|both` records every question (tools, tokens, cost, the reply)
to daily JSONL files under `.cardsim-state/coach_traces/` and/or Langfuse
(`uv sync --extra trace` and the `LANGFUSE_*` variables; local traces go to the
Langfuse environment `development` unless `LANGFUSE_TRACING_ENVIRONMENT` says otherwise,
and `CARDSIM_TRACE_NAMES=1` records invite names instead of hashed ids); `play-web` takes the same
options and, with the Langfuse keys set, serves the version labelled `production`.

### The web app: play, practise deals, dashboard

```bash
uv run cardsim play-web                    # http://127.0.0.1:8765, coach on Claude Haiku
uv run cardsim play-web --backend none     # no coach (no key needed)
uv run cardsim play-web --backend openai --model llama3.1   # coach on a local Ollama model
```

One local app with four pages:

- **Play:** a match to 10 against a bot. The default opponent (`--bot pimc`) picks each card by
  sampling the cards it cannot see and solving each sample, so it never peeks; the
  **Opponent** menu (or `--bot heuristic`) switches to the fast rule-based bot. Both bid
  with the heuristic: call the strongest visible suit at a point count of 11 or more.
  **Hint** runs the same analysis as `cardsim advise` on your view of the table and highlights the best move. The **Coach**
  panel chats with the assistant, which reads the live hand and can run the analysis and
  look up study results; it cannot see hidden cards or change the game. **Clear** (or
  typing `/clear`) starts a fresh conversation about the same hand. **Undo** (or
  ⌘/Ctrl+Z) takes back your last move and the bot's replies; click any of your moves in
  the **Log** to go back to just before it, then ask for a hint or try another line.
  Undo works until the next hand is dealt, so a finished hand's points come off the
  score; the bot plays deterministically, so replaying the same moves gives the same hand.
  **Review game**, next to **Next hand** once a hand ends, grades every bid and card you
  chose (best, close to best, inaccuracy, mistake, blunder, forced) on what you could
  see at the time, charts your chance of winning the hand after every move, and asks the
  coach for an assessment: overall, best and worst moves, the turning point and advice.
- **Four-handed euchre:** the menu in the top-left corner (where the title was) switches
  the Play page between two-handed and four-handed euchre, or start on it with
  `--variant four_handed`. Each variant keeps its own match, so switching back resumes
  the hand you left. Four-handed, you sit South with a bot partner (North) against bots
  West and East (**Bots** menu: PIMC bots, which bid with the trained CFR bidder, or
  heuristic bots, which bid by point count; `--bidder heuristic` gives the PIMC bots,
  the hint and the coach point-count bidding again).
  You bid **Order up** (or **Pick it up** as dealer), **Order up alone**, a suit, a suit
  alone, or **Pass**; as dealer you click the card to discard. **Hint**, **Undo**,
  **Review game** and practice deals work as in two-handed, from your seat, valued for
  your side. The coach (`4h-1.1.0`) answers in the chat box as in two-handed.
- **Set up a deal:** click cards into your hand, your face-up cards, the bot's face-up
  cards and (optionally) the bot's hand, and pick the dealer. Anything left empty, and every
  face-down card, is dealt at random. The practice hand is played on the Play page with
  the hint and coach; it is not scored. **Same setup again** redeals it with new random
  cards, and **Back to the match** resumes the match hand you left. Four-handed, the rows
  are your 5 cards, the upcard and (optionally) each other seat's hand.
- **Dashboard:** the study dashboard for `results/`.
- **FAQ:** the rules, how to use the app, what the Hint and coach figures mean (whose
  P(make) the Pass row shows, why a pass can be worth more than an 88% call), and the
  method and its limits, in plain words, for both games: a switch at the top shows the
  two-handed or four-handed answers (or both), opening on the game you are playing.
  The Hint panel links to it.

The server runs locally, and any model key stays in the server process.

#### Hand log

`play-web` (on by default, locally and in the hosted image; `--no-hand-log` turns it
off) appends one JSON line per match hand to `<state-dir>/hand_logs/YYYY-MM-DD.jsonl` (`--hand-log-dir` to
change it): the human's tracked view (what the review grades), the true deal and every
action, each move the player chose with its time (including moves later undone, and
the line each undo discarded), when they opened a hint or the review (`hints`,
`reviews`), asked the coach a question (`coach`: typed questions only) or got the
coach's write-up that Review game asks for automatically (`coach_reviews`), the
bots and bidder, scores before and after, the cardsim version and git commit, the
`environment` (`$LANGFUSE_TRACING_ENVIRONMENT`, else `development`; the hosted app sets
`production`), and the player (the invite name with `CARDSIM_TRACE_NAMES=1`, else a salted hash, as for coach
traces). Practice deals are not logged; a hand left unfinished is logged as
`abandoned`. Nothing is graded while people play. Record `schema` 2 split the coach
write-ups out of `coach`; schema 1 records (0.9.0) logged both there, and
`help_events(record)` reads either, telling write-ups apart in old records by timing.
Offline:

```python
from cardsim.analysis.hand_logs import lines, load_hands, rebuild, review_record

hands = load_hands("hand_logs/")  # the last record of each hand
replay = rebuild(hands[0])  # the tracker and the true game, checked
review = review_record(hands[0])  # the same grades as the Review game button
first = review_record(hands[0], events=lines(hands[0])[0]["events"])  # a line undone
```

#### Player stats

`cardsim players LOGS...` reads hand logs (files or folders, for example a copy of the
hosted `/data/hand_logs`, see [docs/deploy.md](docs/deploy.md)), grades every decision
offline with the same review as the Review game button (first choices before an undo
and final moves; `--samples` worlds per decision, default 200; `--workers N` processes)
and writes `players.json` and `players.html` to `--out` (default `results/players`).
Graded hands are kept in `<out>/graded/` as decision-table rows (one Parquet file per
hand; see [docs/datasets.md](docs/datasets.md#human-rows-cardsim-players)), so a rerun only
grades new hands; grading needs `uv sync --extra data`. `--push` then uploads the
checked rows and the stats to the bucket's `derived/`. `--no-grade` gives the base
stats in seconds. Per player and variant: hands, matches
won, points for and against per hand, call / order-up / alone rates, made as maker,
euchres suffered and inflicted, marches; then points given up per decision (bids,
discards and card play apart), agreement with the analysis' best move, the grade mix,
the biggest leaks by decision type (bid by round, seat and point count; lead, follow,
trump in, throw off), calls by point count against the analysis and (four-handed) the
CFR bidder's call probability, luck after the deal against points given up, and the
trend by month. Every figure carries its standard error and n; figures on fewer than
10 decisions or 5 hands are faded, not hidden (`--min-decisions`, `--min-hands`).
Test players (`TEST_PLAYERS`: `overlord_claudius`, Claude's smoke-test invite) are left
out of grading and the stats by default (`--keep-test-players` keeps them); `--exclude
NAME` leaves out anyone else.

Above the per-player cards, a **league** per variant compares players
(`cardsim.analysis.player_league`; methods in
[docs/player_analytics_plan.md](docs/player_analytics_plan.md)): a leaderboard by
**skill rating** against the bot on the Elo scale (the bot is 1500; a player's points
given up per hand, with average luck, become their chance of winning a match to 10),
beside a **results rating** (luck included) and a rating-over-time line; **following
the math** (points given up per decision, shrunk toward everyone's so a few hands can't
top the table, agreement with Wilson intervals, the grade mix); **luck against skill**
(the deal's value and what happened after it, against everyone's, plotted against points
given up); **AI use** (hints, Review game and coach questions per hand, undos, and points
given up on hinted against unhinted decisions); and the pace of play. Charts are
server-rendered SVG, each with its table. `play-web` shows the page at **Players** in the nav
(from `<results-dir>/players`, or `--players-dir`); a `--public` server shows it only
with `--players-public`, since it names players.
`scripts/synthetic_hand_logs.py OUT` writes test logs: bots standing in for players
through the web game code path.

#### Sharing it with friends

Plain `play-web` is for your own machine: anyone who can reach the port shares one game.
To put it online for friends, run it with `--public`:

```bash
export CARDSIM_INVITES_FILE=invites.txt CARDSIM_URL=https://your-app.example
uv run cardsim play-web --public --host 0.0.0.0 --port 8080
uv run cardsim invite alice        # (same variables set) adds alice, prints her link
uv run cardsim invite --list       # who is invited
uv run cardsim invite --revoke alice
```

With `--public`:

- **Invite links only.** Each friend opens their own `/join/<token>` link once; it sets a
  signed, HttpOnly cookie and everything else needs it. Anyone else gets a short
  "this game is invite-only" page. Invites live in a file (`--invites FILE` or
  `$CARDSIM_INVITES_FILE`, `name=token` per line) that the server re-reads when it
  changes, so `cardsim invite NAME` and `cardsim invite --revoke NAME` take effect at
  once, no restart. Revoking also ends the friend's sign-in (their cookie is signed with
  their token). A file that stops parsing keeps the last good list. A fixed list in
  `CARDSIM_INVITES` (`name=token,...`; `cardsim invite NAME` without a file just prints
  an entry) still works, but changing it means a restart.
- **One game per browser.** Each visitor gets their own match, coach conversation and
  undo history. Idle games are dropped after `--idle-minutes` (120) and at most
  `--max-sessions` (50) are kept.
- **Capped work.** Request bodies over 16 KB are refused, a hint samples at most
  `--max-hint-samples` (300) worlds, and at most 2 hints or bot moves run at once (more
  wait, then get "busy"). POSTs must be JSON, which with `SameSite=Lax` cookies blocks
  cross-site form posts.
- **Quiet errors.** The page gets "something went wrong"; details go to the server log.
- Every page carries a nonce-based Content-Security-Policy, `X-Frame-Options: DENY`,
  `nosniff` and `Referrer-Policy: no-referrer` (so an invite link never leaks in a
  referrer). Cookies are `Secure` except on `localhost`, so serve it behind HTTPS.
- `/healthz` answers `ok` without an invite, for a host's health check; `/healthz?deep=1` adds the hand-log shipper's state (see docs/deploy.md, "Backup alert").

- **Capped coach.** A daily dollar budget for everyone (`--coach-daily-budget`, $0.30),
  `--coach-per-friend` questions per friend per day (30) and 4 a minute (the coach's
  write-up after Review game counts towards the budget, not the questions), questions up
  to `--coach-max-chars` (1000), `--coach-max-tokens` per model call (2000), the last
  `--coach-history` questions kept in the conversation (6), at most 6 model calls per
  question, and effort fixed at `--effort` (the page's selector is hidden). Costs come
  from each response's token counts and the prices in
  `cardsim.assistant.backends.PRICES`; the day's spending and counts persist in
  `--state-dir` (default `$CARDSIM_STATE_DIR` or `.cardsim-state`), so a restart does
  not reset them. `COACH_ENABLED=false` turns the coach off. The page shows
  "N questions left today". The hard cap is still the spend limit on the API key's
  workspace in the Anthropic Console: set it to at least 31 times the daily budget
  ($10 for the default), so the app's friendlier limit always runs out first.

To put it online, see [docs/deploy.md](docs/deploy.md) (Fly.io, with the repository's
`Dockerfile` and `fly.toml`). Releases deploy themselves: pushing a `vx.y.z` tag on
`main` runs the `Deploy` GitHub Action (`.github/workflows/deploy.yml`).

Every command accepts `--json`. Rules come from a TOML file via `--config`
(default: the house rules in [configs/two_handed_euchre.toml](configs/two_handed_euchre.toml)).

From Python:

```python
from cardsim.analysis.two_handed.bidding import evaluate_bid
from cardsim.analysis.query import hand_state, best_call_for
from cardsim.games.euchre import TwoHandedEuchre

game = TwoHandedEuchre()
state = hand_state({"hand": "JH JD AH 9C", "up": "KH TS QD 9S", "opp_up": "AS KC 9H TD"})
print(evaluate_bid(game, state, n_samples=400, seed=0).to_dict())
```

## Two-handed euchre as implemented

| Rule | Implementation | Config key |
|---|---|---|
| Deck | 24 cards: 9 T J Q K A in C D H S | — |
| Deal | Each player: 4 face-down, 4 face-up on top (4 *stacks*), 4 in hand. All 24 cards dealt; no kitty or upcard. | — |
| Ranking | Trump: right bower (J of trump) > left bower (J of same colour, a trump for all purposes) > A K Q T 9. Off-suit: A K Q J T 9. | — |
| Bidding | One round. The non-dealer calls any suit or passes; on a pass the dealer must call (stick-the-dealer). | `stick_the_dealer` |
| First lead | The non-dealer, whoever called. Afterwards the trick winner leads. | `first_lead` (`non_dealer`, `caller`, `dealer`) |
| Play | Play from hand or any face-up top. Follow the led *effective* suit if possible (the left bower follows trump). | — |
| Flip | The face-down card under a played face-up card turns up after the trick. | `flip_timing` (`after_trick`, `immediate`) |
| Scoring (house) | Caller: 1 point for 7–11 tricks, 2 for all 12. Caller with ≤ 6: defender scores 2. Game to 10. | `scoring = "standard"`, `tricks_to_make`, `points_make`, `points_march`, `points_euchre`, `target_score` |
| Scoring (alternative) | 1 point per trick; a euchred caller gives the defender all 12. Game to 31 ([chellman.org](https://chellman.org/euchreForTwo.html)). | `scoring = "per_trick"`, see [configs/two_handed_euchre_chellman.toml](configs/two_handed_euchre_chellman.toml) |

**Hidden information.** Each player sees their own hand and every face-up card. They do
not see the opponent's hand, the opponent's face-down cards, **or their own face-down
cards**.

## Four-handed euchre as implemented

Standard partnership euchre (`configs/four_handed_euchre.toml`,
`games/euchre/four_handed/`). Seats 0–3 clockwise (South, West, North, East); 0 and 2
are partners against 1 and 3.

| Rule | Implementation | Config key |
|---|---|---|
| Deal | 5 cards to each seat; the other 4 form the kitty, its top card turned up. | — |
| Round 1 | From the dealer's left, each seat passes or *orders up* the upcard's suit (alone or not). The dealer then picks the upcard up and discards another card face down (keeping the upcard is a simplification, so everyone knows the dealer holds it). If the dealer's partner goes alone, the dealer sits out and does not pick up. | — |
| Round 2 | After four passes the upcard is turned down; each seat names another suit (alone or not) or passes. The dealer may not pass (stick the dealer). | `stick_the_dealer` |
| Going alone | Only the maker; their partner sits the hand out. No defending alone. | `allow_alone` |
| Play | The dealer's left leads the first trick (skipping a seat that sits out); the trick winner leads the next. Follow the led effective suit. | — |
| Scoring | Makers: 1 point for 3–4 tricks, 2 for all 5 (4 alone). Makers with ≤ 2 tricks: defenders score 2. Game to 10. | `tricks_to_make`, `points_make`, `points_march`, `points_alone_march`, `points_euchre`, `target_score` |

**Hidden information.** Each seat sees its own hand, the upcard, every played card and
every bid; the dealer also knows its discard. PIMC worlds (`FourHandedEuchre.determinize`)
are exactly uniform over placements of the unseen cards that respect hand sizes, the
dealer holding a picked-up upcard, and the suits each seat has shown out of.

**Solver and bots.** `four_handed/dd.py` is a partnership double-dummy solver (threshold
search card by card, bound cache per trick boundary, equivalent-card pruning), checked
against the generic `Minimax` (which now takes a game's `side()`), with a numba port
(`dd_numba.py`, ~0.1 ms per solve at the first trick, ~11× the Python reference). Bots:
`HeuristicAgent` (hand-set point count per seat, partner-aware play) and `PIMCAgent`
(the same bids, PIMC card play).

**Advice.** `FourHandedTracker` follows a hand from one seat (placeholders for unseen
cards, re-dealt when a play contradicts them). `analysis/four_handed/advice.advise` values
the seat's bid, discard or card over uniform worlds from its view, double-dummy, as the
side's expected net points (plus P(make), P(march), P(euchred), maker tricks and P(win));
a pass is valued with the rest of the bidding made by `HeuristicAgent`.
`review.review_hand` grades every decision and charts the side's chance of winning the
hand, as in two-handed. Worlds use no inference from other seats' bids yet.

## Methodology

### Hidden-information model

A decision is made from the deciding player's *information set*: everything they can
see. A **world** is one complete assignment of the unseen cards consistent with it. At
bidding time the unseen cards are the opponent's 4-card hand and all 8 face-down cards
(the bidder's own 4 included, because they are face-down to their owner too). The
opponent's hand is unordered but each face-down card sits under a specific face-up card,
so there are C(12, 4) × 8! = **19,958,400** worlds.

During play, worlds also respect **shown-out** information: a player who failed to follow
a suit has no card of that suit in *hand*. Their face-down cards might still hold one,
since those were not playable at the time. Worlds are sampled uniformly: the opponent's
hand is drawn first from the allowed cards, then the rest are shuffled into the
face-down slots. The number of shuffles doesn't depend on which hand was drawn, so this
is uniform over consistent worlds.

The advice the Hint panel and the coach give for card play (`advise`) instead weights
each world by how the opponent bid: each unseen trump is `w` times as likely to be in
their hand (`TRUMP_WEIGHTS`: 2.8 after a call, 2.6 stuck, 1.3 after a pass, 0.84 if they
never bid), so the quoted odds rest on hands that hold as many trumps as a caller
really does ([pimc_bid_worlds.md](docs/findings/pimc_bid_worlds.md)). The bots and the
studies keep uniform worlds; bids are always analyzed with uniform worlds.

### Double-dummy solver

Within one world every card is known, so the hand is a two-player, zero-sum,
perfect-information game. The double-dummy (DD) solver computes the caller's trick count
under perfect play by both sides.

- **Monotone scoring.** Every scoring scheme here is a non-decreasing function of the
  caller's tricks (for the caller; non-increasing for the defender). So the minimax
  *point* value is `score(minimax tricks)`, and solving tricks exactly is enough.
- **Threshold search.** `reach(played, leader, need)` asks whether the caller can win at
  least `need` of the remaining tricks: an OR over the caller's cards and an AND over
  the defender's, one trick at a time. The exact count comes from a binary search over
  `need`. The searches share a cache of lower and upper bounds per `(played, leader)`.
- **Availability** depends only on the set of played cards: hand, plus face-up cards not
  yet played, plus face-down cards whose face-up card has been played. Flip timing does
  not matter here, because only the player who just played could use a newly turned
  card, and they cannot play again in that trick.
- **Equivalence pruning.** Two of a player's cards in the same effective suit with no
  unplayed card between them are interchangeable, so only one is searched. The
  exception is a face-up card that still covers a face-down card.
- **Move ordering.** The follower tries the cheapest winning card first, then the lowest
  loser.
- **Implementations.** [dd.py](src/cardsim/games/euchre/two_handed/dd.py) is the pure-Python
  reference, about 30 ms per full 12-trick solve.
  [dd_numba.py](src/cardsim/games/euchre/two_handed/dd_numba.py) is the compiled version used by
  default, about 2.5 ms. Tests check both against a generic alpha-beta solver
  ([minimax.py](src/cardsim/solvers/minimax.py)) on random endgames.

### PIMC: sampling vs exhaustive enumeration

**Perfect Information Monte Carlo** ([pimc.py](src/cardsim/solvers/pimc.py)) values each
action by averaging its DD outcome over worlds. `mode="auto"` enumerates every world
when there are at most `max_exhaustive` of them (default 2000) and samples uniformly
otherwise.

- Late in a hand, enumeration is common, and the mean is exact for the uniform-world
  model.
- At bidding time, the 20M worlds would take about 55 CPU-hours per deal even compiled,
  so bids are always sampled (default 200 worlds).

### Bid evaluation and `pass_mode`

[`evaluate_bid`](src/cardsim/analysis/two_handed/bidding.py) values each option in each world:

- **Call suit *s*:** the bidder is the caller with *s* as trump, and the lead follows
  `first_lead`. All metrics are from the bidder's side: `ev` is the bidder's net points
  (scored minus conceded).
- **Pass** (non-dealer only): the dealer then calls, so the value depends on how the
  dealer is assumed to choose:

| `pass_mode` | Dealer's choice | Bias |
|---|---|---|
| `heuristic` (default) | The bots' suit: the linear suit rule from the dealer's visible cards (`suit_strength` in runs before 2026-12-06, `--suit-rule strength`) | A better dealer would make passing look **worse**; this mode flatters passing |
| `omniscient` | The DD-best suit for the actual world (sees every card) | Biased **against** passing |
| `nested` | Best suit by an inner PIMC from the dealer's own view | Closest to real play; expensive, and noisy with few inner samples |

For `pass`, `make`/`march`/`euchred`/`caller_tricks` describe the **dealer** as caller.
Each result carries `notes` naming the biases of the mode used.

### Comparing methods (four-handed): duplicate tournaments and CFR bidding

Four methods are compared ([docs/four_handed_plan.md](docs/four_handed_plan.md)):
**M0** `HeuristicAgent` (point count, rule play), **M1** `PIMCAgent` (heuristic bids,
PIMC play), **M2** `CFRBidderAgent` (CFR bids, PIMC play) and **M3** (M2 with card-play
worlds weighted by the CFR bidding policy).

- **Duplicate deals** (`analysis/tournament.py`). Each deal is played twice with the
  teams swapped, from the same seed; a team's score per deal pair is the mean of its net
  points over the two games, so the cards' luck cancels and the standard error is the
  paired one across pairs. The bots' own randomness uses a separate stream in each game,
  so a stochastic bot against itself gives 0 within its SE. Every match of a run uses the
  same deals. A control variate (the deal's double-dummy value under heuristic bids,
  mean 0 by symmetry) removes most of a *single* game's variance but adds little to a
  duplicate pair, which already cancels it; both are reported.
- **Cross-play** (unfamiliar partners): every pair of methods as partners against two M0
  bots. The diagonal ranks the methods; off the diagonal, a cell well below the mean of
  its two diagonal cells means the partners' conventions do not mix.
- **Match value** (`analysis/match_value.py`): the chance to win a match to 10 implied by
  the hand results, assuming independent hands.
- **CFR bidding** (`solvers/cfr.py`, `four_handed/cfr_bidding.py`): external-sampling
  MCCFR with Linear CFR weighting over a bidding abstraction. The bid history is implied
  by the step (bidding stops at the first bid), so an infoset is the step and a bucket of
  the own hand for the suit that would become trump; round 2 calls only the hand's best
  suit; the discard is the heuristic's. Leaf payoffs are double-dummy with every hand
  known (16 numba solves per deal, computed in parallel). The solver is checked on Kuhn
  poker (exact exploitability below 0.02). An **exploitability probe** fits a single-seat
  best response over the abstraction (the other three seats fixed) and reports its gain
  on the deals it was fitted to (biased up) and on held-out deals (a lower bound).

### Standard errors and confidence intervals

Each action and metric reports the mean, the population std, n, and the standard error:
`std / sqrt(n − 1)` when sampling, and 0 for exhaustive enumeration, where the mean is
exact for the model. `MetricStats.ci95()` gives a normal-approximation 95% interval.

To compare two options, note that they are evaluated on the *same* worlds. The paired
difference therefore has a smaller error than the two standard errors suggest.

### Known biases

- **Strategy fusion.** PIMC assumes each player will act as if they could see every card
  after the decision. Play EVs are therefore optimistic, most of all early in the hand.
  Bid values assume double-dummy play by both sides.
- **Pass approximation.** See `pass_mode` above.
- **Known face-down cards.** Each world fixes what lies under every face-up card, so
  both players play as if they knew it. Measured late in the hand, this picks a different
  card in 4–14% of decisions at about 0.002–0.006 points each and does not bias the values
  ([chance_flips_phase0.md](docs/findings/chance_flips_phase0.md)).
- **Little inference from actions.** Worlds are uniform apart from shown-out suits,
  except that two-handed play advice weights the opponent's trump count by how they bid
  (weights fitted on the bots' bidding), and four-handed M3 weights card-play worlds by
  the CFR bidding policy. Nothing else is read from a bid or a play: PIMC does not
  reason that, for example, an opponent who passed probably lacks aces.
- **Per-hand objective.** Values are expected points for one hand. They do not account
  for the match score (for example, needing 1 point to win).

### Reproducibility

- `run_many` and studies seed deal *i* with `seed + i`. A study record's evaluation uses
  the same seed, so any single row can be recomputed on its own.
- Each study writes `manifest.json` with the full config, study parameters, git SHA and
  dirty flag, package versions and `schema_version`.
- Configs reject unknown keys, so a typo never silently falls back to a default.

## Findings so far

From 10,000 deals (`pilot_2k_w200+ext_8k_w200`: 200 worlds per option, house rules,
dealer modelled by visible-card strength after a pass). The full tables are in
[docs/findings/bid_10k_w200.md](docs/findings/bid_10k_w200.md), with the method explained
in the pilot write-up [docs/findings/pilot_2k_w200.md](docs/findings/pilot_2k_w200.md).
± is the standard error across deals.

- **Calls are make-or-euchre.** Marches are about 1%, so a call is worth about +1 or −2
  and breaks even at P(make) ≈ 2/3. The non-dealer should call on 55% ± 0.5% of hands.
  A stuck dealer averages −0.04 ± 0.01 points even with the best suit: roughly break-even.
- **The line is 3 visible trumps.** With 2 trumps, pass; with 5, call. With 3, pass
  unless you hold the right bower, and then it is close; with 4, call with the right
  bower, otherwise it is close.
- **A point count for players.** In the suit you would call: 3 per visible trump, +2 for
  the right bower, +2 per void, −2 per trump on the opponent's face-up cards. **Call at
  11 or more.** At 9–11 it is close; at 12 or more calling is best at least 2 times in 3.
  On deals it was not fitted to, this gains +0.048 ± 0.003 points per deal over the
  built-in heuristic.
- **Picking the suit.** The old built-in `suit_strength` picks the solver's best suit 76% of
  the time. A fitted linear rule picks it 83% of the time and gains +0.04 per deal
  (+0.05 for a stuck dealer). Off-suit aces count heavily for *which* suit to call, but
  barely for *whether* to call: they help a pass as much as a call. The gain holds in
  own-view play ([docs/findings/suit_rule_playouts.md](docs/findings/suit_rule_playouts.md)):
  +0.036 ± 0.008 per deal for the non-dealer's suit and +0.046 ± 0.009 for the stuck
  dealer's, with no measurable double-dummy bias. The bots use it since 2026-12-06 (below).
- **The old strength threshold was right.** For the original rule (call if
  `suit_strength >= 6.0`), 6.0 is within noise of the best value (6.25; 95% interval
  6.0–6.5). The point count beats it, and `HeuristicAgent` now uses the count (below).
- **The dealer model barely matters.** Rerunning 300 deals with a dealer that reasons from
  its own view (`pass_mode=nested`) values a pass only 0.05 ± 0.01 lower, and every rule
  above keeps its gain when passing is marked down by that much. A dealer that sees every
  card (`omniscient`) would cut the value of passing by 0.43, but no real dealer plays like
  that.
- **Checked in own-view play.** The study plays each sampled world out double-dummy
  (strategy fusion). Playing 6,000 true deals out with PIMC players who see only their
  own cards ([docs/findings/playouts_6k_w100.md](docs/findings/playouts_6k_w100.md)):
  the count still beats the heuristic (+0.053 ± 0.011 at 11, +0.069 ± 0.013 at 12).
  Double-dummy play overstates the gain of calling by 0.064 ± 0.017 per deal, mostly at
  counts 9–13, so the break-even point moves from about 10.5 to 11.5. Call at 11 or 12,
  not 10. PIMC play is still not equilibrium play.
- **The bots now bid by the count and the linear suit rule.** `HeuristicAgent` (all web
  bots, `PIMCAgent`'s and `RulePlayAgent`'s bidder, and the study's `heuristic` dealer)
  picks the suit with the highest suit value (the table above, per role) and, as
  non-dealer, calls it at a count of 11 or more in that suit; the stuck dealer calls its
  pick. `HeuristicAgent(suit_rule="strength")` and `call_rule="strength"` keep the old
  rules. Comparisons above against "the heuristic" mean the old strength rule; a study's
  manifest records which rules its `heuristic_action` and pass value used (`heuristic_rule`,
  `suit_rule`). Pass values in runs before 2026-12-06 assumed a `suit_strength` dealer.
- **Card play is worth more than bidding.** PIMC's play beats the heuristic's by
  +0.64 ± 0.02 points per deal. Three lead rules keep +0.35 ± 0.005 of it (20,000
  held-out deals, playouts against the heuristic; +0.35 ± 0.02 against PIMC too): lead trump only
  with two boss trumps, or as caller with the top trump and one more; otherwise lead
  off-suit, never into a higher face-up card of the opponent's, from a covered stack
  first. A caller holds about one trump more than the visible cards suggest. Player
  guide: [docs/play_guide.md](docs/play_guide.md); details:
  [docs/findings/play_rules.md](docs/findings/play_rules.md).
- **PIMC that reads the bid.** `PIMCAgent(worlds="bid")` weights each world by how
  the opponent bid (each unseen trump 2.8 times as likely in a caller's hand). Its worlds
  match the opponent's real trump count, but play gains nothing measurable over plain
  PIMC (+0.003 ± 0.007 per deal, 4,400 deals); off by default
  ([docs/findings/pimc_bid_worlds.md](docs/findings/pimc_bid_worlds.md)).
- **Four-handed bidding (pilot, 2,000 deals).** The four-handed heuristic bot bids about
  half as often as the solver in every seat. Against heuristic bots, the best point-count
  thresholds are order up at 10 (the dealer at 9) and, in round 2, call at 7 (the dealer's
  opponents) or 9 (the dealer's partner), against the bot's 12 and 11; the dealer should
  go alone from 15. Not adopted yet: double-dummy play flatters calling and each seat was
  tuned against the bot, not against itself
  ([docs/findings/four_handed_pilot.md](docs/findings/four_handed_pilot.md);
  `cardsim dashboard --variant four_handed`).
- **Four-handed methods (20,000 duplicate pairs per match).** Against two heuristic
  bots, per deal: PIMC play +0.088 ± 0.004, the pilot's thresholds with PIMC play
  +0.118, CFR bidding with PIMC play (M2) +0.185 ± 0.005 and with bid-weighted worlds
  (M3) +0.199 ± 0.005 (about 67% of matches to 10). CFR bidding beats heuristic bidding
  by +0.097 ± 0.005 on the same deals, about as much as PIMC play beats the heuristic's
  play; M3 beats M2 by +0.014 ± 0.004 (+0.024 ± 0.004 head to head); no pair of methods
  does worse as partners than apart. The pilot's thresholds lose points with the
  heuristic's own play (−0.028 ± 0.005) and gain about 0.03 with PIMC play; the bot's
  defaults are unchanged. **The four-handed web bots, hint, review and coach now bid
  with the trained CFR policy (M2)**, shipped in the package as
  `games/euchre/four_handed/strategies/4h_cfr_2m.npz` (card play unchanged: PIMC over
  uniform worlds)
  ([docs/findings/four_handed_methods.md](docs/findings/four_handed_methods.md); the
  dashboard's Methods section).

## Project layout

```
configs/                 TOML rule sets
src/cardsim/core/        game-agnostic: cards/bitmasks, Game protocol, registry, config, agents, simulate
src/cardsim/games/euchre rules tables (shared); two_handed/ and four_handed/: game, config,
                         agents, DD solvers (and the two-handed tracker)
src/cardsim/variants.py  registry of variants, used by shared code to find a variant's parts
src/cardsim/solvers/     generic minimax and PIMC
src/cardsim/analysis/    generic: play, study, query, dashboard; two_handed/, four_handed/
src/cardsim/assistant/   LLM coach: generic loop, backends, versions; two_handed/ tools
src/cardsim/web/         browser game: server.py (JSON API), two_handed.py (WebGame),
                         hosting.py (invites, per-browser sessions, limits for --public)
src/cardsim/cli.py       `cardsim` command
docs/results_schema.md   study output schema
```

## Limitations and roadmap

- **Match-level, score-aware decisions** to `target_score` (the rule is already in the
  config).
- **CFR or ISMCTS** to remove strategy fusion and find mixed or bluffing strategies.
- **Opponent modelling**: inference from bids and plays when generating worlds.
- **Faster bid analysis**: quick-trick bounds, and solving all four trump suits per world
  in one compiled call.
- **More games**: four-handed euchre is in progress
  ([docs/four_handed_plan.md](docs/four_handed_plan.md)); other decks via `DeckSpec`.
