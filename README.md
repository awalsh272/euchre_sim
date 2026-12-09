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
  West and East (**Bots** menu: PIMC or heuristic card play, both bid by point count).
  You bid **Order up** (or **Pick it up** as dealer), **Order up alone**, a suit, a suit
  alone, or **Pass**; as dealer you click the card to discard. **Hint**, **Undo**,
  **Review game** and practice deals work as in two-handed, from your seat, valued for
  your side. The coach (`4h-1.0.0`) answers in the chat box as in two-handed.
- **Set up a deal:** click cards into your hand, your face-up cards, the bot's face-up
  cards and (optionally) the bot's hand, and pick the dealer. Anything left empty, and every
  face-down card, is dealt at random. The practice hand is played on the Play page with
  the hint and coach; it is not scored. **Same setup again** redeals it with new random
  cards, and **Back to the match** resumes the match hand you left. Four-handed, the rows
  are your 5 cards, the upcard and (optionally) each other seat's hand.
- **Dashboard:** the study dashboard for `results/`.
- **FAQ:** the rules, how to use the app, what the Hint and coach figures mean (whose
  P(make) the Pass row shows, why a pass can be worth more than an 88% call), and the
  method and its limits, in plain words. The Hint panel links to it.

The server runs locally, and any model key stays in the server process.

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
- `/healthz` answers `ok` without an invite, for a host's health check.

- **Capped coach.** A daily dollar budget for everyone (`--coach-daily-budget`, $0.30),
  `--coach-per-friend` questions per friend per day (30) and 4 a minute, questions up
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

Four-handed, a seat sees its own hand, the upcard, every bid and every played card (the
dealer also knows its discard). `FourHandedEuchre.determinize` draws the unseen cards
into the other three hands and the kitty exactly uniformly: first how many cards of each
effective suit go to each place, from their exact joint distribution given hand sizes,
the dealer holding a picked-up upcard and each seat's shown-out suits, then the cards
themselves. A chi-square test checks it against full enumeration (`enumerate_worlds`).

**Worlds weighted by the bidding.** Uniform worlds ignore what a bid says about a hand.
Two methods weight them:

- *Two-handed, trumps by bid* (`determinize_trump_weighted`). Each unseen trump is `w`
  times as likely to be in the opponent's hand as another unseen card, with `w` by how
  they bid (`TRUMP_WEIGHTS`: 2.83 after a call, 2.63 stuck, 1.28 after a pass, 0.84 if
  they never bid; maximum-likelihood fits on 20,000 self-play deals). The opponent's
  hand then follows Fisher's noncentral hypergeometric distribution, and the draw is
  exact: the trump count first, then the cards. The Hint panel and the coach use it for
  card play (`advise`, `worlds="bid"`), so the odds they quote rest on hands that hold as
  many trumps as a caller really does; `PIMCAgent(worlds="bid")` has it but is off by
  default ([pimc_bid_worlds.md](docs/findings/pimc_bid_worlds.md)).
- *Four-handed, every bid under the CFR policy* (method M3; `bid_likelihood`). A world's
  weight is the product, over the other seats' bids (passes included), of the
  probability the trained CFR bidding policy gives that bid with the hand the world
  gives that seat; each factor is floored at 0.01, so a bid the policy never makes does
  not rule a world out. Worlds are drawn by sampling-importance resampling: 8 uniform
  candidates, one kept with probability proportional to its weight (exact as the number
  of candidates grows).

Bids themselves are always analyzed with uniform worlds, and the studies use uniform
worlds throughout.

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
- **Four-handed** ([four_handed/dd.py](src/cardsim/games/euchre/four_handed/dd.py)): the
  same threshold search with the makers' two seats as OR nodes and the defenders' as AND
  nodes, card by card within a trick (3 cards when the maker is alone, else 4), and the
  bound cache at trick boundaries. A follower whose partner is winning the trick tries
  its lowest card first. It is checked against `Minimax`, which takes a game's `side()`
  for partnerships; the numba port takes about 0.1 ms per solve at the first trick.

### PIMC (Perfect Information Monte Carlo)

A hidden-information decision cannot be solved directly: the best card depends on cards
the player cannot see. **PIMC** ([pimc.py](src/cardsim/solvers/pimc.py)) turns it into
many perfect-information problems:

1. Draw a world: a full deal consistent with what the player has seen.
2. In that world, value every legal action double-dummy (perfect play by everyone
   afterwards, every card known).
3. Average each action's values over the worlds and pick the action with the best mean.

Every action is valued on the *same* worlds, so the comparison between actions is paired
and its noise is much smaller than either action's own standard error. Each action
reports the mean, std and standard error of several metrics (`ev`, `p_make`, `p_march`,
`p_euchred`, caller tricks).

- **Sampling vs enumeration.** `mode="auto"` enumerates every world when there are at
  most `max_exhaustive` of them (2,000 by default; 500 for the play bots and hints) and
  samples otherwise. Late in a hand enumeration is common, and the mean is then exact for
  the world model. At bidding time two-handed has 20M worlds (about 55 CPU-hours per
  deal even compiled), so bids are always sampled, 200 worlds by default.
- **Weighted worlds.** `pimc` takes an optional `sample_world` (draw from a non-uniform
  distribution) and `world_weight` (weight enumerated worlds); see "Worlds weighted by
  the bidding" above.
- **Where it is used.** Bid values (`evaluate_bid`), card-play advice (`recommend_play`),
  the PIMC bots (two-handed `PIMCAgent`; four-handed M1–M3, 50 worlds per card), the
  win-chance timeline and the studies. A bot only ever sees its own sampled worlds,
  never the true hidden cards. Ties on EV go to the card that wins more tricks on
  average, then the lowest card.
- **Its flaw: strategy fusion.** Inside each world every player acts as if they could
  see every card from then on, so PIMC overrates actions whose value depends on guessing
  right later, and it never plans to hide or reveal information. Its play values are
  optimistic, most of all early in a hand. Own-view playouts (below) measure how much
  this matters.

### Face-down cards left to chance (two-handed)

In two-handed euchre each world also fixes what lies under every face-up card, which
nobody at a real table knows. `ChanceSolver`
([chance.py](src/cardsim/games/euchre/two_handed/chance.py)) is an expectiminimax solver
that keeps both hands known but draws each face-down card uniformly from the unseen
cards at the moment the rules turn it up, maximizing expected points rather than tricks.
`chance_depth` (the next k turn-ups by chance, then double-dummy) and `chance_samples`
(m cards tried per turn-up) trade exactness for speed. It is a measuring tool: it showed
the double-dummy shortcut changes the card in 4–14% of late decisions at a cost of about
0.002–0.006 points each, so PIMC keeps the shortcut
([chance_flips_phase0.md](docs/findings/chance_flips_phase0.md)).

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

**Four-handed** ([four_handed/bidding.py](src/cardsim/analysis/four_handed/bidding.py)):
ordering up or naming a suit (alone or not) is valued by double-dummy play of that
contract, with the dealer discarding by the heuristic's `choose_discard`. A pass is
valued by letting `HeuristicAgent` make the rest of the bidding (every seat, including
the bidder's later turns), then playing that contract (`pass_mode="heuristic"`). The
dealer's discard is valued the same way, one contract per legal discard. All metrics are
for the bidder's side.

### Rule-based bots

The baselines, also used as fast rollout and pass models:

- **Two-handed `HeuristicAgent`.** Picks a suit by the *linear suit rule*: a
  least-squares fit, per role, of each suit's study EV on its visible features (trumps,
  bowers, trump ace and king, low trumps, off aces, voids, the opponent's face-up trumps
  and bowers; `SUIT_RULE_WEIGHTS`). The non-dealer calls it when its *point count* is 11
  or more: 3 per visible trump, +2 for the right bower, +2 per void, −2 per trump on the
  opponent's face-up cards (`COUNT_WEIGHTS`, fitted on 10,000 study deals). The stuck
  dealer always calls its pick. Play: lead the top trump while holding the highest one
  left, else an off ace, else the lowest card; follow by winning as cheaply as possible
  or throwing the lowest card. The older `suit_strength` rules remain as options.
- **Two-handed `RulePlayAgent`.** Bids like a given bidder and plays by a short ordered
  list of readable rules fitted to PIMC's play (`PLAY_RULES`: lead trump with two boss
  trumps; as caller lead trump with the top trump and one more; otherwise lead off-suit,
  not into a higher face-up card of the opponent's, from a covered stack first), falling
  back to the heuristic's play.
- **Four-handed `HeuristicAgent` (M0).** A hand-set point count in the suit that would
  be trump: 3 per trump, +2 for the right bower, +1 for the left, +2 per off ace, +1 per
  void with 2+ trumps, and in round 1 ±2 for the upcard going to your side or theirs (2
  more if it is the right bower); the dealer counts its hand after picking up and
  discarding. It orders up at 12, calls at 11 and goes alone at 17 (per-seat overrides
  exist for testing other thresholds). Play is partner-aware: the makers lead trump;
  otherwise an off ace, else the lowest off-suit card; a follower whose partner is
  winning plays low, otherwise wins as cheaply as it can. The discard keeps trumps and
  aces and makes a void when it can. These weights are not fitted.

### Bidding studies and fitted rules

A **study** ([study.py](src/cardsim/analysis/study.py)) deals many hands (deal `i` from
seed `seed + i`) and values every bid option of chosen decisions with `evaluate_bid`,
writing one row per decision with the solver's EV for each option.

- **Roles on random hands.** Two-handed values both the non-dealer's call-or-pass and
  the stuck dealer's forced call on every deal, whatever the non-dealer would have done.
  Four-handed has eight roles (each seat in each round, through the stuck dealer), each
  reached by *forcing* the earlier seats to pass, so every role sees an unbiased sample
  of hands. A `reached` column marks the rows a table of heuristic bots would reach
  (their earlier seats really pass), so the hands a real table produces can be read
  separately.
- **Fitting rules.** [guides.py](src/cardsim/analysis/two_handed/guides.py) turns the
  per-deal EVs into rules a person can use: a linear model of each suit's EV on its
  features (pick the highest), and an integer point count for calling over passing with
  its threshold. Scripts in `scripts/two_handed/` add tree and logistic models. Every
  fitted rule is scored **out of fold**: K folds by a hash of the seed, so a rule's
  reported gain is never measured on the deals it was fitted to. Each rule is scored on
  the same deals as the others, so the comparisons are paired.
- **Play rules** ([play_rules.md](docs/findings/play_rules.md)): a play study logs every
  PIMC decision with its visible-card features; shallow trees (depth 2–3, one per
  decision type) are fitted to predict the kind of card PIMC played, scored out of fold
  on agreement and on *PIMC regret* (the EV PIMC gives up by playing the rule's card),
  and the survivors are judged in playouts.

### Own-view playouts

Study EVs assume double-dummy play after the bid. To check a bidding or suit rule
without that, the *true* deal is played to the end by `PIMCAgent` on both seats, each
choosing every card from its own view only, once per contract being compared (for
example call vs pass), on the same deal and random streams. The difference is a paired
estimate free of strategy fusion in the evaluation (though PIMC play itself is not
equilibrium play). Comparing it with the double-dummy value of the same contracts
measures the double-dummy bias directly (for two-handed calling: 0.064 ± 0.017 points
per deal, [playouts_6k_w100.md](docs/findings/playouts_6k_w100.md)).

### Advice, reviews and win chance

- **Trackers** (`TableTracker`, `FourHandedTracker`) follow a real hand from one seat.
  Unseen cards are placeholders, re-dealt whenever an event contradicts them, so the
  state is always legal; the analysis only uses the seat's observation.
- **`advise`** values the current bid, discard or card by PIMC from the seat's view.
  Its worlds come from `position_seed`, a hash of the rules, the seat's initial view and
  every event so far, so the hint, the coach and a later review of the same decision
  give the same numbers.
- **`review_hand`** replays a hand and judges each of the player's decisions on what was
  visible at the time. `ev_lost` is the best option's EV minus the chosen one's; the
  grade is *best* (0), *good* (less than 0.15 and within 2 standard errors of the best),
  *inaccuracy* (less than 0.15), *mistake* (0.15 or more) or *blunder* (0.5 or more);
  a decision with one legal option is *forced*.
- **Win chance** after every move: the share of worlds (from the player's view) in which
  the player's side scores the hand, each solved double-dummy.

### CFR bidding (four-handed)

**Counterfactual regret minimization** (CFR) learns a strategy for a hidden-information
game by repeated self-play. At every *information set* (everything a player knows at a
decision) it keeps, for each action, the **regret**: how much better the player would
have done, summed over iterations, had they always taken that action there instead of
following their strategy. The next iteration plays each action in proportion to its
positive regret (*regret matching*); actions that would have done better get played more.
The **average** of the strategies over all iterations is the output: in a two-player
zero-sum game it converges to a Nash equilibrium. Unlike PIMC it reasons over
information sets, not over known deals, so it has no strategy fusion and can learn
mixed strategies.

**The solver** ([solvers/cfr.py](src/cardsim/solvers/cfr.py)) is generic
*external-sampling* Monte Carlo CFR (MCCFR; Lanctot et al. 2009). Each iteration draws
one root (a deal), then traverses the tree once per player: at that player's own
decisions every action is expanded and its regret updated; at everyone else's, one action
is sampled from their current strategy and the average strategy is accumulated there.
Three weightings: vanilla, **Linear CFR** (iteration `t` weighted by `t`; the default)
and CFR+ (regrets floored at 0). It is tested on Kuhn poker, where exact exploitability
falls below 0.02.

**Euchre bidding as a CFR game**
([cfr_bidding.py](src/cardsim/games/euchre/four_handed/cfr_bidding.py)). Only bidding is
learned; cards are played by PIMC.

- *Steps and actions.* Bidding stops at the first bid that is not a pass, so the history
  before a decision is always "everyone before me passed", and the step (round × position
  from the dealer, 8 in all) *is* the history. Round 1: pass, order up, order up alone.
  Round 2: pass, call, call alone, always in the hand's best suit by the point count
  (ties to next). The stuck dealer has only call and alone. The discard is the
  heuristic's.
- *Abstraction.* There are about 10^5 distinct hands per step even after relabelling
  suits, too many to train. An information set (`bid_key`) is the step plus a bucket of
  the hand in the suit that would become trump: right bower, left bower, ace of trump,
  number of trumps, off aces (capped at 2), voids (capped at 2), and in round 1 the
  upcard's rank, in round 2 whether the suit is next and whether the turned-down card was
  a jack. The dealer's round-1 bucket is of the hand after picking up and discarding.
  Training reached 4,757 buckets.
- *Leaf payoffs.* When a bid ends the bidding, the payoff is the makers' net points from
  the double-dummy solve of the true deal with that contract, to the makers' team and its
  negative to the other team. Each deal needs 16 solves (8 steps × partnered or alone);
  worker processes compute them with the numba solver while the main process runs MCCFR.
- *Training.* One deal per iteration, Linear CFR, 2,000,000 deals (`4h_cfr_2m`, about
  11 minutes on 10 cores). The result is `strategy.npz` (keys, regrets, strategy sums
  and visit counts, so training can resume).
- *More than two players.* Four seats in two teams is not a two-player zero-sum game,
  so MCCFR has no equilibrium guarantee here; each seat is updated with its team's payoff
  (as in Pecht's euchre bidding work) and convergence is measured empirically.
- *Exploitability probe* (`probe`). With the other three seats fixed to the average
  strategy, fit one seat's best response over the abstraction on one set of deals and
  report its gain in points per deal: on the fitting deals (biased up, since it picks
  noise as well as signal) and on held-out deals (unbiased for that response, so a lower
  bound on the true best-response gain). It falls from 0.36 for uniform bids to about
  0.006 (fit) and −0.004 (held out) after training: within the abstraction no single
  seat can gain more than about 0.006 points per deal by deviating.
- *In play* (`CFRBidderAgent`, M2). Each bid is sampled from the average strategy of its
  bucket (`greedy=True` takes the most likely bid instead); a bucket visited fewer than
  20 times in training falls back to `HeuristicAgent`. M3 also weights its card-play
  worlds by the same policy (see "Worlds weighted by the bidding").
- *Biases.* Double-dummy leaf payoffs flatter bidding for the same reason PIMC flatters
  play (in two-handed they overstated calling by about 0.06 per deal); the tournaments
  below play the bids out from each seat's own view, so their numbers include that cost.
  The buckets are coarse, round 2 can only call the best suit, and the strategy was
  trained against itself, not against a stronger field.

### Comparing methods (four-handed): duplicate tournaments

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
  the hand results, assuming independent hands: `W(a, b) = Σ p(x, y) W(a + x, b + y)`
  over the distribution of hand results, with `W = 1` once we reach 10 and `W = 0` once
  they do. It ignores that the deal alternates and that players adapt to the score.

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
  defaults are unchanged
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
