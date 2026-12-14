# Player analytics: plan

The owner wants the Players page to compare players. It should rank them by results,
show how well each follows the math, how much AI help each uses and who has been lucky
or unlucky, and give each a rating against the bots. This plan sets out what each
figure means, the statistics behind it, how the page shows it and how it is tested.
`cardsim players` builds it. `play-web` serves it at `/players`, local only unless
`--players-public` is passed. The game itself does not change.

The data is tiny: 18 production hands from 4 people, three of them with 3 to 6 hands
each. Every choice below assumes small samples. Small samples should **read as
uncertain**, not be hidden. Each figure keeps its ± and its n, and a ranking must not
put a 2-hand player at the top just because their few deals were good.

## 1. Sample-size thresholds

`MIN_DECISIONS` = 30 and `MIN_HANDS` = 20 fade figures as "few". Changes:

- The defaults drop to **`MIN_DECISIONS` = 10** and **`MIN_HANDS` = 5**. Five hands is
  where a per-hand standard error first means something (it is computed with n−1).
  Ten decisions is about one hand's worth.
- `cardsim players --min-decisions N --min-hands N` overrides them. `player_stats`
  takes `min_decisions=` and `min_hands=` and passes them on. Before this, the code
  had a hard-wired `min_n=10` (match win rate, made as maker, leaks, calls). That now
  follows the matching threshold: hands for per-hand rates, decisions for per-decision
  ones.
- `players.json` already records the thresholds it was built with, and the page's
  note reads them from there.

## 2. Data each figure needs

`player_stats` gains a per-hand series for each (player, variant): the hand's start
time, the opposing bot, `net`, `won` (net > 0), and with grades also `deal_value`,
`lost_first`, `lost_final`, `luck_after_deal`, the number of unforced decisions, the
help counts and undos. Hand ids are left out. From that series a new module,
`cardsim.analysis.player_league`, builds the **league**: tables across players, one
per variant. It is stored as `players.json["league"][variant]`.

## 3. Metrics

Notation: for one player in one variant, n is the number of finished hands and x̄ the
mean of a per-hand quantity. The **pool** is every logged hand of that variant, all
players together.

### 3.1 Results ("success")

| Figure | Definition | Uncertainty |
|---|---|---|
| Net points per hand | points for − points against, per finished hand | SE = s/√n; shrunk estimate (below) |
| Hands won | share of hands with net > 0 | **Wilson** 95% interval |
| Match wins | finished matches won / finished | Wilson 95% interval |
| Made as maker | made it / hands where the player named trump | Wilson 95% interval |

**Ranking by results** uses the shrunk net per hand: a normal–normal posterior that
pulls each player's mean toward the pool mean μ.

  post_mean = (n·x̄/σ² + μ/τ²) / (n/σ² + 1/τ²),   post_sd = (n/σ² + 1/τ²)^−½

σ² is the pooled within-player variance of per-hand net (1.0 if there are fewer than
2 hands). τ is the assumed spread of true skill between players: **τ = 0.3 points a
hand**. A gap of 0.3 a hand is a big one, about a third of what a typical human gives
up against the bot. The prior then counts for k = σ²/τ² hands, about 15 to 20 hands
at σ ≈ 1.3. A player with 3 hands stays near the pool and one with 60 hands is mostly
their own data. Rates are ranked by a Beta posterior mean (prior strength 10 hands at
the pool rate) and shown with their Wilson interval. Wilson stays sensible at 0/3 and
3/3, where the plain ±√(p(1−p)/n) collapses to 0.

### 3.2 Following the math

These come straight from the graded decisions (first choices, unforced):

- **Points given up per decision** (`ev_lost`): mean ± SE, overall and for bids and
  card play separately. It is ranked by the same shrinkage, toward the pool mean with
  **τ = 0.03** points a decision. The current players sit at 0.09 to 0.17, so
  differences of a few hundredths are the scale of interest.
- **Agrees with the analysis**: the share of decisions where the move equals the best
  move. Wilson interval.
- **Grade mix**: best / good / inaccuracy / mistake / blunder as a share of decisions.
  The colours become a validated **diverging** ramp (blue for good, grey midpoint, red
  for bad). The old ramp was green to red, which colour-blind readers can't tell apart
  and which leans on status colours.
- **Given up per hand** (sum over the hand's decisions) is the bridge to the ratings
  and the luck split.

### 3.3 AI use

From `help_events` (schema-1 records are split as they are now):

- **Hints, Review game, coach questions per hand**: counts / finished hands. A count
  is treated as Poisson, so its SE is √count / n. The coach's review write-ups follow
  from Review game clicks, so they are not counted again.
- **Undos per hand** and the moves an undo changed (with the points it saved: the
  existing `undo` block).
- **Hinted vs unhinted decisions**: mean `ev_lost` (first choice) at positions where
  a hint was shown before the move (`hint.at == position.at`) and at the rest. This
  shows whether the help is used where it helps. It is descriptive only: players ask
  for hints on hard decisions, so the two groups are not comparable as an experiment.

The ranking ("most AI use") is by total help per hand: hints + reviews + questions.

### 3.4 Luck, kept apart from skill

The existing identity, per hand:

  net = deal_value − lost_final + luck_after_deal

- `deal_value` = `pos[0].first.ev_best`: the hand's expected net with best play,
  seen from the player's first decision. This is **the luck of the deal**.
- `lost_final` = points given up by the moves that stood: **skill**.
- `luck_after_deal` = everything else: face-down cards turned, the bots' choices.

**Deal luck** = deal_value − μ_deal, where μ_deal is the pool mean of deal values in
the variant, so that a typical deal reads 0. **After-deal luck** = luck_after_deal −
μ_after, its pool mean subtracted too. **Total luck per hand** = deal luck + after-deal
luck, which averages 0 over the pool.

Centring after-deal luck was added once the code ran. The analysis models the bots as
playing well. Against the heuristic bot they don't, so luck_after_deal runs positive:
+1.37 a hand on the synthetic logs, played against the heuristic bot. Without
centring, everyone would look lucky. Results are still only comparable between
players who faced the same bot, and the page names the bot. "Luckiest / unluckiest" ranks players by mean total luck per hand
with ± SE and n. Luck is not shrunk. Shrinking it toward 0 would rank everyone near
0, and luck *is* noise; the ± already says how much of it there is. The page plots
**luck (x) against points given up per hand (y)**, one dot per player with its name.
That puts the two apart visually: right is lucky, top is skilful.

### 3.5 Rating against the bots (Elo scale)

**Choice.** Classic Elo or Glicko updated hand by hand on hand results was considered
and rejected:

1. Hand results are mostly the deal. On this data, luck's SD per hand is about 1.2
   points, against differences in skill of about 0.3. An Elo fed on results would
   mostly rate luck, and the owner asked for luck to be kept apart.
2. Matches give too few results. None of the 17 logged two-handed hands ended a
   match.
3. Sequential Elo depends on order and on an arbitrary K-factor, and moves only the
   player: the bot's rating has no reason to change.

Instead the rating is **model-based on the Elo scale, with a deviation like Glicko's
RD**:

1. The player's **edge per hand** d against the bot is estimated from skill alone,
   as their expected net with average luck:
   d_skill = (μ_net + μ_lost) − L, where L is the player's points given up per hand
   (final moves, shrunk toward μ_lost as in 3.1 with τ = 0.3), and μ_net and μ_lost
   are the pool means over graded hands. A player who gives up the pool's average is
   expected the pool's actual result. One who gives up nothing is expected μ_net +
   μ_lost, the result of perfect play against these bots.

   The first draft used d = μ_deal − L, which trusts the analysis' opinion of how the
   bot plays. That holds for the PIMC bot (on the production logs, luck after the
   deal averages +0.10 a hand) but not for the heuristic bot. Anchoring to actual
   results holds for both, and makes results rating − skill rating exactly the luck
   of section 3.4 before shrinking. One cost: with a single player in a variant,
   skill and results agree by construction, so the ratings need several players.
2. The edge becomes a **match-win probability** p(d) in a race to the match target
   (10). Hands are taken as independent, and their outcome distribution is the pool's
   per-hand net values made symmetric (each value and its negative), so the bot
   against itself is 50%, then **exponentially tilted** to mean d:
   q_i ∝ p_i·e^{θ·x_i}, θ found by bisection. p(d) is exact by dynamic programming
   over the scores (at most 10 × 10 states).
3. **Rating = 1500 + 400·log₁₀(p / (1 − p))**, p clamped to [0.001, 0.999]. **The bot
   is 1500.** A rating of 1300 means "expected to win about 24% of matches to 10
   against the bot".
4. The ± is the image of d's 90% posterior interval under the same mapping, which is
   monotone.

A **results rating** is built the same way from the shrunk *net* per hand. That is
what actually happened, luck included. It is shown beside the skill rating, and the
gap between the two is luck. It is measured against the bot each player actually
faced, which the page names (casey played the heuristic bot). The skill rating is
always on the analysis' scale, so it is comparable across opponents.

Ratings are **per variant**. Four-handed, the skill rating is the player's own
decisions with a bot partner, against the same bots.

**Rating over time**: the skill rating after each of the player's hands in time order
(cumulative, shrunk), drawn as a small line in each leaderboard row.

### 3.6 Other figures

- **Pace**: median seconds between the player's moves (the first from the hand's
  start), with the interquartile range. It includes the bots' turns and the
  animations, so it compares players with each other, not against a clock.
- **Bids against card play**: points given up per decision for each, side by side in
  the leaderboard, to show where each player's leak is.
- The **per-player cards** stay as they are, below the league.

## 4. Page layout

One self-contained page with inline CSS and no script. Charts are server-rendered SVG
with `<title>` tooltips, and every chart has a table with the same numbers.
Light/dark follows the existing tokens. Each variant gets its own section:

1. **Header tiles**: players, hands, graded decisions, and the bot's rating (1500).
2. **Leaderboard** table, sorted by skill rating: player, hands, skill rating ± with a
   dot-and-interval mark, rating trend sparkline, results rating, net per hand (shrunk,
   with raw ± n), hands won (Wilson), given up per decision (bids | play), agreement,
   luck per hand, help per hand, pace.
3. **Charts**, in a two-column grid:
   - *Ratings*: a forest plot of skill rating (filled dot, 90% interval), with the
     results rating as a hollow dot and a reference line at the bot's 1500.
   - *Following the math*: a forest plot of points given up per decision (shrunk dot,
     interval; raw mean hollow), lower is better.
   - *Luck against skill*: a scatter as in 3.4, with names as direct labels and
     reference lines at luck 0 and the pool's points given up.
   - *AI use*: horizontal stacked bars of help per hand (hints, Review game, coach:
     categorical slots 1 to 3, validated adjacent), with a legend and a table of
     hinted against unhinted decisions.
   - *Grade mix*: one diverging stacked bar per player.
4. The existing **per-player cards**.

Colours: one series colour (`--bar`, blue) for forest plots and the scatter. Players
are not coloured, since more than 3 categorical colours fail the all-pairs check;
names are direct labels instead. Categorical slots 1 to 3 go to the help kinds.
Diverging blue↔red with a grey midpoint goes to grades. Marks follow the dataviz
spec: 2px lines, dots r ≥ 4 with a 2px surface ring, hairline grid, bars ≤ 24px
with a 2px surface gap. Small figures stay visible but faded.

## 5. Tests

- `player_league` unit tests:
  - Wilson interval at known values and at 0/n and n/n.
  - The shrinkage limits: n = 0 gives the prior mean, large n gives about x̄.
  - The tilt hits its target mean.
  - p(0) = 0.5 for a symmetric distribution, so the rating is 1500. p is monotone in
    d, and the rating symmetric (r(−d) = 3000 − r(d)).
  - The race DP against a closed case: ±1 coin flips to 1 point is p.
- Thresholds: `player_stats(min_hands=…, min_decisions=…)` flips `few`, and the CLI
  flags reach the JSON.
- `player_stats` on synthetic logs gives a `league` per variant whose players match
  `players`.
- The page renders with the league, without it (old JSON) and without grades
  (`--no-grade`). The web test still serves `/players`.
- By hand: build on the production logs and synthetic logs and click through
  `/players` in the dev app, light and dark.

## 6. Docs

`README.md` (Players section), `AGENTS.md` (code map and gotchas), `docs/STATUS.md`
(this branch), in the same PR.
