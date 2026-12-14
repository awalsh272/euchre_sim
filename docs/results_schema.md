# Study results schema (version 1.3)

This page is the bid **studies'** output (`cardsim study`). Decisions from play (people in
the web app, bots and the solver's self-play), with labels for training and analytics,
are in the decision tables: [datasets.md](datasets.md).

`uv run cardsim study` (or `cardsim.analysis.study.run_study`) writes one folder per run:

```
results/<run_id>/
  manifest.json   how the run was made: rules, parameters, versions, notes
  records.csv     one row per bid decision
```

The schema version is `SCHEMA_VERSION` in
[src/cardsim/analysis/study.py](../src/cardsim/analysis/study.py) and the manifest's
`schema_version` field. It is bumped on any incompatible change to either file.

Read runs with `cardsim.analysis.query.load_run(run_id)` and `load_manifest(run_id)`.
These parse empty cells as NaN.

## Conventions

- **Options** are `clubs`, `diamonds`, `hearts`, `spades` (calling that suit as trump)
  and `pass`. In column names, `<opt>` stands for one of these, and `<suit>` for one of
  the four suits.
- **Perspective.** `ev_*` is the **bidder's net points**: points the bidder scores minus
  points the opponent scores in that hand. For a suit, `p_make`, `p_march`, `p_euchred`
  and `tricks` describe the bidder as caller. For `pass` they describe the **dealer** as
  caller.
- **Estimates.** Every value is a mean over `n_worlds` worlds (uniform deals of the cards
  the bidder cannot see), each solved double-dummy. `*_se_*` is the standard error of
  that mean, or 0 when every world was enumerated (`world_mode = "exhaustive"`). Options
  in one row share the same worlds, so their differences are less noisy than the
  separate standard errors suggest.
- **Units.** Points under the run's scoring rules (house rules: +1 make, +2 march, −2
  euchred); probabilities in [0, 1]; tricks out of 12.

## manifest.json

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | str | Layout version (`"1.3"`: adds four-handed studies (below) and `StudySpec.game`; the two-handed layout is unchanged from `"1.2"`; `"1.1"` runs have no `suit_rule` or `linear_suit` and used `suit_strength`; `"1.0"` runs also have no `heuristic_rule`). |
| `run_id` | str | Folder name. The default is `<UTC time>_bid_n<deals>_w<samples>_s<seed>_<pass_mode>`. |
| `kind` | str | `"bid_study"`. |
| `created_at` | str | ISO-8601 UTC time the run finished. |
| `game` | str | Registry name: `"two_handed_euchre"` (this section) or `"four_handed_euchre"` (see "Four-handed studies"). Missing means two-handed. Runs of different games are never pooled. |
| `config` | object | Every rule option (`TwoHandedEuchreConfig` fields), with defaults filled in. |
| `config_path` | str or null | TOML file the rules came from, if any (for reference only; `config` is authoritative). |
| `heuristic_rule` | str | The rule `HeuristicAgent` used for `heuristic_action` (`HeuristicAgent(suit_rule=...).rule_name`, e.g. `"count>=11 in the linear suit"`; 1.1 runs: `"count>=11 in the suit_strength suit"`). Added in 1.1; the dashboard reads a missing value as `"suit_strength>=6"` and pools only runs with the same rule. |
| `n_deals` | int | Deals evaluated. |
| `seed` | int | Base seed. Deal *i* and its evaluations use `seed + i`. |
| `n_samples` | int | Worlds sampled per decision. |
| `mode` | str | PIMC world mode requested: `auto`, `sample` or `exhaustive`. |
| `max_exhaustive` | int | World count up to which `auto` enumerates. |
| `pass_mode` | str | Dealer model for valuing a pass: `heuristic`, `omniscient` or `nested` (see README). |
| `suit_rule` | str | Suit rule of `HeuristicAgent` and of the `heuristic` dealer: `linear` (default since 1.2, 2026-12-06) or `strength` (`suit_strength`). Missing before 1.2, where it was `strength`: those runs' `ev_pass` assumed a `suit_strength` dealer, about 0.025 more generous to passing. |
| `nested_samples` | int | Inner worlds per outer world for `nested` (unused otherwise). |
| `backend` | str | Double-dummy solver: `numba` or `python`. |
| `workers` | int | Worker processes. Results do not depend on it. |
| `n_records` | int | Rows in `records.csv` (2 × `n_deals`). |
| `elapsed_seconds` | float | Wall time of the evaluation. |
| `cardsim_version` | str | Package version. |
| `git_sha` | str or null | Commit of the code that ran. |
| `git_dirty` | bool or null | Whether tracked files had uncommitted changes (if true, `git_sha` alone does not reproduce the run). |
| `python_version`, `numpy_version`, `pandas_version`, `numba_version` | str | Environment. |
| `notes` | list of str | Known biases of the evaluation (pass model, strategy fusion, no inference from actions). |
| `columns` | list of str | Column names of `records.csv`, in order. |

## records.csv

Each deal gives two rows: `decision_role = "non_dealer"` and `"dealer_stuck"`. Both are
evaluated on every deal, whatever the non-dealer would have done, so each role is an
unbiased sample of deals.

### Identity

| Column | Type | Meaning |
|---|---|---|
| `deal_index` | int | 0-based index of the deal in the run. |
| `seed` | int | Seed of the deal (`manifest.seed + deal_index`); also seeds the evaluation. |
| `decision_role` | str | `non_dealer` (may call or pass) or `dealer_stuck` (must call after a pass). |
| `dealer` | int | Dealer seat (0 or 1). |
| `player` | int | Bidder seat. |

### Visible cards and features

Features use only cards the bidder can see: their hand, their face-up cards and the
opponent's face-up cards.

| Column | Type | Meaning |
|---|---|---|
| `hand` | str | Bidder's 4 hand cards, space-separated, ordered by card id (e.g. `9C JD JH AH`). Ranks `9 T J Q K A`, suits `C D H S`. |
| `up` | str | Bidder's 4 face-up cards. |
| `opp_up` | str | Opponent's 4 face-up cards. |
| `trumps_<suit>` | int | Bidder's visible cards that would be trump if `<suit>` were called (bowers included), 0–8. |
| `right_<suit>` | 0/1 | Bidder holds the right bower (J of `<suit>`) among visible cards. |
| `left_<suit>` | 0/1 | Bidder holds the left bower (J of the same colour). |
| `off_aces_<suit>` | int | Bidder's visible aces outside `<suit>` as trump. |
| `opp_trumps_<suit>` | int | Trumps among the opponent's face-up cards. |
| `strength_<suit>` | float | `suit_strength` heuristic score for `<suit>` as trump (higher is better). |
| `best_strength_suit` | str | Suit with the highest `strength_<suit>`. |
| `best_strength` | float | That score. |
| `linear_suit` | str | The linear suit rule's pick for this role (`agents.pick_suit`, `SUIT_RULE_WEIGHTS`). Added in 1.2. |
| `heuristic_action` | str | What `HeuristicAgent` would bid, as of the run (the manifest's `heuristic_rule`). Since 1.2: the suit of the manifest's `suit_rule` (`linear_suit` by default) if its `call_count` is at least 11, else `pass`. In 1.1 runs: `best_strength_suit` if its `call_count` is at least 11, else `pass`. In 1.0 runs: `best_strength_suit` if `best_strength >= 6.0`, else `pass`. The stuck dealer always calls the rule's suit. |

### Option values

Repeated for each `<opt>` in `clubs, diamonds, hearts, spades, pass`. All `*_pass`
columns are empty (NaN) on `dealer_stuck` rows.

| Column | Type | Meaning |
|---|---|---|
| `ev_<opt>` | float | Mean bidder net points. |
| `ev_se_<opt>` | float | Its standard error. |
| `p_make_<opt>` | float | P(the caller takes ≥ `tricks_to_make` tricks). |
| `p_make_se_<opt>` | float | Standard error. |
| `p_march_<opt>` | float | P(the caller takes all 12). |
| `p_march_se_<opt>` | float | Standard error. |
| `p_euchred_<opt>` | float | P(the caller is euchred) = 1 − `p_make_<opt>` (both are 0 for a hand voided when the dealer may also pass, i.e. `stick_the_dealer = false`). |
| `p_euchred_se_<opt>` | float | Standard error. |
| `tricks_<opt>` | float | Mean tricks taken by the caller. |

### Decision summary

| Column | Type | Meaning |
|---|---|---|
| `best_action` | str | Option with the highest `ev_<opt>` (ties go to the earlier option in the list above). Never `pass` for `dealer_stuck`. |
| `best_ev` | float | `ev_<best_action>`. |
| `best_call` | str | Suit with the highest `ev_<suit>` (pass excluded). |
| `best_call_ev` | float | `ev_<best_call>`. |
| `n_worlds` | int | Worlds evaluated for this decision. |
| `world_mode` | str | `sample` or `exhaustive`. |

## Querying

```python
from cardsim.analysis import query

df = query.load_run("pilot_2k_w200")
nd = query.apply_filters(df, decision_role="non_dealer", best_strength=(6.0, None))
query.call_success_rate(df, "best_call", decision_role="non_dealer", trumps_hearts=(3, None))
```

Filter values: a scalar means equality, `(low, high)` an inclusive range (`None` =
open), a list or set membership, and a callable a custom mask. See the
[query module](../src/cardsim/analysis/query.py) docstring.

## Four-handed studies

`cardsim study --config configs/four_handed_euchre.toml` (or `StudySpec(game=
"four_handed_euchre")`) writes the same two files with a different records layout. Written
by [src/cardsim/analysis/four_handed/study.py](../src/cardsim/analysis/four_handed/study.py).

### manifest.json

Every field above, with these differences: `game` is `"four_handed_euchre"`; `config`
holds `FourHandedEuchreConfig`; `pass_mode` is `heuristic` (the only mode: every bid after
a pass is `HeuristicAgent`'s, the bidder's later turns included); `suit_rule`,
`mode`, `max_exhaustive` and `nested_samples` are recorded but unused; `n_records` is
8 × `n_deals`. Added:

| Field | Type | Meaning |
|---|---|---|
| `heuristic_rule` | str | `HeuristicAgent`'s thresholds, e.g. `"order up at bid_count>=12, call at >=11, alone at >=17 with the right bower"`. |
| `worlds` | str | How the hidden hands are drawn: `"uniform"` (no inference from earlier passes). Runs with other world models are compared with uniform ones, never pooled with them. |
| `roles` | list of str | The decision roles, in bidding order. |

### records.csv

Each deal gives eight rows, one per `decision_role`: `r1_seat1`, `r1_seat2`, `r1_seat3`,
`r1_dealer` (round 1, seat 1 sits left of the dealer and seat 2 is the dealer's partner),
then `r2_seat1`, `r2_seat2`, `r2_seat3`, `r2_dealer_stuck` (round 2). Each role is reached
by making every earlier seat pass, whatever it holds, so every role sees random hands.
Each row's evaluation uses the deal's seed. Without stick-the-dealer the last role may
pass.

| Column | Type | Meaning |
|---|---|---|
| `deal_index`, `seed` | int | As above. |
| `decision_role` | str | One of the eight roles. |
| `round` | int | 1 or 2. |
| `position` | int | Seats after the dealer: 1, 2, 3, or 4 for the dealer. |
| `dealer`, `player` | int | Dealer and bidder seats (0–3; 0 and 2 are partners). |
| `reached` | 0/1 | 1 when every earlier seat's `HeuristicAgent` bid is a pass: the rows a table of heuristic bots reaches. |
| `hand` | str | Bidder's 5 cards. |
| `upcard`, `up_suit` | str | The turned-up card and its suit. |
| `trumps_<suit>`, `right_<suit>`, `left_<suit>`, `off_aces_<suit>` | int | As in two-handed, for the bidder's 5 cards. |
| `count_<suit>` | int | `hand_count(hand, suit)`: the point count without round-1 adjustments. |
| `bid_suit` | str | The suit the heuristic would name: the upcard's in round 1; in round 2 the other suit with the highest `count_<suit>` (ties to the lower suit). |
| `bid_count` | int | `bid_count(state, player, bid_suit)`: the count with round-1 adjustments (who gets the upcard; the dealer counts the hand after picking up and discarding). |
| `bid_right` | 0/1 | The bidder holds the right bower of `bid_suit` (the dealer in round 1: counting the upcard). |
| `heuristic_action` | str | `HeuristicAgent`'s bid (an option name below). |

Option values, for each `<opt>` in `order_up`, `order_up_alone`, `<suit>`,
`<suit>_alone` (each of `clubs`, `diamonds`, `hearts`, `spades`) and `pass`; NaN where the
option is not legal (round-1 rows have only `order_up*` and `pass`, round-2 rows the
three other suits, the stuck dealer no `pass`):

| Column | Type | Meaning |
|---|---|---|
| `ev_<opt>`, `ev_se_<opt>` | float | Mean net points of the bidder's **side** (positive when the partnership gains), and SE. |
| `p_make_<opt>`, `p_march_<opt>`, `p_euchred_<opt>` (+ `_se_`) | float | Of whichever side makes trump (for `pass`: the side that names trump later; 0 if nobody does). |
| `p_win_<opt>` (+ `_se_`) | float | P(the bidder's side scores the hand). |
| `tricks_<opt>` | float | Mean tricks of the making side, out of 5. |

Decision summary: `best_action` (highest `ev_<opt>`, ties to the lower action number),
`best_ev`, `best_call` (best option other than `pass`), `best_call_ev`, `n_worlds`,
`world_mode` (`sample`).
