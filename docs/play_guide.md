# Card-play guide for two-handed euchre

Three rules for leading, one habit for following, and a correction for reading the
opponent. Each is measured by playing whole hands out from each player's own view (no
peeking), paired deal by deal against the built-in heuristic player. Method, tables and
caveats: [findings/play_rules.md](findings/play_rules.md). The rules are
`RulePlayAgent` in `cardsim.games.euchre.two_handed.agents` (`cardsim play-web --bot rules`).

Words used below:

- A **boss** is a card nothing you cannot see can beat: the right bower, the left bower
  once the right is gone, an off-suit ace, a king once that ace is played.
- A **covered stack** is a face-up card with its face-down card still under it. Playing
  it turns that card up for both players.

## Leading

Lead trump only in two cases; otherwise lead off-suit.

1. **Lead trump when you hold two boss trumps** (say both bowers), as caller or defender,
   while the opponent's hand may still hold a trump. Lead the highest.
2. **As caller, lead trump with the top trump and one more trump.** Holding the highest
   trump left and at least one other trump, lead the highest.
3. **Otherwise lead off-suit, but not into the opponent's face-up cards.** Choose the
   off-suit card to lead in this order:
   1. a suit where the opponent shows **no higher face-up card** (do not lead a queen
      into their face-up king or ace);
   2. a card from a **covered stack** (you get to see the card under it, and it becomes
      playable);
   3. the **lowest** such card. Your off-suit bosses can wait.

Keep your trumps otherwise: do not lead a single top trump, and as defender do not lead
trump without two bosses.

| Rule | Gain per deal (net points, either seat) |
|---|---|
| All three rules, over the heuristic's play | **+0.35 ± 0.005** (against PIMC: +0.35 ± 0.02) |
| Lead off-suit (rule 3), of which: | most of it |
| · not into a higher face-up card | +0.25 ± 0.005 |
| · from a covered stack first | +0.02 ± 0.004 |
| As caller, lead trump with the top trump and one more (rule 2) | +0.024 ± 0.003 |
| Lead trump with two boss trumps (rule 1) | +0.008 ± 0.001 |

The two trump rules only pay as *exceptions* to rule 3: the heuristic already leads its
top trump whenever it holds it, which is the habit rule 3 replaces.

## Following

- **Follow suit and win as cheaply as you can; if you cannot win, throw your lowest
  card.** The solver agrees 97% of the time when you can win.
- **Void in the suit led: trump in with your cheapest winning trump.** Holding back a
  lone trump, or throwing from your shortest suit to make a void, both measured worse.
- **When you cannot win, throw your lowest card, keeping trumps and bosses.** Prefer a
  covered stack between equal cards.

## Reading the opponent

The cards you cannot see are the opponent's hand and every face-down card, yours
included. If they could be anywhere, the chance the opponent's **hand** holds a trump is
the uniform figure below. But a bid tells you more:

- **After they call (or were stuck and had to), assume one more unseen trump than
  there is.** A caller's hand holds about 0.3 more trumps than the uniform figure early
  in the hand (+0.47 in tricks 1–3), and each unseen trump is about 2.8 times as likely
  to be in their hand as an ordinary unseen card.
- **If they passed**, read the uniform figure as slightly low (weight 1.3).
- **If they never bid** (you called as non-dealer), read it as slightly high (weight 0.84).

Chance the opponent's hand holds at least one trump:

| Their hand | Unseen cards they could hold | Unseen trumps | Uniform | After they called | If they never bid |
|---|---|---|---|---|---|
| 4 cards | 12 | 1 | 33% | 58% | 30% |
| 4 cards | 12 | 2 | 58% | 83% | 53% |
| 4 cards | 12 | 3 | 75% | 93% | 70% |
| 4 cards | 8 | 1 | 50% | 74% | 46% |
| 4 cards | 8 | 2 | 79% | 94% | 75% |
| 2 cards | 6 | 1 | 33% | 58% | 30% |
| 1 card | 4 | 1 | 25% | 48% | 22% |

A suit the opponent has failed to follow is not in their hand (their face-down cards
may still hold it), so leave it out of "unseen cards they could hold".

## What this guide does not cover yet

- Against the PIMC bot the three rules gain as much as against the heuristic (+0.35 ±
  0.02 per deal, 54% of what PIMC's own play gains); which parts matter most against a
  strong player is not yet measured.
- The bots themselves do not yet use the bid correction when they guess your hand.
