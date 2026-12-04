# Prior work: euchre analysis, and turning solver output into player rules

A short web survey (December 2026) for the cardsim call/pass and suit-choice rule work.
Every claim links to its source. Sources range from peer-reviewed papers to hobby blogs and
student projects, and each entry says which kind it is.

**Bottom line:** I found no published computer analysis of our two-handed variant (four
face-down and four face-up stacks plus a four-card hand). Four-handed euchre has only hobbyist
statistics and student AI projects, and none of them gives make or euchre rates by hand
feature. The closest methodological precedents come from skat and bridge (hand evaluators
fitted to double-dummy labels) and from poker (equilibrium strategies distilled into shallow
trees and charts).

## 1. Euchre

### Two-handed euchre
- The stack variant is documented as a set of rules: four face-down cards, four face-up cards
  on top, a card under a played face-up card is turned over
  ([euchre.com](https://euchre.com/blog/two-handed-euchre/)). Other two-handed versions deal
  two five-card hands or use a dummy
  ([Wikipedia: Euchre variants](https://www.wikipedia.org/wiki/Euchre_variants)). I found no
  strategy analysis, simulation or call statistics for any two-handed version. **cardsim's
  numbers appear to be new.**

### Four-handed euchre: hobbyist statistics
- **World of Card Games: who calls trump.** 129,164 hands observed on the site: 59,552 at
  bot-only tables and 69,612 at tables with humans. Four-handed, two calling rounds. Share of
  hands in which each seat called: the dealer ordered up 27% (bots 24%, humans 30%), the
  second seat 15%, the first and third seats 4-5%
  ([part I](https://worldofcardgames.com/euchre-card-game-consider-statistics)). Per
  opportunity, the dealer orders up 36% of the time (bots 31%, humans 41%), and the first seat
  calls in round two 45% of the time. Tables without stick-the-dealer are excluded, and the
  dealer is stuck in only 8% of hands
  ([part II](https://worldofcardgames.com/euchre-card-game-consider-more-statistics)). There
  are no make or euchre outcomes.
- **World of Card Games: when the dealer should order up.** The site's bots were changed to
  always order up when that gives the dealer three trumps. The site tested the change on
  10,000 hands, old rule against new, **on the same shuffled decks**. The score differed in
  1,178 hands, and the author puts the gain at about 7 more hands won per 100 dealt
  ([source](https://worldofcardgames.com/euchre-card-game-when-to-call-up-card-dealer)).
- **Euchre Universe blog: a point count.** A simulator (10,000 games, using a nonstandard
  must-win-the-trick rule) recorded how often each card won a trick. Those rates, divided by
  10, became card points: right bower 10, left bower about 7, trump ace about 6, trump king
  about 5. The author set **21 points as the lowest hand that makes about 2 times in 3 when
  ordered up**, with the partner counted for one trick
  ([2006 post](https://euchreuniverse.blogspot.com/2006/02/more-on-points_04.html)). A
  400-hand follow-up found that the dealing team scores 67-80% of the time depending on the
  upcard, and 78% when the upcard is a bower
  ([2007 post](https://euchreuniverse.blogspot.com/2007/02/more-euchre-math-to-make-you-feel.html)).
- **Rule of thumb in strategy guides:** call when you are about 70-75% confident of three
  tricks ([rarepike](https://rarepike.com/euchre/scoring-rules/)). This is not measured.

### Euchre AI work
- **Nord, Earlham College capstone (2024).** It studies the calling phase specifically. Its
  agents are random, rule-based (call any suit you hold three or more of) and MCTS with
  determinization, built on Pugh's RLCard extension. Each pairing played 10,000 hands
  ([paper PDF](https://portfolios.cs.earlham.edu/wp-content/uploads/2024/05/Capsone-August-final.pdf)).
  It reports net scores between pairings, not EV by hand feature. It also cites earlier
  student theses that compare rule-based, random and RL play agents. In those theses, simple
  rule followers often beat learned agents (same PDF, section 2).
- **Pugh: Deep Q-learning and NFSP for euchre play**, as cited by Nord
  ([PDF](https://portfolios.cs.earlham.edu/wp-content/uploads/2024/05/Capsone-August-final.pdf)).
  Euchre is also implemented in [OpenSpiel](https://raw.github.com/deepmind/open_spiel/master/docs/games.md)
  and in the [Valet testbed (Goadrich et al., 2026)](https://arxiv.org/html/2603.03252), which
  plays it with stick-the-dealer and a 10-determinization MCTS. Neither analyses calling.
- **Stanford AA228 report on Somerset**, a trick-taking game related to euchre: Q-learning
  ([PDF](https://web.stanford.edu/class/aa228/reports/2019/final111.pdf)). It has no euchre
  bidding numbers.

### PIMC in trick-taking games (method background)
- Long, Sturtevant, Buro and Furtak (AAAI 2010) explain why PIMC (perfect-information Monte
  Carlo) succeeds in bridge and skat despite **strategy fusion**: PIMC plays a different
  strategy in each sampled world, which a real player cannot do. Three game-tree properties
  predict how large the error is: leaf correlation, bias and disambiguation
  ([paper](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)). EPIMC (Arjonilla,
  Saffidine and Cazenave, 2024) postpones the perfect-information evaluation to reduce strategy
  fusion ([arXiv 2408.02380](https://pdf.arxiv.org/pdf/2408.02380)).
- Pavlicek compared double-dummy results with actual play at major team events. Real
  declarers did slightly better than double dummy, except at the slam level
  ([rpbridge 8J45](https://www.rpbridge.net/8j45.htm)). Double-dummy labels are therefore a
  usable, if biased, proxy for real play.

## 2. How other games turn analysis into player guidance

### Skat bidding: the closest analogue to our study
- Keller and Kupferschmid (2008) bid with **k-nearest neighbours over hands labelled by
  double-dummy solver results**. Buro, Long, Furtak and Sturtevant (IJCAI 2009) replaced that
  with a **generalized linear evaluator** (GLEM) fitted to labelled hands, and later logistic
  regression for P(win)
  ([IJCAI 2009](https://ijcai.org/proceedings/2009/236),
  [paper PDF](https://cs.du.edu/~sturtevant/papers/skat.pdf)).
- Rebstock, Solinas and Buro (2019) train bidding networks on human data and add an explicit
  **aggressiveness knob**. Declarations are chosen by expected value
  ([arXiv 1905.10907](https://arxiv.org/pdf/1905.10907)).
- Skat bidding has the same structure as cardsim's: per-hand solver labels, visible-card
  features, a linear model. The difference is that these evaluators are written for programs,
  not for people.

### Bridge: point counts checked against double dummy
- 4-3-2-1 high-card points (HCP) **statistically undervalues aces and tens**. A "computer"
  scale (ace 4.5, king 3, queen 1.5, jack 0.75) and the Four Aces 3-2-1-½ count both raise the
  ace's weight ([Wikipedia: Hand evaluation](https://www.wikipedia.org/wiki/Hand_evaluation)).
  A regression on the GIB double-dummy database found that it **undervalues trump honours and
  aces** and overvalues shortness
  ([BBO forum analysis](https://www.bridgebase.com/forums/topic/32125-hand-evaluation-for-suit-contracts-investigated/)).
- Pavlicek scored six point-count methods on **10,485,760 double-dummy-solved deals**. For
  each method he found the point threshold at which a contract pays, measured in IMPs gained
  against a safe partscore. One example: game in spades needs 26 Goren points, 25 Karpin or
  27 Zar ([rpbridge AC01](https://rpbridge.net/ac01.htm)). Each count is presented as
  "bid X at N points", together with the measured gain at the threshold.
- Thomas Andrews fitted trick-taking values per holding from Ginsberg's double-dummy library
  ("Binky points"). He also listed double-dummy biases, for example that queens are
  undervalued because the solver always guesses a finesse right
  ([valuations](https://bridge.thomasoandrews.com/valuations),
  [additive](https://bridge.thomasoandrews.com/valuations/additive.html)).
- Accuracy is modest. In a Berkeley undergraduate study on Ginsberg's library, the
  correlations of distribution points and of losers with double-dummy tricks were only about
  0.29 and -0.2 ([Zhang](https://www.stat.berkeley.edu/~aldous/Research/Ugrad/Z_Zhang_project.pdf)).

### Poker: charts, groups and distilled trees
- **Point formula into groups:** the Chen formula scores a starting hand (high card, pair,
  suited, gap) to sort it into Sklansky-Malmuth's eight groups
  ([Chen formula](https://thepokerbank.com/strategy/basic/starting-hand-selection/chen-formula),
  [Sklansky groups](https://www.thepokerbank.com/strategy/basic/starting-hand-selection/sklansky-groups/)).
- **Charts from solvers:** preflop charts are grids of the 169 starting hands coloured by
  action. Simplification tools round mixed solver frequencies to 0% (0-33%), 50% (34-66%) or
  100% (67-100%) ([PokerNews on Jurojin](https://www.pokernews.com/strategy/simplify-gto-strategy-free-bet-range-builder-by-jurojin-49668.htm)).
  Coaches describe simplified charts as losing only a little EV, but I found no published
  figure for that loss ([GTO charts](https://www.pokerskill.com/charts/gto/)).
- **Distilled trees:** Ganzfried and Yusuf fit decision trees of depth 3-20 to Nash
  strategies of a small poker game. Error falls as the tree gets deeper while the node count
  grows exponentially. From a depth-4 tree they read off plain-language rules such as an
  "80-20 rule" and an "all-in rule"
  ([arXiv 1612.06340](https://arxiv.org/abs/1612.06340)). Later work fits optimal
  classification trees to CFR self-play in no-limit hold'em, for human study
  ([Machine Learning, 2022](https://link.springer.com/10.1007/s10994-022-06179-8)). Soemers et
  al. distil self-play policies into decision trees across 43 board games
  ([Inf. Sci. 2023](https://repository.essex.ac.uk/34483/)).

## 3. What this means for cardsim

1. **Publish a point count with a calibrated threshold, in Pavlicek's format.** Fit the
   linear "points" count to `ev_best_call - ev_pass` (or a logistic model for P(call best)),
   then round to small integer weights a player can add up: bowers, other trumps, off-suit
   aces, minus the opponent's face-up trumps. State it as "call at N or more". Report the EV
   gained or lost at each total, as AC01 reports IMPs at each threshold. Euchre Universe's
   "21 points ≈ makes 2 in 3" is the same idea without the EV accounting.
2. **Give off-suit aces a separate defensive weight.** Our data show that aces raise the value
   of passing faster than the value of calling. Bridge evaluators split offensive and
   defensive value, and double-dummy studies agree that 4-3-2-1 undervalues aces. Either give
   aces a *negative* weight in the call count (they are worth more on defence) or express the
   rule as "offence points − defence points ≥ k". Check whether the apparent undervaluing of
   aces is just this sign effect.
3. **Make a preflop-style chart.** Draw a grid of trump count × bower holding (and possibly
   the opponent's face-up trumps), with each cell coloured by mean gain and labelled with n.
   Round cells as the poker tools do: call if P(call best) ≥ 0.67, pass if ≤ 0.33, otherwise
   "close, see the count". The 3-trump row (0.29-0.51 by bower) is the natural "close" band.
   Do the same for suit choice: a small table of when to prefer the second-best suit over
   `suit_strength`'s pick.
4. **Use shallow trees as a check, not as the product.** Following Ganzfried and Yusuf, fit
   trees of depth 1-4 and plot EV lost against the number of leaves. Then choose the
   simplest rule at the knee of that curve, and phrase its splits as "if ... then" cards.
   Present whichever of the point count or the tree loses less EV for the same memory
   burden.
5. **Score rules by EV lost on held-out deals, compared in pairs.** Rank rules by EV lost
   rather than agreement with `best_action`, on deals not used for fitting. Compare rules on
   the same deals, as World of Card Games did with its same-deck test. Because the winner's
   curse inflates every rule's loss by the same amount, quote differences between rules
   rather than absolute losses.
6. **Report a cautious and an aggressive version, and validate both in real play.** Strategy
   fusion and double-dummy play mean the threshold may move under real play (Long et al.;
   Pavlicek 8J45). Like Rebstock et al.'s aggressiveness knob, publish the count with a ±1
   threshold. Then play full games with cardsim's own PIMC player to confirm which version
   wins.

## 4. Directly comparable numbers

| cardsim (pilot_2k_w200, non-dealer unless noted) | Prior figure | Comparable? |
|---|---|---|
| Break-even P(make) ≈ 2/3 (make +1, euchred −2) | Euchre Universe: 21 points means a hand makes about 2 times in 3 ([link](https://euchreuniverse.blogspot.com/2006/02/more-on-points_04.html)); guides say call at 70-75% confidence ([link](https://rarepike.com/euchre/scoring-rules/)) | Yes. The same +1/−2 scoring gives the same 2/3 break-even. |
| Calling is best on 54% of hands; the line is at about 3 visible trumps (P(call best) 0.42 at 3, 0.75 at 4) | World of Card Games bots: dealer orders up whenever that gives 3 trumps, about +7 hands per 100 ([link](https://worldofcardgames.com/euchre-card-game-when-to-call-up-card-dealer)); Nord's rule agent calls with 3 or more of a suit ([link](https://portfolios.cs.earlham.edu/wp-content/uploads/2024/05/Capsone-August-final.pdf)) | Loosely. Three trumps out of 5 cards in the four-handed game, against three of our eight visible cards. |
| Call rate 54% (one chance, two players) | Four-handed call rate per chance: dealer upcard 36% (bots 31%, humans 41%), first seat in round 2 45% ([link](https://worldofcardgames.com/euchre-card-game-consider-more-statistics)) | Weakly. Different seats, a partner, and observed rather than optimal play. |
| Stuck dealer: best call EV −0.05, P(make) 0.65 | Four-handed: the dealer is stuck in 8% of hands; no EV published ([link](https://worldofcardgames.com/euchre-card-game-consider-more-statistics)) | No published EV to compare. |
| Off-suit aces look undervalued and raise ev_pass | Bridge: 4-3-2-1 undervalues aces ([Wikipedia](https://www.wikipedia.org/wiki/Hand_evaluation), [BBO](https://www.bridgebase.com/forums/topic/32125-hand-evaluation-for-suit-contracts-investigated/)) | Qualitatively. Different game, same direction. |
| suit_strength picks the best suit about 75% of the time | None found | — |
