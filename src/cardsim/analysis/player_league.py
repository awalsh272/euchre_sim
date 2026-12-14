"""The league: players compared within a variant, for small samples.

:func:`league` turns :func:`cardsim.analysis.players.player_stats` entries into one
table per variant. The methods are argued in ``docs/player_analytics_plan.md``:

* **Shrunk rankings.** Means are pulled toward the pool of every player's hands with a
  normal-normal posterior (:func:`shrink`, prior spread :data:`TAU_NET` points a hand,
  :data:`TAU_DECISION` points a decision), so a 3-hand player cannot top a table by
  luck. Rates carry a **Wilson** interval (:func:`wilson`).
* **Luck apart from skill.** Per hand, ``net = deal_value - lost_final +
  luck_after_deal``. Luck is the deal's value against the pool's mean deal plus the
  luck after the deal against the pool's mean, so it averages 0 over the pool.
* **Ratings against the bot on the Elo scale.** A player's edge per hand (skill: the
  pool's mean net plus the pool's mean points given up, minus the player's, i.e. their
  expected net with average luck; results: net points) becomes a match-win
  probability in a race to the target (:func:`match_win_prob`: the pool's hand outcomes,
  made symmetric and tilted to the edge), then ``1500 + 400 log10(p / (1 - p))``
  (:func:`elo`). The bot is :data:`BOT_RATING`; the ± is the edge's 90% interval mapped
  the same way.
"""

from __future__ import annotations

import math
from collections import defaultdict
from functools import cache
from typing import Any

from cardsim.analysis.players import _mean

__all__ = [
    "BOT_RATING",
    "TAU_DECISION",
    "TAU_NET",
    "elo",
    "league",
    "match_win_prob",
    "shrink",
    "tilt",
    "wilson",
]

BOT_RATING = 1500
"""int: The bot's rating: a player who plays like the analysis is rated this."""

TAU_NET = 0.3
"""float: Prior SD of true per-hand edge (points a hand) between players."""

TAU_DECISION = 0.03
"""float: Prior SD of true points given up per decision between players."""

PRIOR_HANDS = 10
"""int: Strength of the Beta prior (in hands) when ranking rates."""

Z90 = 1.6449
"""float: Normal quantile for a two-sided 90% interval."""

P_CLAMP = 1e-4
"""float: Match-win probabilities are clamped to [P_CLAMP, 1 - P_CLAMP] for :func:`elo`."""

TARGET = 10
"""int: Match target when a hand record does not say."""

DEFAULT_OUTCOMES = {1: 0.30, 2: 0.15, 4: 0.05}
"""dict: Hand outcomes (points, probability for one side) when the pool has none."""


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Return the Wilson score interval of a rate.

    Parameters
    ----------
    k, n : int
        Successes and trials.
    z : float, default 1.96
        Normal quantile (1.96: 95%).

    Returns
    -------
    tuple of float or None
        ``(low, high)``, or ``None`` when ``n`` is 0.
    """
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def shrink(mean: float | None, n: int, sigma2: float, mu: float, tau: float) -> tuple[float, float]:
    """Return the normal-normal posterior mean and SD of a player's true mean.

    Parameters
    ----------
    mean : float or None
        The player's sample mean (ignored when ``n`` is 0).
    n : int
        Sample size.
    sigma2 : float
        Variance of one observation (pooled within players).
    mu, tau : float
        Prior mean (the pool's) and prior SD (the spread of true means).

    Returns
    -------
    tuple of float
        ``(posterior mean, posterior SD)``.
    """
    prec = 1 / (tau * tau) + (n / sigma2 if n > 0 and mean is not None else 0.0)
    num = mu / (tau * tau) + (n * mean / sigma2 if n > 0 and mean is not None else 0.0)
    return num / prec, math.sqrt(1 / prec)


def tilt(outcomes: dict[float, float], d: float) -> dict[float, float]:
    """Exponentially tilt an outcome distribution to mean ``d``.

    ``q(x) ∝ p(x) exp(θ x)``, with θ found by bisection. ``d`` is clamped just inside
    the outcomes' range.

    Parameters
    ----------
    outcomes : dict
        Outcome -> probability (both signs present).
    d : float
        The mean wanted.

    Returns
    -------
    dict
        Outcome -> tilted probability.
    """
    xs = sorted(outcomes)
    lo_x, hi_x = xs[0], xs[-1]
    d = min(max(d, lo_x + 1e-3 * (hi_x - lo_x)), hi_x - 1e-3 * (hi_x - lo_x))

    def dist(theta: float) -> dict[float, float]:
        m = max(theta * x for x in xs)
        w = {x: outcomes[x] * math.exp(theta * x - m) for x in xs}
        s = sum(w.values())
        return {x: v / s for x, v in w.items()}

    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(x * p for x, p in dist(mid).items()) < d:
            lo = mid
        else:
            hi = mid
    return dist((lo + hi) / 2)


def match_win_prob(d: float, outcomes: dict[float, float], target: int = TARGET) -> float:
    """Return the chance of winning a match to ``target`` from 0-0 with edge ``d`` a hand.

    Hands are independent; each is drawn from ``outcomes`` tilted to mean ``d``
    (:func:`tilt`): a positive outcome is points to the player, a negative one points to
    the bot. Exact, by dynamic programming over the scores.

    Parameters
    ----------
    d : float
        Expected net points a hand for the player.
    outcomes : dict
        Outcome (nonzero points) -> probability, mean 0 for an even match.
    target : int, default 10
        Points to win.

    Returns
    -------
    float
        Match-win probability.
    """
    q = tuple(tilt(outcomes, d).items())

    @cache
    def p(a: int, b: int) -> float:
        total = 0.0
        for x, w in q:
            if x > 0:
                total += w * (1.0 if a + x >= target else p(int(a + x), b))
            else:
                total += w * (0.0 if b - x >= target else p(a, int(b - x)))
        return total

    return p(0, 0)


def elo(p: float) -> float:
    """Return the Elo rating that expects to win a share ``p`` against :data:`BOT_RATING`.

    Parameters
    ----------
    p : float
        Expected score against the bot, clamped to [:data:`P_CLAMP`, 1 - :data:`P_CLAMP`]
        (ratings 1500 ± 1600).

    Returns
    -------
    float
        ``BOT_RATING + 400 log10(p / (1 - p))``.
    """
    p = min(max(p, P_CLAMP), 1 - P_CLAMP)
    return BOT_RATING + 400 * math.log10(p / (1 - p))


# ------------------------------------------------------------------ the league
def _outcomes(nets: list[float]) -> dict[float, float]:
    """Return the pool's nonzero hand results, made symmetric (each value and its negative)."""
    counts: dict[float, float] = defaultdict(float)
    for x in nets:
        if x:
            counts[abs(x)] += 1
    if not counts:
        counts = defaultdict(float, DEFAULT_OUTCOMES)
    total = 2 * sum(counts.values())
    out = {}
    for x, c in counts.items():
        out[x] = c / total
        out[-x] = c / total
    return out


def _pooled_var(groups: list[list[float]], fallback: float = 1.0) -> float:
    """Within-group variance pooled over groups (``fallback`` without 2+ in any group)."""
    ss = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups if len(g) > 1)
    df = sum(len(g) - 1 for g in groups if len(g) > 1)
    if df > 0 and ss > 0:
        return ss / df
    flat = [x for g in groups for x in g]
    if len(flat) > 1:
        m = sum(flat) / len(flat)
        v = sum((x - m) ** 2 for x in flat) / (len(flat) - 1)
        if v > 0:
            return v
    return fallback


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


def _rating(
    values: list[float], sigma2: float, mu: float, outcomes: dict[float, float], target: int,
    offset: float = 0.0, sign: float = 1.0,
) -> dict[str, Any]:  # fmt: skip
    """Edge ``offset + sign x`` (shrunk per-hand mean) and its rating with a 90% interval."""
    n = len(values)
    mean = sum(values) / n if n else None
    post, sd = shrink(mean, n, sigma2, mu, TAU_NET)
    edge = offset + sign * post
    lo, hi = edge - Z90 * sd, edge + Z90 * sd
    return {"edge": _r(edge), "edge_lo": _r(lo), "edge_hi": _r(hi), "n": n,
            "rating": round(elo(match_win_prob(edge, outcomes, target))),
            "rating_lo": round(elo(match_win_prob(lo, outcomes, target))),
            "rating_hi": round(elo(match_win_prob(hi, outcomes, target))),
            "match_p": _r(match_win_prob(edge, outcomes, target), 3)}  # fmt: skip


def _per_hand_rate(count: int, n: int, min_h: int) -> dict[str, Any]:
    """Return a count per hand, Poisson SE √count / n (√1 when the count is 0)."""
    if n == 0:
        return {"value": None, "se": None, "n": 0, "few": True}
    return {"value": round(count / n, 4), "se": round(math.sqrt(max(count, 1)) / n, 4),
            "n": n, "few": n < min_h}  # fmt: skip


def _rate_row(k: int, n: int, pool_p: float) -> dict[str, Any]:
    ci = wilson(k, n)
    a = PRIOR_HANDS * pool_p
    return {"k": k, "n": n, "value": _r(k / n) if n else None,
            "lo": _r(ci[0]) if ci else None, "hi": _r(ci[1]) if ci else None,
            "shrunk": _r((k + a) / (n + PRIOR_HANDS))}  # fmt: skip


def league(
    players: list[dict[str, Any]], *, min_hands: int, min_decisions: int
) -> dict[str, dict[str, Any]]:
    """Compare players within each variant: rankings, luck, AI use and ratings.

    Parameters
    ----------
    players : list of dict
        :func:`~cardsim.analysis.players.player_stats` entries (with ``series``).
    min_hands, min_decisions : int
        Sample sizes below which a figure is flagged ``few``.

    Returns
    -------
    dict
        Variant -> ``pool`` (hands, players, graded hands, decisions and the pool's
        means and variances, ``outcomes``), ``target``, ``bot_rating`` and ``rows``:
        one per player with ``net`` (raw mean, SE, n, ``shrunk`` with its 90%
        ``lo``/``hi``), ``won``, ``made`` and ``match`` (``k``, ``n``, ``value``,
        Wilson 95% ``lo``/``hi``, ``shrunk``), ``lost_decision`` (first choices:
        raw and shrunk with interval), ``lost_bid``, ``lost_play``, ``agree`` (with
        Wilson interval), ``lost_hand`` (final moves), ``skill`` and ``results``
        (``edge`` with its 90% interval, ``rating`` and ``rating_lo``/``rating_hi``,
        ``match_p``), ``skill_trend`` (the skill rating after each graded hand),
        ``luck`` (``deal``, ``after`` and ``total`` per hand), ``help`` (``hints``,
        ``reviews``, ``coach``, ``total`` and ``undos`` per hand), ``hinted``,
        ``pace``, ``grades`` and ``bots``. Rows are sorted by skill rating, then
        results rating.
    """
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in players:
        by_variant[p["variant"]].append(p)
    out: dict[str, dict[str, Any]] = {}
    for variant, ps in sorted(by_variant.items()):
        out[variant] = _variant_league(ps, min_hands, min_decisions)
    return out


def _variant_league(ps: list[dict[str, Any]], min_h: int, min_d: int) -> dict[str, Any]:
    series = {p["player"]: p.get("series") or [] for p in ps}
    nets = [[s["net"] for s in series[p["player"]]] for p in ps]
    graded = {p["player"]: [s for s in series[p["player"]] if "lost_final" in s] for p in ps}
    lost = [[s["lost_final"] for s in graded[p["player"]]] for p in ps]
    deals = [s["deal_value"] for g in graded.values() for s in g]
    flat_net = [x for g in nets for x in g]
    flat_lost = [x for g in lost for x in g]
    pool_net = sum(flat_net) / len(flat_net) if flat_net else 0.0
    pool_lost = sum(flat_lost) / len(flat_lost) if flat_lost else 0.0
    pool_deal = sum(deals) / len(deals) if deals else 0.0
    afters = [s["luck_after_deal"] for g in graded.values() for s in g]
    pool_after = sum(afters) / len(afters) if afters else 0.0
    # skill anchor: the graded hands' mean net plus their mean points given up, so a
    # player giving up the pool's average is expected the pool's actual result (robust
    # to the analysis misjudging how a bot plays: see the plan, section 3.5)
    g_nets = [s["net"] for g in graded.values() for s in g]
    anchor = (sum(g_nets) / len(g_nets) if g_nets else pool_net) + pool_lost
    var_net, var_lost = _pooled_var(nets), _pooled_var(lost)
    outcomes = _outcomes(flat_net)
    won_k = sum(s["won"] for g in series.values() for s in g)
    pool_won = won_k / len(flat_net) if flat_net else 0.5
    # per-decision: rebuild pooled mean and variance from each player's mean, SE and n
    dec = [p["first"]["all"]["ev_lost"] for p in ps if "first" in p]
    dec = [d for d in dec if d["n"]]
    n_dec = sum(d["n"] for d in dec)
    pool_dec = sum(d["value"] * d["n"] for d in dec) / n_dec if n_dec else 0.0
    ss = sum((d["se"] ** 2) * d["n"] * (d["n"] - 1) for d in dec if d["se"] is not None)
    df = sum(d["n"] - 1 for d in dec if d["se"] is not None)
    var_dec = ss / df if df and ss > 0 else 0.1
    makers = [(p["base"]["made_as_maker"]) for p in ps]
    made_k = sum(round(m["value"] * m["n"]) for m in makers if m["n"])
    made_n = sum(m["n"] for m in makers)
    pool_made = made_k / made_n if made_n else 0.5
    targets = [s["target"] for g in series.values() for s in g if s.get("target")]
    target = int(max(set(targets), key=targets.count)) if targets else TARGET

    rows = []
    for p in ps:
        name, ser, g = p["player"], series[p["player"]], graded[p["player"]]
        n = len(ser)
        net_vals = [s["net"] for s in ser]
        raw_net = _mean(net_vals, min_h)
        post, sd = shrink(raw_net["value"], n, var_net, pool_net, TAU_NET)
        b = p["base"]
        made = b["made_as_maker"]
        mk = round(made["value"] * made["n"]) if made["n"] else 0
        row: dict[str, Any] = {
            "player": name, "hands": n, "graded_hands": len(g), "bots": p.get("bots", {}),
            "net": {**raw_net, "shrunk": _r(post), "lo": _r(post - Z90 * sd),
                    "hi": _r(post + Z90 * sd)},
            "won": _rate_row(sum(s["won"] for s in ser), n, pool_won),
            "made": _rate_row(mk, made["n"], pool_made),
            "match": _rate_row(b["match_wins"], b["matches_finished"], 0.5),
            "results": _rating(net_vals, var_net, pool_net, outcomes, target),
            "help": {
                **{k: _per_hand_rate(p["help"][k], n, min_h) for k in ("hints", "reviews",
                                                                     "coach")},
                "total": _per_hand_rate(sum(p["help"][k] for k in ("hints", "reviews", "coach")),
                                        n, min_h),
                "undos": _per_hand_rate(p.get("undos", 0), n, min_h),
            },
            "pace": p.get("pace"),
        }  # fmt: skip
        if "first" in p and g:
            first = p["first"]
            d = first["all"]["ev_lost"]
            dpost, dsd = shrink(d["value"], d["n"], var_dec, pool_dec, TAU_DECISION)
            ag = first["all"]["agree"]
            ag_k = round(ag["value"] * ag["n"]) if ag["n"] else 0
            ci = wilson(ag_k, ag["n"])
            lost_vals = [s["lost_final"] for s in g]
            deal_luck = [s["deal_value"] - pool_deal for s in g]
            after = [s["luck_after_deal"] - pool_after for s in g]
            trend = [
                _rating(lost_vals[:i], var_lost, pool_lost, outcomes, target, anchor, -1.0)[
                    "rating"
                ]
                for i in range(1, len(lost_vals) + 1)
            ]
            row.update({
                "decisions": d["n"],
                "lost_decision": {**d, "shrunk": _r(dpost), "lo": _r(dpost - Z90 * dsd),
                                  "hi": _r(dpost + Z90 * dsd)},
                "lost_bid": first.get("bid", {}).get("ev_lost"),
                "lost_play": first.get("play", {}).get("ev_lost"),
                "agree": {**ag, "lo": _r(ci[0]) if ci else None,
                          "hi": _r(ci[1]) if ci else None},
                "lost_hand": _mean(lost_vals, min_h),
                "skill": _rating(lost_vals, var_lost, pool_lost, outcomes, target, anchor, -1.0),
                "skill_trend": trend,
                "luck": {"deal": _mean(deal_luck, min_h), "after": _mean(after, min_h),
                         "total": _mean([a + b for a, b in zip(deal_luck, after, strict=True)],
                                        min_h)},
                "hinted": p.get("hinted"),
                "grades": first["all"]["grades"],
            })  # fmt: skip
        rows.append(row)
    rows.sort(
        key=lambda r: (
            -(r["skill"]["rating"] if "skill" in r else -1e9),
            -r["results"]["rating"],
            r["player"],
        )
    )
    return {
        "pool": {"players": len(ps), "hands": len(flat_net), "graded_hands": len(flat_lost),
                 "decisions": n_dec, "net": _r(pool_net), "net_var": _r(var_net),
                 "lost_hand": _r(pool_lost), "lost_var": _r(var_lost),
                 "lost_decision": _r(pool_dec), "deal_value": _r(pool_deal),
                 "luck_after_deal": _r(pool_after), "skill_anchor": _r(anchor),
                 "won": _r(pool_won),
                 "outcomes": {str(k): _r(v) for k, v in sorted(outcomes.items())}},
        "target": target,
        "bot_rating": BOT_RATING,
        "rows": rows,
    }  # fmt: skip
