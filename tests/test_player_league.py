"""The league's statistics: Wilson intervals, shrinkage, tilting, match odds, ratings."""

from __future__ import annotations

import math

import pytest

from cardsim.analysis.league_page import forest, render_league, scatter, stacked
from cardsim.analysis.player_league import (
    BOT_RATING,
    elo,
    league,
    match_win_prob,
    shrink,
    tilt,
    wilson,
)

EVEN = {-2.0: 0.2, -1.0: 0.3, 1.0: 0.3, 2.0: 0.2}


def test_wilson() -> None:
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson(0, 3)
    assert lo == 0 and 0.4 < hi < 0.6  # not the zero-width plain interval
    lo, hi = wilson(3, 3)
    assert hi == 1 and 0.4 < lo < 0.6
    assert wilson(0, 0) is None


def test_shrink_limits() -> None:
    assert shrink(None, 0, 1.0, 0.5, 0.3) == pytest.approx((0.5, 0.3))
    m, sd = shrink(2.0, 100_000, 1.0, 0.0, 0.3)
    assert m == pytest.approx(2.0, abs=1e-3) and sd < 0.01
    m, _ = shrink(2.0, 9, 0.81, 0.0, 0.3)  # prior worth sigma²/tau² = 9 hands: halfway
    assert m == pytest.approx(1.0)


def test_tilt_hits_its_mean() -> None:
    for d in (-1.5, -0.4, 0.0, 0.7):
        q = tilt(EVEN, d)
        assert sum(q.values()) == pytest.approx(1)
        assert sum(x * p for x, p in q.items()) == pytest.approx(d, abs=1e-6)


def test_match_odds_and_rating() -> None:
    assert match_win_prob(0.0, EVEN) == pytest.approx(0.5)
    assert elo(match_win_prob(0.0, EVEN)) == pytest.approx(BOT_RATING)
    ps = [match_win_prob(d, EVEN) for d in (-1, -0.5, -0.1, 0.1, 0.5, 1)]
    assert ps == sorted(ps) and ps[0] < 0.05 and ps[-1] > 0.95
    for d in (0.1, 0.3):  # symmetric outcomes: r(-d) = 3000 - r(d)
        r_up, r_down = elo(match_win_prob(d, EVEN)), elo(match_win_prob(-d, EVEN))
        assert r_up + r_down == pytest.approx(2 * BOT_RATING)
    p = 0.7  # a race to 1 point is a single hand
    coin = {-1.0: 0.5, 1.0: 0.5}
    assert match_win_prob(2 * p - 1, coin, target=1) == pytest.approx(p, abs=1e-6)
    # race to 2 with ±1 hands: p² + 2p²(1-p)
    assert match_win_prob(2 * p - 1, coin, target=2) == pytest.approx(
        p * p + 2 * p * p * (1 - p), abs=1e-6
    )
    assert elo(0.0) == pytest.approx(BOT_RATING - 1600, abs=1)


def _entry(name: str, nets: list[float], lost: list[float], hints: int = 0) -> dict:
    series = [{"t": f"2026-12-0{i + 1}", "bot": "pimc", "target": 10, "net": n, "won": n > 0,
               "hints": 0, "reviews": 0, "coach": 0, "undos": 0, "deal_value": 0.3,
               "lost_first": lf, "lost_final": lf, "luck_after_deal": n - (0.3 - lf),
               "decisions": 10}
              for i, (n, lf) in enumerate(zip(nets, lost, strict=True))]  # fmt: skip
    n = len(nets)
    k = 5 * n  # half the decisions agree
    stat = {"value": sum(lost) / (10 * n), "se": 0.02, "n": 10 * n, "few": False}
    rate = {"value": k / (10 * n), "se": 0.05, "n": 10 * n, "few": False}
    return {"player": name, "variant": "two_handed", "hands": n, "bots": {"pimc": n},
            "help": {"hints": hints, "reviews": 0, "coach": 0, "coach_reviews": 0},
            "undos": 0, "pace": {"median": 4.0, "q1": 3.0, "q3": 6.0, "n": 10},
            "series": series,
            "base": {"made_as_maker": {"value": 0.5, "n": 2}, "match_wins": 0,
                     "matches_finished": 0},
            "first": {"all": {"ev_lost": stat, "agree": rate,
                              "grades": {"best": k, "blunder": 10 * n - k}},
                      "bid": {"ev_lost": stat}, "play": {"ev_lost": stat}},
            "hinted": {"hinted": stat, "unhinted": stat}}  # fmt: skip


def test_league_ranks_skill_apart_from_luck() -> None:
    players = [
        _entry("steady", [0.0] * 20, [0.5] * 20),  # gives up little, average luck
        _entry("lucky", [2.0, 2.0, 2.0], [1.5, 1.5, 1.5], hints=3),  # 3 lucky hands
        _entry("sloppy", [-1.0] * 20, [1.5] * 20),
    ]
    lg = league(players, min_hands=5, min_decisions=10)["two_handed"]
    rows = {r["player"]: r for r in lg["rows"]}
    assert lg["rows"][0]["player"] == "steady"  # skill first, not the lucky few
    assert rows["lucky"]["luck"]["total"]["value"] > 1 and rows["lucky"]["luck"]["total"]["few"]
    assert rows["lucky"]["results"]["rating"] > rows["lucky"]["skill"]["rating"]
    # shrinkage: 3 hands of +2 are pulled most of the way back toward the pool
    assert rows["lucky"]["net"]["shrunk"] < 1.0 < rows["lucky"]["net"]["value"]
    assert rows["lucky"]["help"]["hints"]["value"] == 1.0
    for r in lg["rows"]:
        s = r["skill"]
        assert s["rating_lo"] <= s["rating"] <= s["rating_hi"]
        assert len(r["skill_trend"]) == r["graded_hands"]
    page = render_league({"league": {"two_handed": lg}, "min_hands": 5, "min_decisions": 10})
    assert "Two-handed league" in page and page.count("<svg") >= 5 and "steady" in page


def test_league_without_grades() -> None:
    e = _entry("x", [1.0, -1.0], [0.2, 0.2])
    del e["first"]
    for s in e["series"]:
        for k in ("deal_value", "lost_first", "lost_final", "luck_after_deal", "decisions"):
            del s[k]
    lg = league([e], min_hands=5, min_decisions=10)["two_handed"]
    assert "skill" not in lg["rows"][0] and lg["rows"][0]["results"]["rating"]
    page = render_league({"league": {"two_handed": lg}})
    assert "AI use" in page and "Luck against skill" not in page


def test_charts_escape_names_and_handle_empty() -> None:
    bad = "<b>x</b>"
    svg = forest([{"name": bad, "value": 1.0, "lo": 0.5, "hi": 1.5}], ref=1.0, ref_label="bot")
    assert bad not in svg and "&lt;b&gt;" in svg
    assert "No data" in forest([])
    assert "No graded" in scatter([], x_label="x", y_label="y")
    svg = stacked([{"name": "a", "values": {"k": 0}}], [("k", "K", "--s1")], axis_label="n")
    assert "none" in svg
    assert math.isfinite(elo(0.5))
