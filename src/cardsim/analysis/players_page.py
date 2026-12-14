"""The Player stats page: :func:`~cardsim.analysis.players.player_stats` as HTML.

One self-contained page (inline CSS, no script). First the league for each variant
(:mod:`cardsim.analysis.league_page`: leaderboard, ratings against the bot, following the
math, luck against skill, AI use, grade mix), then a card per player and variant with the
base stats as tiles, then the graded decisions (points given up per decision, agreement,
grade mix), luck against skill, the biggest leaks, calls by point count and the trend.
Figures resting on too few decisions or hands are faded. ``cardsim players`` writes it
beside ``players.json``; ``cardsim play-web`` serves it at ``/players``.
"""

from __future__ import annotations

import html
from typing import Any

from cardsim.analysis.league_page import LEAGUE_CSS, render_league
from cardsim.analysis.players import GRADES

__all__ = ["NOTE", "render_players_html"]

_CSS = """
:root { color-scheme: light; --bg: #f7f7f5; --surface: #fff; --border: #e3e3e0;
  --text: #191919; --text-2: #666; --bar: #257de0; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark;
  --bg: #111; --surface: #191919; --border: #2e2e2e; --text: #efefef; --text-2: #9c9c9c;
  --bar: #338ced; } }
:root[data-theme="dark"] { color-scheme: dark; --bg: #111; --surface: #191919;
  --border: #2e2e2e; --text: #efefef; --text-2: #9c9c9c; --bar: #338ced; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 8px 16px 40px; }
h1 { font-size: 22px; margin: 20px 0 2px; }
h2 { font-size: 18px; margin: 0 0 10px; }
h3 { font-size: 14px; margin: 18px 0 6px; color: var(--text-2); font-weight: 600; }
.sub { color: var(--text-2); margin: 0 0 16px; max-width: 72em; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px; margin: 16px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  gap: 10px; margin-top: 10px; }
.tile { border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
.tile .k { color: var(--text-2); font-size: 12px; }
.tile .v { font-size: 17px; font-weight: 600; }
.s { color: var(--text-2); font-size: 12px; font-weight: 400; }
.few { opacity: .45; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--border);
  white-space: nowrap; }
th { color: var(--text-2); font-weight: 600; font-size: 12px; }
.bar { display: inline-block; height: 9px; background: var(--bar); border-radius: 2px;
  vertical-align: middle; margin-right: 6px; }
.mix { display: flex; height: 12px; border-radius: 3px; overflow: hidden; min-width: 160px; }
.mix span { display: block; height: 100%; }
.legend span { display: inline-block; margin-right: 12px; font-size: 12px;
  color: var(--text-2); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 4px; vertical-align: -1px; }
.cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
  gap: 16px; }
"""

_GRADE_COLORS = {"best": "var(--g-best)", "good": "var(--g-good)",
                 "inaccuracy": "var(--g-mid)", "mistake": "var(--g-mistake)",
                 "blunder": "var(--g-blunder)"}  # fmt: skip
"""dict: Grade colours: a diverging blue (good) to red (bad) ramp, grey midpoint."""

_NONE = "&ndash;"

NOTE = (
    "Each decision is graded as the Review game button grades it, on what the player "
    "could see then. <b>Points given up</b> is the expected net points a move cost "
    "against the analysis' best move (0 = best); four-handed bids are judged against "
    "the trained CFR bidder. <b>First choice</b> is the move made before any undo. "
    "<b>Dealt value</b> is the expected result of the hand with perfect decisions, from "
    "the player's view at their first decision; <b>luck after the deal</b> is the "
    "actual result minus that value plus what the final moves gave up (cards still to "
    "come, the bots' choices). &plusmn; is one standard error."
)
"""str: The page's explanation of its figures."""


def _fmt(stat: dict[str, Any] | None, pct: bool = False, digits: int = 2) -> str:
    """Format a mean or rate with its standard error and n, faded if the sample is small."""
    if not stat or stat.get("value") is None:
        return _NONE
    v, se = stat["value"], stat.get("se")
    if pct:
        body = f"{100 * v:.0f}%"
        body += f' <span class="s">&plusmn; {100 * se:.0f}</span>' if se else ""
    else:
        body = f"{v:.{digits}f}"
        body += f' <span class="s">&plusmn; {se:.{digits}f}</span>' if se else ""
    body += f' <span class="s">n={stat["n"]}</span>'
    if stat.get("few"):
        return f'<span class="few" title="too few to read">{body}</span>'
    return body


def _tile(label: str, value: str) -> str:
    return (f'<div class="tile"><div class="k">{html.escape(label)}</div>'
            f'<div class="v">{value}</div></div>')  # fmt: skip


def _table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><tr>{th}</tr>{body}</table></div>'


def _mix(grades: dict[str, int]) -> str:
    total = sum(grades.values())
    if not total:
        return _NONE
    parts = "".join(
        f'<span style="width:{100 * n / total:.1f}%;background:{_GRADE_COLORS[g]}" '
        f'title="{g}: {n}"></span>'
        for g in GRADES
        if (n := grades.get(g, 0))
    )
    return f'<div class="mix">{parts}</div>'


def _base_tiles(p: dict[str, Any]) -> str:
    b = p["base"]
    tiles = [
        _tile("Hands", f'{p["hands"]} <span class="s">+{p["abandoned"]} unfinished</span>'),
        _tile("Matches won", f"{b['match_wins']} / {b['matches_finished']}"),
        _tile("Net points per hand", _fmt(b["net"])),
        _tile("Points for", _fmt(b["points_for"])),
        _tile("Points against", _fmt(b["points_against"])),
        _tile("You made trump", _fmt(b["maker_rate"], pct=True)),
        _tile("Made it as maker", _fmt(b["made_as_maker"], pct=True)),
    ]
    if p["variant"] == "four_handed":
        tiles += [
            _tile("Order up (round 1)", _fmt(b["order_up_rate"], pct=True)),
            _tile("Call (round 2)", _fmt(b["call_r2_rate"], pct=True)),
            _tile("Go alone", _fmt(b["alone_rate"], pct=True)),
        ]
    else:
        tiles.append(_tile("Call", _fmt(b["call_rate"], pct=True)))
    tiles += [
        _tile("Euchred (your side made)", str(b["euchres_suffered"])),
        _tile("Euchres inflicted", str(b["euchres_inflicted"])),
        _tile("Marches", str(b["marches"])),
    ]
    return f'<div class="tiles">{"".join(tiles)}</div>'


def _decisions(p: dict[str, Any]) -> str:
    first, final = p["first"], p["final"]
    rows = [
        [
            "All" if k == "all" else k.capitalize(),
            _fmt(first[k]["ev_lost"], digits=3),
            _fmt(final[k]["ev_lost"], digits=3) if k in final else _NONE,
            _fmt(first[k]["agree"], pct=True),
            _mix(first[k]["grades"]),
        ]
        for k in ("all", "bid", "discard", "play")
        if k in first
    ]
    head = ["Kind", "Given up per decision (first choice)", "After undos (final)",
            "Agrees with the analysis", "Grade mix (first choice)"]  # fmt: skip
    legend = "".join(
        f'<span><i style="background:{c}"></i>{g}</span>' for g, c in _GRADE_COLORS.items()
    )
    title = (f"Decisions (unforced; graded at {p['n_samples']} worlds, "
             f"{p['graded_hands']} hands)")  # fmt: skip
    return f'<h3>{title}</h3>{_table(head, rows)}<p class="legend">{legend}</p>'


def _luck(p: dict[str, Any]) -> str:
    luck, undo = p["luck"], p["undo"]
    saved = f'{undo["changed"]} <span class="s">saved {undo["saved"]:.2f}</span>'
    return (
        '<div class="tiles">'
        + _tile("Points given up per hand", _fmt(p["lost_per_hand"], digits=3))
        + _tile("Dealt value (perfect play)", _fmt(luck["deal_value"]))
        + _tile("Given up (final moves)", _fmt(luck["lost_final"], digits=3))
        + _tile("Luck after the deal", _fmt(luck["luck_after_deal"]))
        + _tile("Moves changed by undo", saved)
        + "</div>"
    )


def _tables(p: dict[str, Any]) -> str:
    four = p["variant"] == "four_handed"
    top = max((x["total"] for x in p["leaks"]), default=0) or 1
    leaks = [
        [
            html.escape(x["category"]),
            f'<span class="bar" style="width:{80 * x["total"] / top:.0f}px"></span>'
            f"{x['total']:.2f}",
            _fmt(x, digits=3),
        ]
        for x in p["leaks"]
    ]
    calls = [
        [
            c["count"],
            str(c["n"]),
            _fmt(c["you_call"], pct=True),
            _fmt(c["best_calls"], pct=True),
            *([_fmt(c["cfr_call_p"], pct=True)] if four else []),
            _fmt(c["ev_lost"], digits=3),
        ]
        for c in p["calls"]
    ]
    call_head = ["Count", "n", "You call", "Analysis calls",
                 *(["CFR calls"] if four else []), "Given up"]  # fmt: skip
    trend = [[t["month"], _fmt(t, digits=3)] for t in p["trend"]]
    return (
        '<div class="cols"><div><h3>Biggest leaks (points given up, first choices)</h3>'
        + _table(["Decision", "Total", "Per decision"], leaks)
        + "</div><div><h3>Calls by point count (best suit)</h3>"
        + _table(call_head, calls)
        + "<h3>Trend: points given up per decision</h3>"
        + _table(["Month", "Per decision"], trend)
        + "</div></div>"
    )


def _player_card(p: dict[str, Any]) -> str:
    label = "Four-handed" if p["variant"] == "four_handed" else "Two-handed"
    if "first" in p:
        body = _decisions(p) + _luck(p) + _tables(p)
    else:
        body = '<p class="sub">Decisions not graded (built with --no-grade).</p>'
    return (f'<section class="card"><h2>{html.escape(p["player"])} &middot; {label}</h2>'
            f"{_base_tiles(p)}{body}</section>")  # fmt: skip


def render_players_html(data: dict[str, Any], nav: str = "") -> str:
    """Render :func:`~cardsim.analysis.players.player_stats` output as one HTML page.

    Parameters
    ----------
    data : dict
        :func:`~cardsim.analysis.players.player_stats` output.
    nav : str, default ""
        HTML inserted at the top of the body (the web app's navigation bar).

    Returns
    -------
    str
        A self-contained page (inline CSS, no script).
    """
    cards = "".join(_player_card(p) for p in data["players"]) or (
        '<section class="card"><p>No hands logged yet.</p></section>'
    )
    built = html.escape(str(data.get("generated", "")))
    faded = (f"Faded figures rest on fewer than {data.get('min_decisions')} decisions or "
             f"{data.get('min_hands')} hands: read them as rough.")  # fmt: skip
    league = render_league(data)
    if league:
        cards = f'{league}<h2 style="margin-top:28px">Player by player</h2>{cards}'

    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Player stats</title><style>{_CSS}{LEAGUE_CSS}</style></head><body>{nav}<main>"
        f'<h1>Player stats</h1><p class="sub">Built {built} from the hand log. {NOTE} '
        f"{faded}</p>{cards}</main></body></html>"
    )
