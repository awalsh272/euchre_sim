"""The league section of the Player stats page: players compared within a variant.

Server-rendered SVG charts (no script) for :func:`cardsim.analysis.player_league.league`:
a leaderboard sorted by skill rating, forest plots (a dot for the shrunk estimate, a line
for its 90% interval, a hollow dot for the raw mean), luck against skill as a scatter, AI
use as stacked bars and the grade mix as a diverging stacked bar. Each chart's numbers
are also in a table, and each mark carries a ``<title>`` tooltip. Players are not
coloured (more than three categorical hues fail colour-blind checks); names label the
marks. Figures on small samples are faded, never hidden.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable
from typing import Any

__all__ = ["LEAGUE_CSS", "LEAGUE_NOTE", "render_league"]

LEAGUE_CSS = """
:root { --grid: #e7e7e7; --axis: #c2c2c2; --s1: #257de0; --s2: #f47230; --s3: #00b894;
  --g-best: #1b64be; --g-good: #84b9f3; --g-mid: #c2c2c2; --g-mistake: #f19a8e;
  --g-blunder: #dc3c3d; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --grid: #303030;
  --axis: #474747; --s1: #338ced; --s2: #e76624; --s3: #00a888; --g-best: #519ced;
  --g-good: #1b64be; --g-mid: #5c5c5c; --g-mistake: #b5544a; --g-blunder: #eb6263; } }
:root[data-theme="dark"] { --grid: #303030; --axis: #474747; --s1: #338ced; --s2: #e76624;
  --s3: #00a888; --g-best: #519ced; --g-good: #1b64be; --g-mid: #5c5c5c;
  --g-mistake: #b5544a; --g-blunder: #eb6263; }
.league h2 { margin-bottom: 4px; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(420px, 100%), 1fr));
  gap: 16px 24px; margin-top: 8px; }
.chart { min-width: 0; }
.chart h3 { margin-top: 14px; }
.chart .sub { margin: 0 0 6px; font-size: 12px; }
svg.viz { width: 100%; height: auto; display: block; overflow: visible; }
svg.viz text { fill: var(--text-2); font: 11px system-ui, -apple-system, sans-serif; }
svg.viz text.name { fill: var(--text); font-size: 12px; }
svg.viz .grid { stroke: var(--grid); stroke-width: 1; }
svg.viz .ref { stroke: var(--axis); stroke-width: 1; }
svg.viz .ci { stroke: var(--s1); stroke-width: 2; stroke-linecap: round; }
svg.viz .ci.light { stroke-width: 1; opacity: .5; }
svg.viz .dot { fill: var(--s1); stroke: var(--surface); stroke-width: 2; }
svg.viz .raw { fill: var(--surface); stroke: var(--s1); stroke-width: 2; }
svg.viz .spark { fill: none; stroke: var(--s1); stroke-width: 2; stroke-linejoin: round;
  stroke-linecap: round; }
svg.viz .few { opacity: .45; }
svg.viz g.mark:hover .dot, svg.viz g.mark:focus .dot { stroke: var(--text); }
svg.viz g.mark:focus { outline: none; }
svg.viz rect.hit { fill: transparent; }
svg.viz g.mark:hover rect.hit, svg.viz g.mark:focus rect.hit { fill: var(--grid); opacity: .5; }
.key i { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 4px; vertical-align: -1px; }
.key span { margin-right: 12px; font-size: 12px; color: var(--text-2); white-space: nowrap; }
details.data { margin-top: 4px; font-size: 12px; }
details.data summary { cursor: pointer; color: var(--text-2); }
td.num { text-align: right; }
.rank { color: var(--text-2); }
"""
"""str: CSS for the league (the page's ``--surface``, ``--text`` tokens are reused)."""

LEAGUE_NOTE = (
    "<b>Ratings</b> are on the Elo scale against the bot (1500): a player's expected net "
    "points a hand becomes their chance of winning a match to 10, and 1500 + 400 "
    "log<sub>10</sub>(p / (1 &minus; p)). The <b>skill rating</b> counts only the points "
    "their own moves gave up, with an average deal; the <b>results rating</b> is what "
    "actually happened, luck included, against the bot they played. Rankings use "
    "<b>shrunk</b> estimates: each player's mean pulled toward everyone's by how little "
    "data they have, so a few lucky hands can't top a table. Lines are 90% intervals; "
    "hollow dots are the raw means. <b>Luck</b> is the deal's value plus what happened "
    "after it (cards turned, the bots' choices), each against everyone's average."
)
"""str: How to read the league."""

_W = 560  # chart width (viewBox units)
_LEFT = 130  # name column
_RIGHT = 20
_ROW = 30


def _e(x: Any) -> str:
    return html.escape(str(x))


def _num(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return "&ndash;"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values covering [lo, hi]."""
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + step * 1e-9:
        ticks.append(round(t, 10))
        t += step
    if ticks[-1] < hi:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


def _scale(lo: float, hi: float, x0: float, x1: float) -> Callable[[float], float]:
    return lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0) if hi > lo else (x0 + x1) / 2


def _fmt_tick(t: float) -> str:
    return f"{t:,.0f}" if abs(t) >= 100 or (t == int(t) and abs(t) >= 10) else f"{t:g}"


def forest(
    items: list[dict[str, Any]],
    *,
    ref: float | None = None,
    ref_label: str = "",
    axis_label: str = "",
    digits: int = 2,
    domain: tuple[float, float] | None = None,
) -> str:
    """Draw a forest plot: one row per item, in the caller's order.

    Parameters
    ----------
    items : list of dict
        ``name``, ``value`` (the dot), ``lo``/``hi`` (the interval), optional ``raw``
        (a hollow dot), ``few`` and ``tip`` (tooltip text).
    ref : float, optional
        A reference value drawn as a vertical line, labelled ``ref_label``.
    axis_label : str
        Under the axis.
    digits : int
        Decimals in the tooltips' fallback.
    domain : tuple of float, optional
        Fixed axis range; otherwise the data's.

    Returns
    -------
    str
        An ``<svg>``.
    """
    items = [i for i in items if i.get("value") is not None]
    if not items:
        return '<p class="sub">No data yet.</p>'
    vals = [v for i in items for v in (i["value"], i.get("lo"), i.get("hi"), i.get("raw"))
            if v is not None] + ([ref] if ref is not None else [])  # fmt: skip
    lo, hi = domain or (min(vals), max(vals))
    ticks = _nice_ticks(lo, hi)
    lo, hi = min(ticks[0], lo), max(ticks[-1], hi)
    top, h = 8, 8 + _ROW * len(items)
    x = _scale(lo, hi, _LEFT, _W - _RIGHT)
    out = [f'<svg class="viz" viewBox="0 0 {_W} {h + 34}" role="img" '
           f'aria-label="{_e(axis_label)}">']  # fmt: skip
    for t in ticks:
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{h}"/>'
                   f'<text x="{x(t):.1f}" y="{h + 14}" text-anchor="middle">'
                   f"{_fmt_tick(t)}</text>")  # fmt: skip
    if ref is not None:
        out.append(f'<line class="ref" x1="{x(ref):.1f}" x2="{x(ref):.1f}" y1="{top - 4}" '
                   f'y2="{h}" stroke-width="1.5"/>')  # fmt: skip
        if ref_label:
            end = x(ref) > _W - _RIGHT - 40
            out.append(
                f'<text x="{x(ref) + (-4 if end else 4):.1f}" y="{top + 2}" '
                f'text-anchor="{"end" if end else "start"}">{_e(ref_label)}</text>'
            )
    for k, it in enumerate(items):
        cy = top + _ROW * k + _ROW / 2
        tip = it.get("tip") or f"{it['name']}: {it['value']:.{digits}f}"
        cls = "mark few" if it.get("few") else "mark"
        out.append(f'<g class="{cls}" tabindex="0" aria-label="{_e(tip)}"><title>{_e(tip)}'
                   f'</title><rect class="hit" x="0" y="{cy - _ROW / 2:.1f}" width="{_W}" '
                   f'height="{_ROW}"/><text class="name" x="{_LEFT - 10}" y="{cy + 4:.1f}" '
                   f'text-anchor="end">{_e(it["name"])}</text>')  # fmt: skip
        if it.get("lo") is not None and it.get("hi") is not None:
            out.append(f'<line class="ci" x1="{x(it["lo"]):.1f}" x2="{x(it["hi"]):.1f}" '
                       f'y1="{cy:.1f}" y2="{cy:.1f}"/>')  # fmt: skip
        if it.get("raw") is not None:
            out.append(f'<circle class="raw" cx="{x(it["raw"]):.1f}" cy="{cy:.1f}" r="4"/>')
        out.append(f'<circle class="dot" cx="{x(it["value"]):.1f}" cy="{cy:.1f}" r="5.5"/></g>')
    out.append(f'<text x="{(_LEFT + _W - _RIGHT) / 2}" y="{h + 30}" text-anchor="middle">'
               f"{_e(axis_label)}</text></svg>")  # fmt: skip
    return "".join(out)


def scatter(items: list[dict[str, Any]], *, x_label: str, y_label: str, x_ref: float = 0.0,
            y_ref: float | None = None) -> str:  # fmt: skip
    """Luck (x) against points given up per hand (y, fewer at the top), one dot per player.

    Parameters
    ----------
    items : list of dict
        ``name``, ``x``, ``y``, optional ``x_se``/``y_se`` (drawn as ±1 SE hairlines),
        ``few`` and ``tip``.
    x_label, y_label : str
        Axis titles.
    x_ref, y_ref : float
        Reference lines (luck 0; the pool's points given up).

    Returns
    -------
    str
        An ``<svg>``.
    """
    items = [i for i in items if i.get("x") is not None and i.get("y") is not None]
    if not items:
        return '<p class="sub">No graded hands yet.</p>'
    xs = [v for i in items for v in (i["x"] - (i.get("x_se") or 0), i["x"] + (i.get("x_se") or 0))]
    ys = [v for i in items for v in (i["y"] - (i.get("y_se") or 0), i["y"] + (i.get("y_se") or 0))]
    xs.append(x_ref)
    if y_ref is not None:
        ys.append(y_ref)
    xt, yt = _nice_ticks(min(xs), max(xs)), _nice_ticks(max(min(ys), 0), max(ys), 4)
    left, right, top, bottom, h = 56, _W - 20, 12, 300, 340
    x = _scale(xt[0], xt[-1], left, right)
    y = _scale(yt[0], yt[-1], top, bottom)  # fewer points given up at the top
    out = [f'<svg class="viz" viewBox="0 0 {_W} {h}" role="img" aria-label="{_e(x_label)} '
           f'against {_e(y_label)}">']  # fmt: skip
    for t in xt:
        out.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" '
                   f'y2="{bottom}"/><text x="{x(t):.1f}" y="{bottom + 14}" '
                   f'text-anchor="middle">{_fmt_tick(t)}</text>')  # fmt: skip
    for t in yt:
        out.append(f'<line class="grid" x1="{left}" x2="{right}" y1="{y(t):.1f}" '
                   f'y2="{y(t):.1f}"/><text x="{left - 6}" y="{y(t) + 4:.1f}" '
                   f'text-anchor="end">{_fmt_tick(t)}</text>')  # fmt: skip
    out.append(f'<line class="ref" x1="{x(x_ref):.1f}" x2="{x(x_ref):.1f}" y1="{top}" '
               f'y2="{bottom}" stroke-width="1.5"/>')  # fmt: skip
    if y_ref is not None:
        out.append(f'<line class="ref" x1="{left}" x2="{right}" y1="{y(y_ref):.1f}" '
                   f'y2="{y(y_ref):.1f}" stroke-width="1.5"/><text x="{right}" '
                   f'y="{y(y_ref) - 4:.1f}" text-anchor="end">everyone</text>')  # fmt: skip
    out.append(f'<text x="{right}" y="{top + 10}" text-anchor="end">lucky, few points given '
               f'up &#8599;</text><text x="{left + 4}" y="{bottom - 6}">&#8601; unlucky, many '
               f"given up</text>")  # fmt: skip
    placed: list[tuple[float, float, float, float]] = []
    for it in sorted(items, key=lambda i: i["y"]):
        cx, cy = x(it["x"]), y(it["y"])
        tip = it.get("tip") or it["name"]
        cls = "mark few" if it.get("few") else "mark"
        out.append(f'<g class="{cls}" tabindex="0" aria-label="{_e(tip)}"><title>{_e(tip)}'
                   f'</title><rect class="hit" x="{cx - 14:.1f}" y="{cy - 14:.1f}" width="28" '
                   f'height="28" rx="14"/>')  # fmt: skip
        if it.get("x_se"):
            out.append(
                f'<line class="ci light" x1="{x(it["x"] - it["x_se"]):.1f}" '
                f'x2="{x(it["x"] + it["x_se"]):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>'
            )
        if it.get("y_se"):
            out.append(
                f'<line class="ci light" x1="{cx:.1f}" x2="{cx:.1f}" '
                f'y1="{y(it["y"] - it["y_se"]):.1f}" y2="{y(it["y"] + it["y_se"]):.1f}"/>'
            )
        lx, ly, anchor = _place(cx, cy, it["name"], placed, left, right)
        out.append(f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="5.5"/><text '
                   f'class="name" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">'
                   f'{_e(it["name"])}</text></g>')  # fmt: skip
    out.append(f'<text x="{(left + right) / 2}" y="{h - 8}" text-anchor="middle">'
               f'{_e(x_label)}</text><text transform="translate(12 {(top + bottom) / 2}) '
               f'rotate(-90)" text-anchor="middle">{_e(y_label)}</text></svg>')  # fmt: skip
    return "".join(out)


def _place(
    cx: float, cy: float, name: str, placed: list[tuple[float, float, float, float]],
    left: float, right: float,
) -> tuple[float, float, str]:  # fmt: skip
    """Pick a label position beside a dot that overlaps no label placed so far."""
    w, h = 7.0 * len(name) + 2, 13.0
    first = "start" if cx < (left + right) / 2 else "end"
    other = "end" if first == "start" else "start"
    for anchor, dy in ((first, -7), (first, 16), (other, -7), (other, 16), (first, -20),
                       (first, 29)):  # fmt: skip
        lx = cx + (9 if anchor == "start" else -9)
        x0 = lx if anchor == "start" else lx - w
        box = (x0, cy + dy - h + 3, x0 + w, cy + dy + 3)
        if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                   for b in placed):  # fmt: skip
            placed.append(box)
            return lx, cy + dy, anchor
    lx = cx + (9 if first == "start" else -9)
    return lx, cy - 7, first


def _bar_path(x0: float, x1: float, y0: float, hgt: float, round_end: bool) -> str:
    """Return a bar segment's path; the data end (right) gets 4px corners when ``round_end``."""
    r = min(4.0, (x1 - x0) / 2, hgt / 2) if round_end else 0.0
    return (f"M{x0:.1f},{y0:.1f}H{x1 - r:.1f}Q{x1:.1f},{y0:.1f} {x1:.1f},{y0 + r:.1f}"
            f"V{y0 + hgt - r:.1f}Q{x1:.1f},{y0 + hgt:.1f} {x1 - r:.1f},{y0 + hgt:.1f}"
            f"H{x0:.1f}Z")  # fmt: skip


def stacked(
    rows: list[dict[str, Any]],
    series: list[tuple[str, str, str]],
    *,
    axis_label: str,
    share: bool = False,
) -> str:
    """Horizontal stacked bars, one per row, with a 2px surface gap between segments.

    Parameters
    ----------
    rows : list of dict
        ``name``, ``values`` (key -> number), optional ``few``.
    series : list of tuple
        ``(key, label, css colour)`` in stacking order.
    axis_label : str
        Under the axis.
    share : bool, default False
        Draw shares of each row's total (0 to 100%) instead of values.

    Returns
    -------
    str
        An ``<svg>``.
    """
    if not rows:
        return '<p class="sub">No data yet.</p>'
    totals = [sum(r["values"].get(k, 0) for k, _, _ in series) for r in rows]
    hi = 1.0 if share else max(max(totals), 1e-9)
    ticks = [0, 0.25, 0.5, 0.75, 1.0] if share else _nice_ticks(0, hi, 4)
    hi = ticks[-1]
    top, h = 8, 8 + _ROW * len(rows)
    x = _scale(0, hi, _LEFT, _W - _RIGHT)
    out = [f'<svg class="viz" viewBox="0 0 {_W} {h + 34}" role="img" '
           f'aria-label="{_e(axis_label)}">']  # fmt: skip
    for t in ticks:
        lab = f"{100 * t:.0f}%" if share else _fmt_tick(t)
        out.append(
            f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{h}"/>'
            f'<text x="{x(t):.1f}" y="{h + 14}" text-anchor="middle">{lab}</text>'
        )
    for k, (r, tot) in enumerate(zip(rows, totals, strict=True)):
        y0 = top + _ROW * k + (_ROW - 16) / 2
        parts = [(key, lab, col, r["values"].get(key, 0)) for key, lab, col in series]
        parts = [p for p in parts if p[3] > 0]
        tip = f"{r['name']}: " + ", ".join(
            f"{lab} {100 * v / tot:.0f}% ({v:g})" if share else f"{lab} {v:.2f}"
            for _, lab, _, v in parts
        ) if parts else f"{r['name']}: none"  # fmt: skip
        cls = "mark few" if r.get("few") else "mark"
        out.append(f'<g class="{cls}" tabindex="0" aria-label="{_e(tip)}"><title>{_e(tip)}'
                   f'</title><rect class="hit" x="0" y="{top + _ROW * k}" width="{_W}" '
                   f'height="{_ROW}"/><text class="name" x="{_LEFT - 10}" y="{y0 + 12:.1f}" '
                   f'text-anchor="end">{_e(r["name"])}</text>')  # fmt: skip
        acc = 0.0
        for j, (_, _, col, v) in enumerate(parts):
            v = v / tot if share else v
            x0, x1 = x(acc), x(acc + v)
            acc += v
            last = j == len(parts) - 1
            x1g = x1 if last else max(x0 + 0.5, x1 - 2)  # 2px surface gap
            out.append(f'<path d="{_bar_path(x0, x1g, y0, 16, last)}" fill="var({col})"/>')
        if not share and not parts:
            out.append(f'<text x="{_LEFT + 4}" y="{y0 + 12:.1f}">none</text>')
        if not share and parts:
            out.append(f'<text x="{x(acc) + 6:.1f}" y="{y0 + 12:.1f}">{tot:.2f}</text>')
        out.append("</g>")
    out.append(f'<text x="{(_LEFT + _W - _RIGHT) / 2}" y="{h + 30}" text-anchor="middle">'
               f"{_e(axis_label)}</text></svg>")  # fmt: skip
    return "".join(out)


def _key(series: list[tuple[str, str, str]]) -> str:
    return '<p class="key">' + "".join(
        f'<span><i style="background:var({c})"></i>{_e(lab)}</span>' for _, lab, c in series
    ) + "</p>"  # fmt: skip


def spark(values: list[float], lo: float, hi: float) -> str:
    """Draw a small line of ratings after each hand (2px, end dot)."""
    if not values:
        return ""
    w, h = 90, 22
    if hi <= lo:
        hi = lo + 1
    pts = [(4 + (w - 8) * (i / max(len(values) - 1, 1)), h - 4 - (h - 8) * (v - lo) / (hi - lo))
           for i, v in enumerate(values)]  # fmt: skip
    path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    tip = "skill rating after each hand: " + ", ".join(f"{v:.0f}" for v in values)
    return (f'<svg class="viz" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{_e(tip)}" style="width:{w}px"><title>{_e(tip)}</title>'
            f'<polyline class="spark" points="{path}"/><circle class="dot" '
            f'cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3.5"/></svg>')  # fmt: skip


def _faded(text: str, few: bool) -> str:
    return f'<span class="few" title="small sample">{text}</span>' if few else text


def _pm(stat: dict[str, Any] | None, digits: int = 2, pct: bool = False,
        signed: bool = False) -> str:  # fmt: skip
    """``value ± se n=…``, faded when ``few``."""
    if not stat or stat.get("value") is None:
        return "&ndash;"
    v, se = stat["value"], stat.get("se")
    if pct:
        body = f"{100 * v:.0f}%" + (f' <span class="s">&plusmn;{100 * se:.0f}</span>' if se else "")
    else:
        body = _num(v, digits, signed) + (
            f' <span class="s">&plusmn;{se:.{digits}f}</span>' if se else ""
        )
    body += f' <span class="s">n={stat["n"]}</span>'
    return _faded(body, bool(stat.get("few")))


def _rating_cell(r: dict[str, Any] | None, few: bool) -> str:
    if not r:
        return "&ndash;"
    return _faded(f"<b>{r['rating']}</b> <span class=\"s\">{r['rating_lo']} to "
                  f"{r['rating_hi']}</span>", few)  # fmt: skip


def _wilson_cell(w: dict[str, Any], few: bool) -> str:
    if not w or not w.get("n"):
        return "&ndash;"
    return _faded(f"{w['k']}/{w['n']} <span class=\"s\">{100 * w['lo']:.0f}&ndash;"
                  f"{100 * w['hi']:.0f}%</span>", few)  # fmt: skip


def _table(head: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><tr>{th}</tr>{body}</table></div>'


def _leaderboard(lg: dict[str, Any], min_hands: int) -> str:
    rows = lg["rows"]
    trends = [v for r in rows for v in r.get("skill_trend") or []]
    lo, hi = (min(trends), max(trends)) if trends else (0, 1)
    out = []
    for i, r in enumerate(rows, 1):
        few = r["hands"] < min_hands
        bots = ", ".join(f"{_e(b)}" + (f" ({n})" if len(r["bots"]) > 1 else "")
                         for b, n in r["bots"].items())  # fmt: skip
        net = r["net"]
        lost = (f"{_num((r.get('lost_bid') or {}).get('value'), 3)} &middot; "
                f"{_num((r.get('lost_play') or {}).get('value'), 3)}"
                if "lost_decision" in r else "&ndash;")  # fmt: skip
        pace = r.get("pace") or {}
        out.append([
            f'<span class="rank">{i}</span>',
            f"<b>{_e(r['player'])}</b>",
            str(r["hands"]),
            _rating_cell(r.get("skill"), few),
            spark(r.get("skill_trend") or [], lo, hi),
            _rating_cell(r["results"], few) + f' <span class="s">vs {bots}</span>',
            _faded(f"{_num(net['shrunk'], 2, True)} <span class=\"s\">raw "
                   f"{_num(net['value'], 2, True)}</span>", few),
            _wilson_cell(r["won"], few),
            _faded(lost, few) if "lost_decision" in r else lost,
            _pm(r.get("agree"), pct=True),
            _pm((r.get("luck") or {}).get("total"), signed=True),
            _pm(r["help"]["total"]),
            f"{pace['median']:.1f}s" if pace.get("median") is not None else "&ndash;",
        ])  # fmt: skip
    head = ["#", "Player", "Hands", "Skill rating <span class=\"s\">90%</span>", "Over time",
            "Results rating", "Net / hand <span class=\"s\">shrunk</span>",
            "Hands won <span class=\"s\">95%</span>",
            "Given up / decision <span class=\"s\">bids &middot; play</span>", "Agrees",
            "Luck / hand", "AI help / hand", "Pace"]  # fmt: skip
    return _table(head, out)


_HELP = [("hints", "Hints", "--s1"), ("reviews", "Review game", "--s2"),
         ("coach", "Coach questions", "--s3")]  # fmt: skip
_GRADES = [("best", "Best", "--g-best"), ("good", "Good", "--g-good"),
           ("inaccuracy", "Inaccuracy", "--g-mid"), ("mistake", "Mistake", "--g-mistake"),
           ("blunder", "Blunder", "--g-blunder")]  # fmt: skip


def _chart(title: str, sub: str, body: str, table: str = "") -> str:
    data = f'<details class="data"><summary>Table</summary>{table}</details>' if table else ""
    return f'<div class="chart"><h3>{title}</h3><p class="sub">{sub}</p>{body}{data}</div>'


def _variant_section(variant: str, lg: dict[str, Any], min_hands: int, min_dec: int) -> str:
    label = "Four-handed" if variant == "four_handed" else "Two-handed"
    rows, pool = lg["rows"], lg["pool"]
    graded = [r for r in rows if "skill" in r]
    tiles = "".join(
        f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div></div>'
        for k, v in (("Players", pool["players"]), ("Hands", pool["hands"]),
                     ("Graded decisions", pool["decisions"]),
                     ("The bot's rating", lg["bot_rating"]),
                     ("Everyone's net / hand", _num(pool["net"], 2, True)))
    )  # fmt: skip
    charts = []
    if graded:
        items = sorted(graded, key=lambda r: -r["skill"]["rating"])
        charts.append(_chart(
            "Rating against the bot",
            "Filled: skill rating (own moves, average luck); hollow: results rating "
            "(luck included). The bot is 1500.",
            forest([{"name": r["player"], "value": r["skill"]["rating"],
                     "lo": r["skill"]["rating_lo"], "hi": r["skill"]["rating_hi"],
                     "raw": r["results"]["rating"], "few": r["hands"] < min_hands,
                     "tip": f"{r['player']}: skill {r['skill']['rating']} "
                            f"({r['skill']['rating_lo']} to {r['skill']['rating_hi']}), "
                            f"results {r['results']['rating']}, {r['hands']} hands; "
                            f"wins {100 * r['skill']['match_p']:.1f}% of matches to "
                            f"{lg['target']} at this skill"} for r in items],
                   ref=lg["bot_rating"], ref_label="bot", axis_label="Elo-scale rating"),
            _table(["Player", "Skill", "90%", "Match wins expected", "Results", "90%"],
                   [[_e(r["player"]), str(r["skill"]["rating"]),
                     f"{r['skill']['rating_lo']} to {r['skill']['rating_hi']}",
                     f"{100 * r['skill']['match_p']:.1f}%", str(r["results"]["rating"]),
                     f"{r['results']['rating_lo']} to {r['results']['rating_hi']}"]
                    for r in items]),
        ))  # fmt: skip
        items = sorted(graded, key=lambda r: r["lost_decision"]["shrunk"])
        charts.append(_chart(
            "Following the math",
            "Points given up per decision (first choices; lower is better). Filled: shrunk "
            "toward everyone's; hollow: raw.",
            forest([{"name": r["player"], "value": r["lost_decision"]["shrunk"],
                     "lo": r["lost_decision"]["lo"], "hi": r["lost_decision"]["hi"],
                     "raw": r["lost_decision"]["value"],
                     "few": r["lost_decision"]["n"] < min_dec,
                     "tip": f"{r['player']}: {r['lost_decision']['shrunk']:.3f} shrunk, "
                            f"{r['lost_decision']['value']:.3f} raw over "
                            f"{r['lost_decision']['n']} decisions; agrees with the "
                            f"analysis {100 * r['agree']['value']:.0f}%"} for r in items],
                   ref=pool["lost_decision"], ref_label="everyone", digits=3,
                   axis_label="points given up per decision"),
            _table(["Player", "Shrunk", "Raw", "Bids", "Play", "Agrees", "Decisions"],
                   [[_e(r["player"]), _num(r["lost_decision"]["shrunk"], 3),
                     _pm(r["lost_decision"], 3), _pm(r.get("lost_bid"), 3),
                     _pm(r.get("lost_play"), 3), _pm(r["agree"], pct=True),
                     str(r["lost_decision"]["n"])] for r in items]),
        ))  # fmt: skip
        items = sorted(graded, key=lambda r: -(r["luck"]["total"]["value"] or 0))
        charts.append(_chart(
            "Luck against skill",
            "Right: luckier deals and breaks. Up: fewer points given up a hand. "
            "Hairlines are &plusmn;1 SE.",
            scatter([{"name": r["player"], "x": r["luck"]["total"]["value"],
                      "x_se": r["luck"]["total"]["se"], "y": r["lost_hand"]["value"],
                      "y_se": r["lost_hand"]["se"], "few": r["graded_hands"] < min_hands,
                      "tip": f"{r['player']}: luck {r['luck']['total']['value']:+.2f} a hand "
                             f"(deal {r['luck']['deal']['value']:+.2f}, after "
                             f"{r['luck']['after']['value']:+.2f}); gives up "
                             f"{r['lost_hand']['value']:.2f} a hand; {r['graded_hands']} "
                             "hands"} for r in items],
                    x_label="luck, points a hand", y_label="points given up a hand",
                    y_ref=pool["lost_hand"]),
            _table(["Player (luckiest first)", "Luck / hand", "Deal", "After the deal",
                    "Given up / hand"],
                   [[_e(r["player"]), _pm(r["luck"]["total"], signed=True),
                     _pm(r["luck"]["deal"], signed=True), _pm(r["luck"]["after"], signed=True),
                     _pm(r["lost_hand"])] for r in items]),
        ))  # fmt: skip
    items = sorted(rows, key=lambda r: -(r["help"]["total"]["value"] or 0))
    charts.append(_chart(
        "AI use",
        "Help asked for per hand, most first.",
        _key(_HELP) + stacked([{"name": r["player"], "few": r["hands"] < min_hands,
                                "values": {k: r["help"][k]["value"] or 0 for k, _, _ in _HELP}}
                               for r in items], _HELP, axis_label="per hand"),
        _table(["Player", "Hints", "Review game", "Coach questions", "Undos",
                "Given up: hinted decisions", "Unhinted"],
               [[_e(r["player"]), _pm(r["help"]["hints"]), _pm(r["help"]["reviews"]),
                 _pm(r["help"]["coach"]), _pm(r["help"]["undos"]),
                 _pm((r.get("hinted") or {}).get("hinted"), 3),
                 _pm((r.get("hinted") or {}).get("unhinted"), 3)] for r in items]),
    ))  # fmt: skip
    if graded:
        items = sorted(graded, key=lambda r: r["lost_decision"]["shrunk"])
        charts.append(_chart(
            "Grade mix",
            "Share of decisions by grade (first choices), in the order above.",
            _key(_GRADES) + stacked([{"name": r["player"], "values": r["grades"],
                                      "few": r["lost_decision"]["n"] < min_dec}
                                     for r in items], _GRADES, axis_label="share of decisions",
                                    share=True),
            _table(["Player", *[lab for _, lab, _ in _GRADES]],
                   [[_e(r["player"]), *[str(r["grades"].get(k, 0)) for k, _, _ in _GRADES]]
                    for r in items]),
        ))  # fmt: skip
    return (f'<section class="card league"><h2>{label} league</h2>'
            f'<div class="tiles">{tiles}</div><h3>Leaderboard (by skill rating)</h3>'
            f"{_leaderboard(lg, min_hands)}"
            f'<div class="charts">{"".join(charts)}</div></section>')  # fmt: skip


def render_league(data: dict[str, Any]) -> str:
    """Render the league sections of :func:`~cardsim.analysis.players.player_stats` output.

    Parameters
    ----------
    data : dict
        ``player_stats`` output; without ``league`` (older files) nothing is drawn.

    Returns
    -------
    str
        HTML: a note and one section per variant.
    """
    lg = data.get("league")
    if not lg:
        return ""
    min_h, min_d = int(data.get("min_hands") or 5), int(data.get("min_decisions") or 10)
    order = sorted(lg, key=lambda v: v != "two_handed")
    return f'<p class="sub">{LEAGUE_NOTE}</p>' + "".join(
        _variant_section(v, lg[v], min_h, min_d) for v in order
    )
