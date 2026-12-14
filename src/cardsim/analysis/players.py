"""Player stats from the web app's hand logs: how each player does, and where they lose points.

Two layers, both offline (``cardsim players``):

* **Base stats** (:func:`hand_facts`, no analysis): hands, matches and match wins,
  points for and against per hand, how often the player calls, orders up or goes alone,
  how often they make it as the maker, euchres suffered and inflicted, marches.
* **Graded decisions** (:func:`grade_hand`): every decision the human made, graded with
  the variant's ``review_hand`` exactly as the Review game button grades it, on what
  they could see then. Every line of play is graded, including lines later undone, and
  each position counts once: its **first choice** (the move made before any undo,
  where the real mistakes are) and its **final** move. Graded hands are kept as
  decision-table rows (:mod:`cardsim.data.human`; one Parquet file per hand and
  setting), so reruns only grade new hands (:func:`grade_all`). Grading needs the
  ``data`` extra.

:func:`player_stats` combines them per player and variant: points given up per decision
(bidding, discards and card play apart), the grade mix, agreement with the analysis'
best move, the biggest leaks by decision type, call rate against the point count (and
the CFR bidder's call probability, four-handed), luck against skill, and the trend by
month, the pace of play, and the league across players
(:mod:`cardsim.analysis.player_league`: shrunk rankings, luck apart from skill, ratings
against the bots). Every mean and rate carries its standard error and sample size, and
is flagged ``few`` when the sample is small (:data:`MIN_DECISIONS`, :data:`MIN_HANDS`,
or the ``min_decisions`` / ``min_hands`` arguments): small samples read as uncertain,
they are not hidden.

Units: ``ev`` and ``ev_lost`` are the player's (four-handed: their side's) expected net
points for the hand, as in the review.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardsim.analysis.hand_logs import _seconds, help_events, load_hands, rebuild
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables
from cardsim.games.euchre.two_handed.tracker import parse_card

__all__ = [
    "GRADE_VERSION",
    "MIN_DECISIONS",
    "MIN_HANDS",
    "TEST_PLAYERS",
    "build_players",
    "grade_all",
    "grade_hand",
    "hand_facts",
    "player_stats",
]

log = logging.getLogger(__name__)

GRADE_VERSION = 2
"""int: Version of a graded hand's positions (2: built from decision-table rows)."""

MIN_DECISIONS = 10
"""int: Default: fewer decisions than this and a per-decision figure is flagged ``few``."""

MIN_HANDS = 5
"""int: Default: fewer hands than this and a per-hand figure is flagged ``few``."""

TEST_PLAYERS = ("overlord_claudius",)
"""tuple of str: Test players (Claude's smoke-test invite) left out of the stats by default."""

GRADES = ("best", "good", "inaccuracy", "mistake", "blunder")
"""tuple of str: Grades of unforced decisions, best first (``forced`` are left out)."""

COUNT_BINS = ((None, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, None))
"""tuple: Point-count ranges (inclusive) for the call-rate table."""


# ------------------------------------------------------------------ hand facts
def hand_facts(record: dict[str, Any]) -> dict[str, Any] | None:
    """Return the outcome of a finished hand from the player's seat (no analysis).

    Parameters
    ----------
    record : dict
        A hand record (:mod:`cardsim.web.hand_log`).

    Returns
    -------
    dict or None
        ``None`` for an abandoned hand. Otherwise ``for`` and ``against`` (points
        scored by the player's side and the other side), ``net``, ``maker`` (``"me"``,
        ``"partner"``, ``"them"`` or ``None`` if everyone passed), ``made``,
        ``march``, ``alone`` (the maker went alone), ``i_ordered`` (four-handed: the
        player ordered up in round 1), ``i_called`` (named trump in the last round:
        two-handed any call, four-handed round 2), ``i_alone``, ``match_over`` and
        ``match_won``.
    """
    if record.get("status") != "finished":
        return None
    hand = rebuild(record)
    s, game, seat = hand.state, hand.game, record["seat"]
    pts = game.returns(s)
    four = record["variant"] == "four_handed"
    total = sum(s.tricks_won)
    if four:
        partner = (seat + 2) & 3
        opp = (seat + 1) & 3
        maker = s.maker
        side_tricks = s.tricks_won[maker & 1] if maker >= 0 else 0
        mine = [a for p, a in record["actions"] if p == seat]
        from cardsim.games.euchre.four_handed.game import (
            CALL_ALONE_BASE,
            CALL_BASE,
            ORDER_ALONE,
            ORDER_UP,
        )

        ordered = any(a in (ORDER_UP, ORDER_ALONE) for a in mine)
        called = any(CALL_BASE <= a < CALL_ALONE_BASE + 4 for a in mine)
        i_alone = maker == seat and bool(s.alone)
        alone = bool(s.alone)
        who = (
            None
            if maker < 0
            else "me"
            if maker == seat
            else "partner"
            if maker == partner
            else "them"
        )
    else:
        opp = 1 - seat
        maker = s.caller
        side_tricks = s.tricks_won[maker] if maker >= 0 else 0
        ordered, called, alone, i_alone = False, maker == seat, False, False
        who = None if maker < 0 else "me" if maker == seat else "them"
    made = bool(maker >= 0 and pts[maker] > 0)
    scores = record.get("scores_after") or {}
    mine_key, theirs_key = ("us", "them") if four else ("you", "bot")
    match_over = bool(record.get("match_over"))
    return {
        "for": float(pts[seat]),
        "against": float(pts[opp]),
        "net": float(pts[seat] - pts[opp]),
        "maker": who,
        "made": made,
        "march": bool(maker >= 0 and side_tricks == total),
        "alone": alone,
        "i_ordered": ordered,
        "i_called": called,
        "i_alone": i_alone,
        "match_over": match_over,
        "match_won": match_over and scores.get(mine_key, 0) > scores.get(theirs_key, 0),
    }


# ------------------------------------------------------------------ grading
def _bin(count: int | None) -> str | None:
    if count is None:
        return None
    for lo, hi in COUNT_BINS:
        if (lo is None or count >= lo) and (hi is None or count <= hi):
            return f"≤{hi}" if lo is None else f"{lo}+" if hi is None else f"{lo}-{hi}"
    return None


def _bid_features(variant: str, before: Any, move: str) -> dict[str, Any]:
    """Seat, round and point count of a bid decision (the count of the best suit)."""
    s, seat = before.state, before.seat
    if variant == "two_handed":
        from cardsim.games.euchre.two_handed.agents import call_count
        from cardsim.games.euchre.two_handed.game import Phase

        role = "non-dealer" if s.phase == Phase.BID_NON_DEALER else "dealer"
        count = max(call_count(s, seat, t) for t in range(4))
        return {"round": 1, "seat_role": role, "count": int(count)}
    from cardsim.games.euchre.four_handed.agents import bid_count
    from cardsim.games.euchre.four_handed.game import Phase

    up = EUCHRE_SPEC.suit(s.upcard)
    rnd = 1 if s.phase == Phase.BID_R1 else 2
    suits = [up] if rnd == 1 else [t for t in range(4) if t != up]
    count = max(bid_count(s, seat, t) for t in suits)
    role = ("dealer", "1st (left of dealer)", "2nd (dealer's partner)",
            "3rd (right of dealer)")[(seat - s.dealer) & 3]  # fmt: skip
    return {"round": rnd, "seat_role": role, "count": int(count), "alone": "alone" in move}


def _play_type(before: Any, move: str) -> str:
    """``lead``, ``follow suit``, ``trump in`` (void, trumped) or ``throw off``."""
    s = before.state
    if not s.trick:
        return "lead"
    t = trump_tables(s.trump)
    led, card = t.eff_suit[s.trick[0]], parse_card(move)
    if t.eff_suit[card] == led:
        return "follow suit"
    return "trump in" if t.eff_suit[card] == s.trump else "throw off"


def _category(variant: str, kind: str, f: dict[str, Any]) -> str:
    if kind == "bid":
        rnd = f"round {f['round']}, " if variant == "four_handed" else ""
        return f"bid: {rnd}{f['seat_role']}, count {_bin(f['count'])}"
    if kind == "discard":
        return "discard"
    return f"play: {f['play_type']}" + (" (trick 1)" if f.get("trick") == 1 else "")


def grade_hand(record: dict[str, Any], *, n_samples: int = 200) -> dict[str, Any]:
    """Grade every decision of a logged hand, first choices and final moves.

    The grading is :func:`cardsim.data.human.human_rows` (the decision table's rows);
    this returns the positions those rows describe.

    Parameters
    ----------
    record : dict
        A hand record.
    n_samples : int, default 200
        Worlds per decision (the Hint panel's default).

    Returns
    -------
    dict
        ``hand_id``, ``seq``, ``n_samples``, ``grade_version`` and ``positions``
        (:func:`cardsim.data.human.positions_from_rows`): one per position the human
        decided at (in play order), with ``at`` (action index), ``kind``, the features,
        ``category``, ``first`` (the first move made there, graded: ``move``, ``best``,
        ``ev_move``, ``ev_best``, ``ev_lost``, ``grade``, ``forced``, ``close_call``,
        ``cfr_call_p`` for four-handed bids) and ``final`` (the same for the move the
        hand kept, or ``None`` if an undo went back past this position).
    """
    from cardsim.data.human import human_rows

    _, rows = human_rows(record, n_samples=n_samples)
    return _graded_hand(record, n_samples, [r.model_dump() for r in rows])


def _graded_hand(
    record: dict[str, Any], n_samples: int, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    from cardsim.data.human import positions_from_rows

    return {"hand_id": record["hand_id"], "seq": record.get("seq", 1), "n_samples": n_samples,
            "grade_version": GRADE_VERSION, "positions": positions_from_rows(rows)}  # fmt: skip


def _table_paths(cache_dir: Path, record: dict[str, Any], n_samples: int) -> tuple[Path, Path]:
    """Return the hand's ``deals`` and ``decisions`` files in the cache."""
    from cardsim.data.human import LABEL_VERSION

    name = f"{record['hand_id']}-{record.get('seq', 1)}-w{n_samples}-{LABEL_VERSION}.parquet"
    part = f"variant={record['variant']}"
    return cache_dir / "deals" / part / name, cache_dir / "decisions" / part / name


def _grade_to_cache(
    args: tuple[dict[str, Any], int, str],
) -> tuple[str, dict[str, Any] | None, str | None]:
    record, n_samples, cache = args
    from cardsim.data.human import human_rows
    from cardsim.data.rows import write_table

    try:
        deal, rows = human_rows(record, n_samples=n_samples)
        deal_path, dec_path = _table_paths(Path(cache), record, n_samples)
        write_table("deals", [deal], deal_path)
        tmp = dec_path.with_name(dec_path.name + ".tmp")
        write_table("decisions", rows, tmp, variant=record["variant"])
        tmp.replace(dec_path)  # the decisions file marks the hand graded
    except Exception as exc:  # one bad record must not stop the batch
        return record["hand_id"], None, f"{type(exc).__name__}: {exc}"
    return record["hand_id"], _graded_hand(record, n_samples, [r.model_dump() for r in rows]), None


def _prune(cache: Path, record: dict[str, Any], n_samples: int) -> None:
    """Drop the hand's rows graded from an older copy of its record (another ``seq``)."""
    for path in _table_paths(cache, record, n_samples):
        hand, rest = record["hand_id"], path.name.split("-w", 1)
        for old in path.parent.glob(f"{hand}-*-w{rest[-1]}"):
            seq = old.name[len(hand) + 1 :].split("-w", 1)[0]
            if old != path and seq.isdigit():
                old.unlink()


def grade_all(
    hands: list[dict[str, Any]],
    cache_dir: str | Path,
    *,
    n_samples: int = 200,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
    failures: list[dict[str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Grade hands into decision-table rows, reusing graded hands; return them by ``hand_id``.

    Parameters
    ----------
    hands : list of dict
        Hand records (:func:`~cardsim.analysis.hand_logs.load_hands`).
    cache_dir : str or Path
        The graded rows: ``deals/variant=<v>/`` and ``decisions/variant=<v>/``, one
        Parquet file per hand in each, named by hand id, ``seq``, worlds and
        :data:`cardsim.data.human.LABEL_VERSION` (``cardsim data check`` reads them).
        A hand counts as graded once its ``decisions`` file exists.
    n_samples : int, default 200
        Worlds per decision.
    workers : int, default 1
        Processes grading at once.
    progress : callable, optional
        Called as ``progress(done, total)`` after each newly graded hand.
    failures : list, optional
        Hands that fail to grade are appended here as ``{"hand_id", "error"}``.

    Returns
    -------
    dict
        ``hand_id`` -> :func:`grade_hand` output. Hands that fail to grade are logged
        (and added to ``failures``) and left out.
    """
    import pyarrow.parquet as pq

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, Any]] = {}
    todo = []
    for r in hands:
        path = _table_paths(cache, r, n_samples)[1]
        if path.exists():
            try:
                out[r["hand_id"]] = _graded_hand(r, n_samples, pq.read_table(path).to_pylist())
                continue
            except Exception:  # unreadable: grade it again
                pass
        todo.append((r, n_samples, str(cache)))
    results: Iterable[tuple[str, dict[str, Any] | None, str | None]]
    if workers > 1 and len(todo) > 1:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_grade_to_cache, todo)
    else:
        pool = None
        results = map(_grade_to_cache, todo)
    by_id = {r["hand_id"]: r for r, _, _ in todo}
    try:
        for i, (hand_id, g, err) in enumerate(results, 1):
            if g is None:
                log.warning("hand %s not graded: %s", hand_id, err)
                if failures is not None:
                    failures.append({"hand_id": hand_id, "error": str(err)})
            else:
                out[hand_id] = g
                _prune(cache, by_id[hand_id], n_samples)
            if progress is not None:
                progress(i, len(todo))
    finally:
        if pool is not None:
            pool.shutdown()
    return out


# ------------------------------------------------------------------ stats
def _mean(values: list[float], min_n: int = MIN_DECISIONS) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"value": None, "se": None, "n": 0, "few": True}
    m = sum(values) / n
    se = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n) if n > 1 else None
    return {"value": round(m, 4), "se": None if se is None else round(se, 4), "n": n,
            "few": n < min_n}  # fmt: skip


def _rate(flags: list[bool], min_n: int = MIN_DECISIONS) -> dict[str, Any]:
    n = len(flags)
    if n == 0:
        return {"value": None, "se": None, "n": 0, "few": True}
    p = sum(flags) / n
    return {"value": round(p, 4), "se": round(math.sqrt(p * (1 - p) / n), 4), "n": n,
            "few": n < min_n}  # fmt: skip


def _month(record: dict[str, Any]) -> str:
    return str(record.get("started", ""))[:7] or "unknown"


def _decision_stats(rows: list[dict[str, Any]], which: str, min_d: int) -> dict[str, Any]:
    """Per-kind figures over unforced decisions (``which``: ``first`` or ``final``)."""
    out: dict[str, Any] = {}
    for kind in ("all", "bid", "discard", "play"):
        sel = [r[which] for r in rows if r[which] is not None and not r[which]["forced"]
               and (kind == "all" or r["kind"] == kind)]  # fmt: skip
        if kind == "discard" and not sel:
            continue
        out[kind] = {
            "ev_lost": _mean([g["ev_lost"] for g in sel], min_d),
            "agree": _rate([g["move"] == g["best"] for g in sel], min_d),
            "grades": {k: sum(g["grade"] == k for g in sel) for k in GRADES},
        }
    return out


def _leaks(rows: list[dict[str, Any]], min_d: int, top: int = 12) -> list[dict[str, Any]]:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if not r["first"]["forced"]:
            by[r["category"]].append(r["first"]["ev_lost"])
    leaks = [{"category": c, "total": round(sum(v), 3), **_mean(v, min_d)} for c, v in by.items()]
    leaks.sort(key=lambda x: -x["total"])
    return leaks[:top]


def _call_table(rows: list[dict[str, Any]], min_d: int) -> list[dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["kind"] == "bid" and not r["first"]["forced"]:
            by[_bin(r["count"]) or "?"].append(r)
    table = []
    for lo, hi in COUNT_BINS:
        label = _bin(lo if lo is not None else hi)
        sel = by.get(label or "", [])
        if not sel:
            continue
        cfr = [r["first"]["cfr_call_p"] for r in sel if "cfr_call_p" in r["first"]]
        table.append({
            "count": label,
            "n": len(sel),
            "you_call": _rate([r["first"]["move"] != "pass" for r in sel], min_d),
            "best_calls": _rate([r["first"]["best"] != "pass" for r in sel], min_d),
            "cfr_call_p": _mean(cfr, min_d) if cfr else None,
            "ev_lost": _mean([r["first"]["ev_lost"] for r in sel], min_d),
        })  # fmt: skip
    return table


def _bot(record: dict[str, Any]) -> str:
    """Return the opposing bot of a hand, from its settings (four-handed: player and bidder)."""
    st = record.get("settings") or {}
    bot = str(st.get("bot", "?"))
    return f"{bot} + {st['bidder']} bids" if st.get("bidder") else bot


def _pace(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Seconds between the player's moves (the first from the hand's start)."""
    gaps = []
    for r in recs:
        prev = _seconds(r.get("started"))
        for t in sorted(x for m in r.get("moves") or [] if (x := _seconds(m.get("t"))) is not None):
            if prev is not None and 0 <= t - prev < 3600:
                gaps.append(t - prev)
            prev = t
    if not gaps:
        return {"median": None, "q1": None, "q3": None, "n": 0}
    gaps.sort()

    def q(f: float) -> float:
        i = f * (len(gaps) - 1)
        lo = math.floor(i)
        return gaps[lo] + (gaps[min(lo + 1, len(gaps) - 1)] - gaps[lo]) * (i - lo)

    return {"median": round(q(0.5), 2), "q1": round(q(0.25), 2), "q3": round(q(0.75), 2),
            "n": len(gaps)}  # fmt: skip


def player_stats(
    hands: list[dict[str, Any]],
    graded: dict[str, dict[str, Any]] | None = None,
    *,
    min_decisions: int = MIN_DECISIONS,
    min_hands: int = MIN_HANDS,
) -> dict[str, Any]:
    """Combine hand records (and their grades) into stats per player and variant.

    Parameters
    ----------
    hands : list of dict
        Hand records (finished and abandoned).
    graded : dict, optional
        :func:`grade_all` output; without it only the base stats are filled.
    min_decisions : int, default :data:`MIN_DECISIONS`
        Per-decision figures on fewer decisions than this are flagged ``few``.
    min_hands : int, default :data:`MIN_HANDS`
        Per-hand figures on fewer hands than this are flagged ``few``.

    Returns
    -------
    dict
        ``generated``, ``min_decisions``, ``min_hands``, ``players`` and ``league``.
        ``players`` has one entry per (player, variant) with ``hands``, ``abandoned``,
        ``bots`` (hands per opposing bot), ``base``, ``help`` (counts of ``hints``,
        ``reviews`` (Review game clicks), ``coach`` (typed questions) and
        ``coach_reviews`` (the coach's review write-ups) over every record, abandoned
        ones too; see :func:`~cardsim.analysis.hand_logs.help_events`), ``undos``,
        ``pace`` (seconds between moves: ``median``, ``q1``, ``q3``, ``n``), ``series``
        (one entry per finished hand in time order: ``t``, ``bot``, ``net``, ``won``,
        help counts, ``undos`` and, graded, ``deal_value``, ``lost_first``,
        ``lost_final``, ``luck_after_deal``, ``decisions``) and, with grades,
        ``graded_hands``, ``n_samples``, ``first`` and ``final`` (per decision kind:
        ``ev_lost``, ``agree``, ``grades``), ``lost_per_hand``, ``leaks``, ``calls``,
        ``undo`` (positions changed by an undo and the points it saved), ``hinted``
        (points given up on first choices made after a hint, and without one),
        ``luck`` and ``trend``. Means and rates are ``{"value", "se", "n", "few"}``.
        ``league`` is :func:`cardsim.analysis.player_league.league` of the entries.
    """
    from cardsim.analysis.player_league import league

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in hands:
        groups[(str(r.get("player", "?")), r["variant"])].append(r)
    players = []
    for (player, variant), recs in sorted(groups.items()):
        recs = sorted(recs, key=lambda r: str(r.get("started", "")))
        facts = [(r, f) for r in recs if (f := hand_facts(r)) is not None]
        fs = [f for _, f in facts]
        n = len(fs)
        matches_done = [f for f in fs if f["match_over"]]
        makers = [f for f in fs if f["maker"] == "me"]
        side_made = [f for f in fs if f["maker"] in ("me", "partner")]
        theirs = [f for f in fs if f["maker"] == "them"]
        base = {
            "matches": len({r.get("match_id") for r, _ in facts}),
            "matches_finished": len(matches_done),
            "match_wins": sum(f["match_won"] for f in matches_done),
            "match_win_rate": _rate([f["match_won"] for f in matches_done], min_hands),
            "points_for": _mean([f["for"] for f in fs], min_hands),
            "points_against": _mean([f["against"] for f in fs], min_hands),
            "net": _mean([f["net"] for f in fs], min_hands),
            "won": _rate([f["net"] > 0 for f in fs], min_hands),
            "maker_rate": _rate([f["maker"] == "me" for f in fs], min_hands),
            "made_as_maker": _rate([f["made"] for f in makers], min_hands),
            "euchred_rate": _rate([not f["made"] for f in side_made], min_hands),
            "euchres_suffered": sum(not f["made"] for f in side_made),
            "euchres_inflicted": sum(not f["made"] for f in theirs),
            "marches": sum(f["march"] for f in side_made),
        }
        if variant == "four_handed":
            base.update(
                order_up_rate=_rate([f["i_ordered"] for f in fs], min_hands),
                call_r2_rate=_rate([f["i_called"] for f in fs], min_hands),
                alone_rate=_rate([f["i_alone"] for f in fs], min_hands),
                passed_out=sum(f["maker"] is None for f in fs),
            )
        else:
            base["call_rate"] = _rate([f["i_called"] for f in fs], min_hands)
        helps = {r["hand_id"]: help_events(r) for r in recs}
        bots: dict[str, int] = defaultdict(int)
        for r, _ in facts:
            bots[_bot(r)] += 1
        series = [
            {"t": str(r.get("started", "")), "bot": _bot(r), "target": r.get("target"),
             "net": f["net"], "won": f["net"] > 0,
             **{k: len(helps[r["hand_id"]][k]) for k in ("hints", "reviews", "coach")},
             "undos": len(r.get("undos") or [])}
            for r, f in facts
        ]  # fmt: skip
        entry: dict[str, Any] = {"player": player, "variant": variant, "hands": n,
                                 "abandoned": len(recs) - n, "bots": dict(bots), "base": base,
                                 "help": {k: sum(len(h[k]) for h in helps.values())
                                          for k in ("hints", "reviews", "coach",
                                                    "coach_reviews")},
                                 "undos": sum(len(r.get("undos") or []) for r in recs),
                                 "pace": _pace(recs), "series": series}  # fmt: skip
        if graded:
            g_recs = [(r, graded[r["hand_id"]]) for r in recs if r["hand_id"] in graded]
            hinted = {(r["hand_id"], h["at"]) for r in recs for h in helps[r["hand_id"]]["hints"]}
            rows = [{**p, "month": _month(r), "hinted": (r["hand_id"], p["at"]) in hinted}
                    for r, g in g_recs for p in g["positions"]]  # fmt: skip
            entry.update(_graded_stats(g_recs, rows, {r["hand_id"]: f for r, f in facts},
                                       min_decisions, min_hands))  # fmt: skip
            per_hand = entry.pop("_per_hand")
            for (r, _), s in zip(facts, series, strict=True):
                s.update(per_hand.get(r["hand_id"], {}))
        players.append(entry)
    return {"generated": datetime.now(UTC).isoformat(timespec="seconds"),
            "min_decisions": min_decisions, "min_hands": min_hands,
            "players": players, "league": league(players, min_hands=min_hands,
                                                 min_decisions=min_decisions)}  # fmt: skip


def _graded_stats(
    g_recs: list[tuple[dict[str, Any], dict[str, Any]]],
    rows: list[dict[str, Any]],
    facts: dict[str, dict[str, Any]],
    min_d: int,
    min_h: int,
) -> dict[str, Any]:
    lost_first, luck, deal, after = [], [], [], []
    per_hand: dict[str, dict[str, Any]] = {}
    for r, g in g_recs:
        pos = g["positions"]
        if not pos:
            continue
        lf = sum(p["first"]["ev_lost"] for p in pos)
        lost_first.append(lf)
        f = facts.get(r["hand_id"])
        if f is None:
            continue
        value = pos[0]["first"]["ev_best"]
        lost_final = sum(p["final"]["ev_lost"] for p in pos if p["final"] is not None)
        deal.append(value)
        luck.append(f["net"] - (value - lost_final))
        after.append(lost_final)
        per_hand[r["hand_id"]] = {
            "deal_value": round(value, 4), "lost_first": round(lf, 4),
            "lost_final": round(lost_final, 4), "luck_after_deal": round(luck[-1], 4),
            "decisions": sum(not p["first"]["forced"] for p in pos)}  # fmt: skip
    changed = [
        p for p in rows if p["final"] is not None and p["final"]["move"] != p["first"]["move"]
    ]
    trend = []
    for month in sorted({p["month"] for p in rows}):
        sel = [
            p["first"]["ev_lost"] for p in rows if p["month"] == month and not p["first"]["forced"]
        ]
        trend.append({"month": month, **_mean(sel, min_d)})
    unforced = [p for p in rows if not p["first"]["forced"]]
    return {
        "graded_hands": len(g_recs),
        "n_samples": g_recs[0][1]["n_samples"] if g_recs else None,
        "first": _decision_stats(rows, "first", min_d),
        "final": _decision_stats(rows, "final", min_d),
        "lost_per_hand": _mean(lost_first, min_h),
        "leaks": _leaks(rows, min_d),
        "calls": _call_table(rows, min_d),
        "undo": {
            "changed": len(changed),
            "saved": round(sum(p["first"]["ev_lost"] - p["final"]["ev_lost"] for p in changed), 3),
        },
        "hinted": {
            "hinted": _mean([p["first"]["ev_lost"] for p in unforced if p.get("hinted")], min_d),
            "unhinted": _mean(
                [p["first"]["ev_lost"] for p in unforced if not p.get("hinted")], min_d
            ),
        },
        "luck": {
            "deal_value": _mean(deal, min_h),
            "lost_final": _mean(after, min_h),
            "luck_after_deal": _mean(luck, min_h),
        },
        "trend": trend,
        "_per_hand": per_hand,
    }


# ------------------------------------------------------------------ build + page
def build_players(
    logs: str | Path | Iterable[str | Path],
    out_dir: str | Path,
    *,
    n_samples: int = 200,
    workers: int = 1,
    grade: bool = True,
    progress: Callable[[int, int], None] | None = None,
    min_decisions: int = MIN_DECISIONS,
    min_hands: int = MIN_HANDS,
    exclude: Iterable[str] = TEST_PLAYERS,
) -> dict[str, Any]:
    """Load hand logs, grade them (cached) and write ``players.json`` and ``players.html``.

    Parameters
    ----------
    logs : str, Path or iterable of them
        Hand-log files or folders (a copy of the hosted ``/data/hand_logs``).
    out_dir : str or Path
        Output folder; graded hands are cached in its ``graded/`` folder.
    n_samples : int, default 200
        Worlds per decision.
    workers : int, default 1
        Processes grading at once.
    grade : bool, default True
        Grade decisions; off, only the base stats (seconds, not minutes).
    progress : callable, optional
        ``progress(done, total)`` while grading.
    min_decisions, min_hands : int
        Sample sizes below which figures are flagged ``few`` (:func:`player_stats`).
    exclude : iterable of str, default :data:`TEST_PLAYERS`
        Players (any case) left out of grading and the stats.

    Returns
    -------
    dict
        :func:`player_stats` output (also in ``players.json``), with ``excluded``: how
        many hands were left out, ``ungraded``: how many failed to grade (``None``
        without grading) and ``ungraded_hands``: their ``hand_id`` and error.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hands = load_hands(logs)
    skip = {str(n).casefold() for n in exclude}
    kept = [r for r in hands if str(r.get("player", "")).casefold() not in skip]
    excluded, hands = len(hands) - len(kept), kept
    failures: list[dict[str, str]] = []
    graded = (grade_all(hands, out / "graded", n_samples=n_samples, workers=workers,
                        progress=progress, failures=failures) if grade else None)  # fmt: skip
    data = player_stats(hands, graded, min_decisions=min_decisions, min_hands=min_hands)
    data["n_samples"] = n_samples if grade else None
    data["excluded"] = excluded
    data["ungraded"] = len(failures) if grade else None
    data["ungraded_hands"] = failures
    (out / "players.json").write_text(json.dumps(data, indent=1))
    from cardsim.analysis.players_page import render_players_html

    (out / "players.html").write_text(render_players_html(data))
    return data
