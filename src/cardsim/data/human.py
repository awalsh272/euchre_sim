"""Decision rows from the web app's hand logs: every decision a person made, graded.

:func:`human_rows` grades a logged hand exactly as the Review game button does (the
variant's ``review_hand``, on what the player could see then) and returns its
:class:`~cardsim.data.schemas.DealRow` and one labelled
:class:`~cardsim.data.schemas.DecisionRow` per position the player decided at, with
``source="human"`` and the player as ``actor``. Every line of play counts, including
lines later undone, and each position once:

* ``final``: a move of the hand as it ended (``at`` indexes the deal's ``actions``);
* ``first``: the first move made at a ``final`` position, when an undo changed it (same
  ``at``);
* ``undone``: a position only an undone line reached (``line_no`` is the undo it
  belongs to, ``at`` indexes that line's actions).

Rows are in play order, a ``first`` row right after its ``final`` row.
:func:`positions_from_rows` turns them back into the positions the player stats read
(:mod:`cardsim.analysis.players`). Labels are the advice's: ``ev`` per legal move (the
player's, four-handed their side's, expected net points), ``pimc_action`` the top one,
and four-handed bids keep the CFR bidder's pick and probabilities in ``advice_action``
and ``advice_p``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import cardsim
from cardsim.analysis.hand_logs import lines, rebuild, review_record
from cardsim.analysis.players import _bid_features, _category, _play_type
from cardsim.core.config import config_to_dict
from cardsim.data import schemas as S
from cardsim.data.replay import decision_context, infoset_from_state, legal_moves
from cardsim.web.hand_log import git_sha

__all__ = ["LABEL_VERSION", "human_rows", "positions_from_rows", "record_sha256"]

LABEL_VERSION = "review-2"
"""str: ``label_version`` of graded human rows (bump to regrade every hand)."""


def _ids(names: list[str], legal: list[int], options: Any) -> dict[str, int]:
    """Map the advice's move names (bids may name just the suit) to action ids."""
    by_name = dict(zip(names, legal, strict=True))
    out = {}
    for name in options:
        a = by_name.get(name, by_name.get(f"call {name}"))
        if a is None:
            raise ValueError(f"advice option {name!r} is not a legal move {names}")
        out[name] = a
    return out


def _option_ids(names: list[str], legal: list[int], options: dict[str, Any]) -> dict[str, int]:
    out = _ids(names, legal, options)
    if sorted(out.values()) != legal:
        raise ValueError(f"the advice's options {sorted(options)} are not the legal moves")
    return out


def _row(record: dict[str, Any], hand: Any, line: str, line_no: int,
         graded: tuple[dict[str, Any], Any, dict[str, Any]], common: dict[str, Any],
         n_samples: int, features: dict[str, Any]) -> S.DecisionRow:  # fmt: skip
    d, before, a = graded
    variant, game, state, seat = record["variant"], hand.game, before.state, record["seat"]
    legal, names = legal_moves(game, state)
    ids = _option_ids(names, legal, a["options"])
    opts = {ids[n]: o for n, o in a["options"].items()}
    ev = [float(opts[m]["ev"]) for m in legal]
    value = max(ev)
    action = ids[d["move"]]
    advised = ids[d["best"]]
    top = advised if abs(ev[legal.index(advised)] - value) <= 1e-9 else ids[a["ranked"][0]]
    advice_action = advice_p = None
    if variant == "four_handed":
        if advised != top:
            advice_action = advised
        if "cfr_probs" in d:
            cfr = _ids(names, legal, d["cfr_probs"])
            by_id = {cfr[n]: float(p) for n, p in d["cfr_probs"].items()}
            advice_p = [by_id.get(m, 0.0) for m in legal]
    elif advised != top:
        raise ValueError(f"the advice's best {d['best']!r} is not the top option")
    at = len(state.history)
    deal_id = record["hand_id"]
    infoset = infoset_from_state(variant, game, state, seat)
    return S.DecisionRow(
        decision_id=S.make_decision_id(deal_id, line, line_no, at), variant=variant,
        deal_id=deal_id, deal_seed=None, at=at, seat=seat, **decision_context(variant, state),
        line=line, line_no=line_no, split=None, source="human", policy="human",
        actor=str(record.get("player", "?")), infoset=infoset,
        infoset_key=S.infoset_key(infoset), legal=legal, legal_names=names, action=action,
        action_name=names[legal.index(action)], forced=len(legal) == 1, ev=ev,
        ev_se=[float(opts[m]["ev_se"]) for m in legal],
        p_make=[min(max(float(opts[m]["p_make"]), 0.0), 1.0) for m in legal],
        label_engine="pimc", n_worlds=int(a.get("n_worlds") or n_samples),
        world_mode=a.get("world_mode") or "sample", worlds=a.get("worlds") or "uniform",
        pass_mode=(record.get("settings") or {}).get("pass_mode") or "heuristic",
        label_git_sha=common["git_sha"], label_version=LABEL_VERSION, pimc_action=top,
        value=value, ev_lost=value - ev[legal.index(action)], grade=d["grade"],
        close_call=bool(d["close_call"]), seat_role=features.get("seat_role"),
        point_count=features.get("count"), alone=features.get("alone"),
        play_type=features.get("play_type"), advice_action=advice_action, advice_p=advice_p,
        **common,
    )  # fmt: skip


def human_rows(
    record: dict[str, Any], *, n_samples: int = 200
) -> tuple[S.DealRow, list[S.DecisionRow]]:
    """Grade a logged hand and return its deal row and decision rows.

    Parameters
    ----------
    record : dict
        A hand record (:mod:`cardsim.web.hand_log`), finished or abandoned.
    n_samples : int, default 200
        Worlds per decision (the Hint panel's default).

    Returns
    -------
    tuple
        ``(deal_row, decision_rows)``; the decisions in play order (module docstring).

    Raises
    ------
    ValueError
        If the hand does not rebuild, or the advice's options are not the legal moves.
    """
    variant, seat = record["variant"], record["seat"]
    raw_sha256 = record_sha256(record)  # before anything could touch the record
    hand = rebuild(record)
    game, end = hand.game, hand.state
    now = datetime.now(UTC).isoformat(timespec="seconds")
    common = {"cardsim_version": cardsim.__version__, "git_sha": git_sha(),
              "environment": record.get("environment"), "created_at": now}  # fmt: skip
    positions: dict[str, dict[str, Any]] = {}
    undo_no = 0
    for ln in lines(record):
        seen: list[tuple[dict[str, Any], Any, dict[str, Any]]] = []
        try:
            review_record(record, events=ln["events"], n_samples=n_samples, timeline=False,
                          on_decision=lambda d, b, a, k=seen: k.append((d, b, a)))  # fmt: skip
        except ValueError:  # no decision in this line
            seen = []
        for g in seen:
            d, before, _ = g
            at = len(before.events)
            key = hashlib.sha256(json.dumps(ln["events"][:at], sort_keys=True).encode()).hexdigest()
            p = positions.get(key)
            if p is None:
                p = positions[key] = {"at": at, "first": g, "line_no": undo_no, "final": None}
            if ln["final"]:
                p["final"] = g
        if not ln["final"]:
            undo_no += 1
    rows = []
    for p in sorted(positions.values(), key=lambda p: p["at"]):
        d, before, _ = p["first"]
        f: dict[str, Any] = {}
        if d["kind"] == "bid":
            f = _bid_features(variant, before, d["move"])
        elif d["kind"] == "play":
            f = {"play_type": _play_type(before, d["move"])}
        if p["final"] is not None:
            rows.append(_row(record, hand, "final", 0, p["final"], common, n_samples, f))
            if p["final"][0]["move"] != d["move"]:
                rows.append(_row(record, hand, "first", 0, p["first"], common, n_samples, f))
        else:
            rows.append(_row(record, hand, "undone", p["line_no"], p["first"], common,
                             n_samples, f))  # fmt: skip
    done = record.get("status") == "finished" and game.is_terminal(end)
    rules = config_to_dict(game.config)
    policy = [str((record.get("settings") or {}).get("bot") or "bot")] * S.N_SEATS[variant]
    policy[seat] = "human"
    deal = S.DealRow(
        deal_id=record["hand_id"], variant=variant, source="human", rules=rules,
        rules_hash=S.rules_hash(rules), deal_seed=None, dealer=record["deal"]["dealer"],
        deal=record["deal"], actions=[(int(s), int(a)) for s, a in record["actions"]],
        complete=done, policy=policy, points=list(game.returns(end)) if done else None,
        tricks=[int(x) for x in end.tricks_won] if done else None, split=None,
        raw_sha256=raw_sha256, **common,
    )  # fmt: skip
    return deal, rows


def record_sha256(record: dict[str, Any]) -> str:
    """Return the SHA-256 of a hand record as canonical JSON (its deal row's ``raw_sha256``).

    Canonical JSON (sorted keys, no spaces) makes the hash the record's, not its line's
    spacing: hash each line of a hand log the same way to find the record a row came
    from.

    Parameters
    ----------
    record : dict
        A hand record as read from its log line.

    Returns
    -------
    str
        Hex digest.
    """
    return hashlib.sha256(S.canonical_json(record).encode("utf-8")).hexdigest()


def _graded(row: dict[str, Any]) -> dict[str, Any]:
    legal, ev, names = row["legal"], row["ev"], row["legal_names"]
    best = row.get("advice_action")
    best = row["pimc_action"] if best is None else best
    ev_move, ev_best = ev[legal.index(row["action"])], ev[legal.index(best)]
    out = {
        "move": row["action_name"],
        "best": names[legal.index(best)],
        "ev_move": ev_move,
        "ev_best": ev_best,
        "ev_lost": max(0.0, round(ev_best - ev_move, 3)),
        "grade": row["grade"],
        "forced": row["forced"],
        "close_call": row["close_call"],
    }
    if row.get("advice_p") is not None:
        p_pass = row["advice_p"][names.index("pass")] if "pass" in names else 0.0
        out["cfr_call_p"] = round(1.0 - float(p_pass), 4)
    return out


def positions_from_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the player-stats positions of one hand's decision rows.

    Parameters
    ----------
    rows : list of dict
        The hand's decision rows in the order :func:`human_rows` gives them (as dicts:
        ``model_dump()`` or Parquet ``to_pylist()``).

    Returns
    -------
    list of dict
        One per position: ``at``, ``kind``, the features (bids: ``round``,
        ``seat_role``, ``count``, plus ``alone`` four-handed; plays: ``trick``
        (1-based), ``play_type``), ``category``, ``first`` and ``final`` (graded moves:
        ``move``, ``best``, ``ev_move``, ``ev_best``, ``ev_lost``, ``grade``, ``forced``,
        ``close_call``, and ``cfr_call_p`` for four-handed bids; ``final`` is ``None``
        for an undone position).
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["line"] == "first":
            out[-1]["first"] = _graded(row)
            continue
        kind, variant = row["kind"], row["variant"]
        f: dict[str, Any] = {}
        if kind == "bid":
            f = {"round": row["round"], "seat_role": row["seat_role"],
                 "count": row["point_count"]}  # fmt: skip
            if variant == "four_handed":
                f["alone"] = row["alone"]
        elif kind == "play":
            f = {"trick": row["trick"] + 1, "play_type": row["play_type"]}
        g = _graded(row)
        out.append({"at": row["at"], "kind": kind, **f,
                    "category": _category(variant, kind, {**f, "trick": f.get("trick")}),
                    "first": g, "final": g if row["line"] == "final" else None})  # fmt: skip
    return out
