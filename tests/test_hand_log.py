"""The web app's hand log: what is written, and that a logged hand re-grades offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cardsim.analysis.hand_logs import help_events, lines, load_hands, rebuild, review_record
from cardsim.analysis.players import player_stats
from cardsim.assistant import ScriptedBackend
from cardsim.assistant.tracing import hash_player
from cardsim.cli import build_parser
from cardsim.web.four_handed import FourHandedWebGame
from cardsim.web.hand_log import SCHEMA, HandLog
from cardsim.web.hosting import SessionStore
from cardsim.web.two_handed import WebGame
from cardsim.web.variants import VariantGames

GAMES = {"two_handed": WebGame, "four_handed": FourHandedWebGame}


def _game(variant: str, log: HandLog, seed: int = 3) -> WebGame | FourHandedWebGame:
    g = GAMES[variant](seed=seed, samples=20, bot="heuristic", hand_log=log)
    g.set_player("Dad")
    return g


def _finish(g: WebGame | FourHandedWebGame) -> None:
    while not g._is_done(g.state):
        g.act(g.tracker.legal_moves()[0])


def _records(folder: Path) -> list[dict]:
    return [
        json.loads(x) for f in sorted(folder.glob("*.jsonl")) for x in f.read_text().splitlines()
    ]


def _key(review: dict) -> list[tuple]:
    return [
        (d["kind"], d["move"], d["best"], d["ev_lost"], d["grade"]) for d in review["decisions"]
    ]


@pytest.mark.parametrize("variant", sorted(GAMES))
def test_logged_hand_rebuilds_and_regrades(variant: str, tmp_path: Path) -> None:
    g = _game(variant, HandLog(tmp_path, names=True))
    g.hint(20)
    first = g.tracker.legal_moves()[-1]
    g.act(first)  # chosen first, then taken back
    g.undo()
    _finish(g)
    live = g.review()
    g.new_hand()  # leaving the hand writes it again, with the review noted

    hands = load_hands(tmp_path, abandoned=False)
    assert len(hands) == 1
    rec = hands[0]
    assert rec["schema"] == SCHEMA and rec["variant"] == variant and rec["status"] == "finished"
    assert rec["player"] == "Dad" and rec["seq"] == 2 and rec["hand_no"] == 1
    assert rec["hints"][0]["at"] == 0 and rec["reviews"] and rec["cardsim"]
    assert rec["moves"][0] == {**rec["moves"][0], "at": rec["undos"][0]["at"], "move": first}

    replay = rebuild(rec)
    assert replay.game.is_terminal(replay.state)
    assert replay.tracker.to_dict() == rec["tracker"]
    # the same review as the live Review game button gave
    assert _key(review_record(rec)) == _key(live)

    # the undone line holds the first choice, at the position the undo went back to
    undone, final = lines(rec)
    assert not undone["final"] and final["final"]
    assert undone["events"][: undone["undone_at"]] == final["events"][: undone["undone_at"]]
    first_review = review_record(rec, events=undone["events"])
    assert first_review["decisions"][-1]["move"] == first


@pytest.mark.parametrize("variant", sorted(GAMES))
def test_review_write_ups_are_logged_apart_from_questions(variant: str, tmp_path: Path) -> None:
    g = GAMES[variant](seed=3, samples=10, bot="heuristic", hand_log=HandLog(tmp_path),
                       backend_factory=lambda: ScriptedBackend(["a", "b", "c"]))  # fmt: skip
    g.chat("what now?", samples=10)
    _finish(g)
    with pytest.raises(ValueError, match="Review game first"):
        g.chat("x", kind="review")
    g.review(10)
    g.chat("x", kind="review")
    g.chat("why?")
    g.new_hand()
    (rec,) = load_hands(tmp_path)
    assert rec["schema"] == SCHEMA == 2
    assert len(rec["coach"]) == 2 and len(rec["reviews"]) == 1
    assert rec["coach_reviews"] == [{**rec["coach_reviews"][0], "at": rec["reviews"][0]["at"]}]
    assert help_events(rec) == {k: rec[k] for k in ("hints", "reviews", "coach", "coach_reviews")}
    (p,) = player_stats([rec])["players"]
    assert p["help"] == {"hints": 0, "reviews": 1, "coach": 2, "coach_reviews": 1}


def test_help_events_splits_schema_1_coach_events() -> None:
    def ev(at: int, sec: int) -> dict:
        return {"at": at, "t": f"2026-12-11T10:00:{sec:02d}.000+00:00"}

    old = {"schema": 1, "hints": [ev(0, 1)], "reviews": [ev(9, 30)],
           "coach": [ev(2, 5), ev(9, 40), ev(9, 50)]}  # fmt: skip
    out = help_events(old)
    assert out["coach"] == [ev(2, 5), ev(9, 50)]  # one write-up per review
    assert out["coach_reviews"] == [ev(9, 40)] and out["hints"] == [ev(0, 1)]
    assert help_events({"schema": 1})["coach_reviews"] == []


@pytest.mark.parametrize("variant", sorted(GAMES))
def test_true_game_matches_live_state(variant: str, tmp_path: Path) -> None:
    g = _game(variant, HandLog(tmp_path), seed=11)
    _finish(g)
    rec = _records(tmp_path)[0]
    assert rebuild(rec).state == g.state
    assert rec["player"] == hash_player("Dad", g.hand_log.salt)  # names off: salted hash
    assert rec["scores_after"] != rec["scores_before"] or rec["result"]["points"]


@pytest.mark.parametrize("variant", sorted(GAMES))
def test_practice_is_not_logged_and_pauses_the_match_hand(variant: str, tmp_path: Path) -> None:
    g = _game(variant, HandLog(tmp_path))
    g.act(g.tracker.legal_moves()[0]) if g.tracker.legal_moves() else None
    g.new_hand(setup={})  # practice: pauses the match hand
    _finish(g)
    assert _records(tmp_path) == []  # a finished practice deal is not logged
    g.new_hand()  # back to the match hand
    assert not g.practice
    _finish(g)
    recs = _records(tmp_path)
    assert len(recs) == 1 and recs[0]["status"] == "finished" and recs[0]["hand_no"] == 1

    g.new_hand()  # hand 2, then a practice deal, then a reset: hand 2 is abandoned
    g.new_hand(setup={})
    g.new_hand(reset=True)
    recs = _records(tmp_path)
    assert [r["status"] for r in recs] == ["finished", "abandoned"]
    assert recs[1]["hand_no"] == 2 and not rebuild(recs[1]).game.is_terminal(rebuild(recs[1]).state)


def test_undo_after_the_end_rewrites_the_hand(tmp_path: Path) -> None:
    g = _game("two_handed", HandLog(tmp_path))
    _finish(g)
    g.undo(0)
    _finish(g)
    recs = _records(tmp_path)
    assert [r["seq"] for r in recs] == [1, 2] and recs[0]["hand_id"] == recs[1]["hand_id"]
    kept = load_hands(tmp_path)
    assert len(kept) == 1 and kept[0]["seq"] == 2 and len(kept[0]["undos"]) == 1


def test_dropped_session_logs_unfinished_hands(tmp_path: Path) -> None:
    log = HandLog(tmp_path, names=True)
    now = [0.0]

    def new() -> VariantGames:
        return VariantGames({"two_handed": lambda: WebGame(seed=1, samples=20, hand_log=log),
                             "four_handed": lambda: FourHandedWebGame(seed=1, samples=20,
                                                                      hand_log=log)})  # fmt: skip

    store = SessionStore(new, idle_seconds=10, clock=lambda: now[0],
                         on_drop=lambda g: g.close_hand_log())  # fmt: skip
    _sid, games = store.get(None)
    games.set_player("Mom")
    games.set_variant("four_handed")  # built after set_player: still named
    assert games.current.player == "Mom"
    now[0] = 100.0
    store.get(None)  # the first session expired
    recs = _records(tmp_path)
    assert sorted(r["variant"] for r in recs) == ["four_handed", "two_handed"]
    assert {r["status"] for r in recs} == {"abandoned"} and {r["player"] for r in recs} == {"Mom"}
    store.close()  # the second session (two-handed only so far): dropped at shutdown
    assert len(_records(tmp_path)) == 3


def test_write_failure_does_not_break_the_game(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    g = _game("two_handed", HandLog(blocker))
    _finish(g)  # writing fails (the folder is a file); the game goes on
    g.new_hand()


def test_no_log_by_default(tmp_path: Path) -> None:
    g = WebGame(seed=2, samples=20)
    _finish(g)
    assert g.hand_log is None and g._rec is None


def test_cli_flag() -> None:
    args = build_parser().parse_args(["play-web", "--hand-log-dir", "x"])
    assert args.hand_log and args.hand_log_dir == "x"  # on by default, locally too
    assert not build_parser().parse_args(["play-web", "--no-hand-log"]).hand_log


def test_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)
    g = _game("two_handed", HandLog(tmp_path / "dev"))
    _finish(g)
    assert _records(tmp_path / "dev")[0]["environment"] == "development"
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "production")  # as fly.toml sets
    g = _game("four_handed", HandLog(tmp_path / "prod"))
    _finish(g)
    assert _records(tmp_path / "prod")[0]["environment"] == "production"


def test_sigterm_stops_like_ctrl_c() -> None:
    import os
    import signal

    from cardsim.cli import _stop_on_sigterm

    old = signal.getsignal(signal.SIGTERM)
    try:
        _stop_on_sigterm()
        with pytest.raises(KeyboardInterrupt):  # serve() stops; play-web logs open hands
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, old)
