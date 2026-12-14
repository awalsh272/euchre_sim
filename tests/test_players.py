"""Player stats from hand logs: base stats, graded decisions, the cache, the page."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import urlopen

import pytest

from cardsim.analysis.hand_logs import load_hands
from cardsim.analysis.players import (
    _mean,
    _rate,
    build_players,
    grade_all,
    grade_hand,
    hand_facts,
    player_stats,
)
from cardsim.analysis.players_page import render_players_html
from cardsim.cli import main
from cardsim.web.four_handed import FourHandedWebGame
from cardsim.web.hand_log import HandLog
from cardsim.web.server import make_server
from cardsim.web.two_handed import WebGame

GAMES = {"two_handed": WebGame, "four_handed": FourHandedWebGame}


def _play(folder: Path, variant: str, player: str, hands: int, seed: int, undo: bool = False):
    g = GAMES[variant](seed=seed, samples=10, bot="heuristic", hand_log=HandLog(folder, names=True))
    g.set_player(player)
    for i in range(hands):
        if i:
            g.new_hand()
        first = True
        while not g._is_done(g.state):
            moves = g.tracker.legal_moves()
            if undo and first and len(moves) > 1:
                g.act(moves[-1])  # first choice, taken back
                g.undo()
            first = False
            g.act(moves[0])
    g.close_hand_log()


@pytest.fixture(scope="module")
def logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("logs")
    _play(d, "two_handed", "Dad", 3, seed=1, undo=True)
    _play(d, "four_handed", "Dad", 2, seed=2)
    _play(d, "two_handed", "Kid", 2, seed=3)
    return d


def test_mean_and_rate() -> None:
    m = _mean([1.0, 2.0, 3.0], min_n=2)
    assert (
        m["value"] == 2.0
        and m["n"] == 3
        and not m["few"]
        and m["se"] == pytest.approx(0.5774, 1e-3)
    )
    assert _mean([])["value"] is None and _mean([1.0])["few"]
    r = _rate([True, False, False, True], min_n=10)
    assert r["value"] == 0.5 and r["se"] == 0.25 and r["few"]


def test_hand_facts_match_the_game(logs: Path) -> None:
    hands = load_hands(logs)
    for rec in hands:
        f = hand_facts(rec)
        assert f is not None  # every hand here was finished
        theirs = "bot" if rec["variant"] == "two_handed" else "them"
        mine = "you" if rec["variant"] == "two_handed" else "us"
        gained = rec["scores_after"][mine] - rec["scores_before"][mine]
        lost = rec["scores_after"][theirs] - rec["scores_before"][theirs]
        assert (f["for"], f["against"]) == (gained, lost)
        assert f["made"] or f["maker"] is None or f["for"] + f["against"] > 0


def test_grade_hand_first_and_final(logs: Path) -> None:
    pytest.importorskip("pyarrow")  # grading writes decision-table rows
    rec = next(h for h in load_hands(logs) if h["undos"])
    g = grade_hand(rec, n_samples=10)
    pos = g["positions"]
    assert pos and all(p["final"] is not None for p in pos)  # undo went back one move
    changed = [p for p in pos if p["first"]["move"] != p["final"]["move"]]
    assert len(changed) == 1  # the first choice is kept beside the final one
    assert all(p["category"] for p in pos)
    kinds = {p["kind"] for p in pos}
    assert "bid" in kinds and "play" in kinds
    bid = next(p for p in pos if p["kind"] == "bid")
    assert bid["seat_role"] in ("dealer", "non-dealer") and isinstance(bid["count"], int)


def test_grade_all_caches(logs: Path, tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")  # grading writes decision-table rows
    hands = load_hands(logs)[:2]
    calls = []
    g1 = grade_all(hands, tmp_path, n_samples=10, progress=lambda d, t: calls.append((d, t)))
    assert len(g1) == 2 and calls[-1] == (2, 2)
    assert len(list(tmp_path.glob("decisions/variant=*/*.parquet"))) == 2
    assert len(list(tmp_path.glob("deals/variant=*/*.parquet"))) == 2
    calls.clear()
    g2 = grade_all(hands, tmp_path, n_samples=10, progress=lambda d, t: calls.append((d, t)))
    assert g2 == g1 and calls == []  # nothing regraded: read back from the rows
    newer = {**hands[0], "seq": hands[0]["seq"] + 1}  # the hand logged again, later
    grade_all([newer], tmp_path, n_samples=10)
    names = [p.name for p in tmp_path.glob(f"*/variant=*/{newer['hand_id']}-*")]
    assert sorted(names) == [f"{newer['hand_id']}-{newer['seq']}-w10-review-2.parquet"] * 2


def test_grade_all_regrades_a_torn_file_and_skips_a_bad_record(
    logs: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("pyarrow")
    hands = load_hands(logs)[:2]
    g1 = grade_all(hands, tmp_path, n_samples=10)
    torn = next(tmp_path.glob(f"decisions/variant=*/{hands[0]['hand_id']}-*.parquet"))
    torn.write_bytes(torn.read_bytes()[:100])  # a cache file cut short
    calls: list[tuple[int, int]] = []
    g2 = grade_all(hands, tmp_path, n_samples=10, progress=lambda d, t: calls.append((d, t)))
    assert calls == [(1, 1)] and g2 == g1  # only the torn hand is graded again
    bad = {**hands[1], "hand_id": "broken", "actions": [[0, 999]]}  # not a legal move
    failures: list[dict[str, str]] = []
    with caplog.at_level("WARNING"):
        g3 = grade_all([hands[0], bad], tmp_path, n_samples=10, failures=failures)
    assert set(g3) == {hands[0]["hand_id"]}  # left out, not fatal...
    assert "hand broken not graded" in caplog.text  # ...logged...
    assert [f["hand_id"] for f in failures] == ["broken"] and failures[0]["error"]  # ...counted
    assert not list(tmp_path.glob("*/variant=*/broken-*"))
    assert not list(tmp_path.rglob("*.tmp"))


def test_player_stats_and_page(logs: Path, tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")  # grading writes decision-table rows
    data = build_players(logs, tmp_path, n_samples=10, workers=1)
    by = {(p["player"], p["variant"]): p for p in data["players"]}
    assert set(by) == {("Dad", "two_handed"), ("Dad", "four_handed"), ("Kid", "two_handed")}
    dad = by[("Dad", "two_handed")]
    assert dad["hands"] == 3 and dad["graded_hands"] == 3 and dad["base"]["matches"] == 1
    assert dad["first"]["all"]["ev_lost"]["n"] > 0
    assert sum(dad["first"]["all"]["grades"].values()) == dad["first"]["all"]["ev_lost"]["n"]
    assert dad["undo"]["changed"] >= 1 and dad["trend"] and dad["leaks"] and dad["calls"]
    four = by[("Dad", "four_handed")]
    assert "order_up_rate" in four["base"] and any(c["cfr_call_p"] for c in four["calls"])
    page = (tmp_path / "players.html").read_text()
    assert "Player stats" in page and "Dad" in page and "Kid" in page and "few" in page
    assert json.loads((tmp_path / "players.json").read_text())["players"]
    assert set(data["league"]) == {"two_handed", "four_handed"}
    two = data["league"]["two_handed"]
    assert {r["player"] for r in two["rows"]} == {"Dad", "Kid"}
    assert all("skill" in r and r["skill_trend"] for r in two["rows"])
    assert "two-handed league" in page.lower() and "<svg" in page
    # the thresholds decide what is flagged few, and are recorded
    hands = load_hands(logs)
    graded = grade_all(hands, tmp_path / "graded", n_samples=10)
    strict = player_stats(hands, graded, min_decisions=1000, min_hands=1000)
    loose = player_stats(hands, graded, min_decisions=1, min_hands=1)
    assert (strict["min_decisions"], strict["min_hands"]) == (1000, 1000)
    s_dad = next(p for p in strict["players"] if p["player"] == "Dad")
    l_dad = next(p for p in loose["players"] if p["player"] == "Dad")
    assert s_dad["first"]["all"]["ev_lost"]["few"] and s_dad["base"]["net"]["few"]
    assert not l_dad["first"]["all"]["ev_lost"]["few"] and not l_dad["base"]["net"]["few"]
    assert render_players_html({k: v for k, v in data.items() if k != "league"})  # old JSON
    base_only = player_stats(load_hands(logs))
    assert "first" not in base_only["players"][0]
    assert "not graded" in render_players_html(base_only)


def test_cli(logs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["players", str(logs), "--out", str(tmp_path), "--no-grade", "--min-hands", "2",
          "--min-decisions", "7"])  # fmt: skip
    out = capsys.readouterr().out
    assert "Dad" in out and "players.html" in out
    data = json.loads((tmp_path / "players.json").read_text())
    assert (data["min_hands"], data["min_decisions"]) == (2, 7)
    main(["players", str(logs), "--out", str(tmp_path), "--no-grade", "--exclude", "kid"])
    data = json.loads((tmp_path / "players.json").read_text())
    assert {p["player"] for p in data["players"]} == {"Dad"} and data["excluded"] == 2
    assert "left out 2 hand(s)" in capsys.readouterr().out
    assert "league" in (tmp_path / "players.html").read_text()


def test_test_players_left_out(logs: Path, tmp_path: Path) -> None:
    _play(logs.parent / "claude", "two_handed", "overlord_claudius", 1, seed=4)
    both = [logs, logs.parent / "claude"]
    data = build_players(both, tmp_path, grade=False)
    assert "overlord_claudius" not in {p["player"] for p in data["players"]}
    assert data["excluded"] == 1
    assert "overlord_claudius" not in (tmp_path / "players.html").read_text()
    kept = build_players(both, tmp_path, grade=False, exclude=())
    assert "overlord_claudius" in {p["player"] for p in kept["players"]}


def test_web_page(logs: Path, tmp_path: Path) -> None:
    build_players(logs, tmp_path, grade=False)
    srv = make_server(WebGame(seed=1, samples=10), port=0, players_dir=str(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        page = urlopen(base + "/players").read().decode()
        assert "Player stats" in page and "Dad" in page and 'href="/players" class="active"' in page
        assert 'href="/players"' in urlopen(base + "/").read().decode()
    finally:
        srv.shutdown()
        srv.server_close()
    srv = make_server(WebGame(seed=1, samples=10), port=0)  # no players dir: no page, no link
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        assert 'href="/players"' not in urlopen(base + "/").read().decode()
        with pytest.raises(Exception, match="404"):
            urlopen(base + "/players")
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_hand_that_fails_to_grade_is_counted(
    logs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    import cardsim.data.human as H

    good = load_hands(logs)[0]
    bad = {**good, "hand_id": "broken"}  # plays fine; its grading fails
    real = H.human_rows

    def flaky(record: dict, **kw: object) -> object:
        if record["hand_id"] == "broken":
            raise ValueError("advice options are not the legal moves")
        return real(record, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(H, "human_rows", flaky)
    folder = tmp_path / "logs"
    folder.mkdir()
    (folder / "2026-01-01.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    out = tmp_path / "out"
    main(["players", str(folder), "--out", str(out), "--samples", "10"])
    data = json.loads((out / "players.json").read_text())
    assert data["ungraded"] == 1 and data["ungraded_hands"][0]["hand_id"] == "broken"
    assert "1 hand(s) failed to grade" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:  # the good hand is cached; the bad one fails again
        main(["players", str(folder), "--out", str(out), "--samples", "10", "--fail-on-ungraded"])
    assert exc.value.code == 1
    assert (out / "players.html").exists()  # written before the exit
    # graded rows name the record they came from
    deal = pq.read_table(next(out.glob("graded/deals/variant=*/*.parquet"))).to_pylist()[0]
    assert deal["raw_sha256"] == H.record_sha256(good)
    no_grade = build_players(folder, tmp_path / "base", grade=False)
    assert no_grade["ungraded"] is None
