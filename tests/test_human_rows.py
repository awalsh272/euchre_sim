"""Human decision rows from hand logs: lines, labels, four-handed views, the check."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

import pyarrow.parquet as pq

from cardsim.analysis.hand_logs import load_hands
from cardsim.data import schemas as S
from cardsim.data.check import check_paths
from cardsim.data.human import human_rows, positions_from_rows
from cardsim.data.replay import game_for, infoset_from_state
from cardsim.data.rows import write_table
from cardsim.web.four_handed import FourHandedWebGame
from cardsim.web.hand_log import HandLog
from cardsim.web.two_handed import WebGame

GAMES = {"two_handed": WebGame, "four_handed": FourHandedWebGame}


def _play(folder: Path, variant: str, seed: int, undos: int) -> None:
    """One hand; the first ``undos`` choices with options are taken back once."""
    g = GAMES[variant](seed=seed, samples=10, bot="heuristic", hand_log=HandLog(folder, names=True))
    g.set_player("Dad")
    left = undos
    while not g._is_done(g.state):
        moves = g.tracker.legal_moves()
        if left and len(moves) > 1:
            g.act(moves[-1])
            n = 1
            if not g._is_done(g.state) and len(g.tracker.legal_moves()) > 1:
                g.act(g.tracker.legal_moves()[-1])  # the line goes on before the undo
                n = 2
            for _ in range(n):
                g.undo()
            left -= 1
        g.act(moves[0])
    g.close_hand_log()


@pytest.fixture(scope="module")
def logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("logs")
    _play(d, "two_handed", seed=5, undos=2)
    _play(d, "four_handed", seed=7, undos=2)
    return d


@pytest.fixture(scope="module")
def hands(logs: Path) -> dict[str, dict]:
    return {h["variant"]: h for h in load_hands(logs)}


@pytest.mark.parametrize("variant", ["two_handed", "four_handed"])
def test_rows_cover_every_line(hands: dict[str, dict], variant: str) -> None:
    rec = hands[variant]
    deal, rows = human_rows(rec, n_samples=10)
    assert deal.source == "human" and deal.deal_id == rec["hand_id"] and deal.complete
    assert deal.policy[rec["seat"]] == "human" and deal.actions == [
        tuple(a) for a in rec["actions"]
    ]
    lines = [r.line for r in rows]
    assert {"final", "first", "undone"} <= set(lines), lines  # every kind of line
    for i, r in enumerate(rows):
        assert r.source == "human" and r.actor == "Dad" and r.seat == rec["seat"]
        assert r.ev is not None and r.label_version == "review-2"
        if r.line == "first":  # right after the final move at the same position
            assert rows[i - 1].line == "final" and rows[i - 1].at == r.at
            assert rows[i - 1].action != r.action and rows[i - 1].infoset == r.infoset
        if r.line == "final":
            assert rec["actions"][r.at] == [r.seat, r.action]
    assert len({r.decision_id for r in rows}) == len(rows)
    pos = positions_from_rows([r.model_dump() for r in rows])
    assert len(pos) == len(rows) - lines.count("first")
    assert sum(p["final"] is None for p in pos) == lines.count("undone")


def test_four_handed_bids_keep_the_cfr_advice(hands: dict[str, dict]) -> None:
    _, rows = human_rows(hands["four_handed"], n_samples=10)
    bids = [r for r in rows if r.kind == "bid"]
    assert bids and all(r.advice_p is not None for r in bids)
    assert all(abs(sum(r.advice_p) - 1) < 1e-3 for r in bids)  # rounded to 4 places
    assert all(r.advice_action is None and r.advice_p is None for r in rows if r.kind == "play")
    with pytest.raises(ValueError, match="four-handed columns"):
        S.DecisionRow.model_validate({**human_rows(hands["two_handed"], n_samples=10)[1][0]
                                      .model_dump(), "advice_p": [1.0]})  # fmt: skip


def test_four_handed_infoset_is_the_seat_view(hands: dict[str, dict]) -> None:
    rec = hands["four_handed"]
    deal, rows = human_rows(rec, n_samples=10)
    import numpy as np

    from cardsim.data.replay import replay_deal

    game, states = replay_deal("four_handed", deal.rules, deal.deal, deal.actions)
    for at in range(len(deal.actions)):
        seat = deal.actions[at][0]
        a = infoset_from_state("four_handed", game, states[at], seat)
        S.Infoset4H.model_validate(a)
        assert a["hand_sizes"][0] == bin(a["hand"]).count("1")
        for k in range(3):  # any world the seat cannot tell apart gives the same infoset
            world = game.determinize(states[at], seat, np.random.default_rng([at, k]))
            assert infoset_from_state("four_handed", game, world, seat) == a
    assert all(r.infoset["dealer"] == (deal.dealer - r.seat) & 3 for r in rows)
    game_for("four_handed", deal.rules)  # the rules round-trip


def test_tables_pass_the_check(hands: dict[str, dict], tmp_path: Path) -> None:
    for variant, rec in hands.items():
        deal, rows = human_rows(rec, n_samples=10)
        write_table("deals", [deal], tmp_path / "deals" / f"variant={variant}" / "h.parquet")
        path = tmp_path / "decisions" / f"variant={variant}" / "h.parquet"
        write_table("decisions", rows, path, variant=variant)
        cols = pq.read_schema(path).names
        assert ("advice_p" in cols) == (variant == "four_handed")
        back = pq.read_table(path).to_pylist()
        assert positions_from_rows(back) == positions_from_rows([r.model_dump() for r in rows])
    report = check_paths([tmp_path])
    assert report.ok, report.summary()
    (tmp_path / "decisions" / "variant=two_handed" / "h.parquet").rename(
        tmp_path / "decisions" / "variant=four_handed" / "x.parquet"
    )
    assert not check_paths([tmp_path]).ok  # a row under the wrong variant= folder


def test_players_push_mirrors_rows_and_stats(
    logs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("boto3")
    from cardsim.cli import main
    from cardsim.storage import LocalStore

    bucket = tmp_path / "bucket"
    args = ["players", str(logs), "--out", str(tmp_path / "out"), "--samples", "10",
            "--push", "--to", str(bucket)]  # fmt: skip
    main(args)
    out = capsys.readouterr().out
    assert "derived/human/: 5 file(s) uploaded (OK" in out and "derived/players/: 3" in out
    store = LocalStore(bucket)
    keys = [o.key for o in store.list("derived/")]
    assert "derived/players/players.json" in keys and "derived/human/MANIFEST.sha256" in keys
    assert len([k for k in keys if k.startswith("derived/human/decisions/variant=")]) == 2
    assert check_paths([bucket / "derived" / "human"]).ok
    main(args)  # a rerun: the rows are unchanged, only the stats' timestamp
    assert "derived/human/: 0 file(s)" in capsys.readouterr().out


def test_players_push_refuses_rows_that_fail_the_check(
    logs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("boto3")
    import cardsim.data.check as C
    from cardsim.cli import main

    class Bad:
        ok = False

        def summary(self) -> str:
            return "1 problem(s)"

    monkeypatch.setattr(C, "check_paths", lambda paths: Bad())
    bucket = tmp_path / "bucket"
    with pytest.raises(SystemExit, match="not pushed"):
        main(["players", str(logs), "--out", str(tmp_path / "out"), "--samples", "10",
              "--push", "--to", str(bucket)])  # fmt: skip
    assert not bucket.exists() or not any(bucket.rglob("*.parquet"))
