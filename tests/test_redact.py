"""``data redact`` on the volume: coach traces too, and the lock shared with the writers."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("fcntl")

import cardsim.forget as forget
from cardsim.assistant.tracing import JsonlTracer
from cardsim.cli import main
from cardsim.locks import LOCK_NAME, folder_lock
from cardsim.web.hand_log import HandLog

TODAY = datetime.now(UTC).strftime("%Y-%m-%d")


def _hand(player: str, hand: str) -> dict:
    return {"kind": "hand", "player": player, "hand_id": hand}


def _trace(player: str, conv: str) -> dict:
    return {"id": conv, "kind": "question", "coach_version": "x", "player": player,
            "session": f"{player}-{conv}", "message": "why?"}  # fmt: skip


def _jsonl(*recs: dict) -> bytes:
    return b"".join(json.dumps(r).encode() + b"\n" for r in recs)


def _volume(root: Path) -> tuple[Path, Path]:
    hands, traces = root / "hand_logs", root / "coach_traces"
    hands.mkdir(parents=True)
    traces.mkdir()
    (hands / f"{TODAY}.jsonl").write_bytes(_jsonl(_hand("Dad", "d1"), _hand("Alice", "a1")))
    (traces / "2026-12-12.jsonl").write_bytes(_jsonl(_trace("ALICE", "c1"), _trace("Dad", "c2")))
    (traces / "2026-12-13.jsonl").write_bytes(_jsonl(_trace("Dad", "c3")))
    return hands, traces


def test_redact_covers_coach_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    hands, traces = _volume(tmp_path / "data")
    monkeypatch.setenv("CARDSIM_STATE_DIR", str(tmp_path / "data"))
    before = {p: p.read_bytes() for p in [*hands.iterdir(), *traces.iterdir()]}

    main(["data", "redact", "--player", "alice"])  # no paths: the state dir's two folders
    out = capsys.readouterr().out
    assert "1 hand(s), 1 coach trace(s)" in out and "dry run" in out
    assert "coach_traces/2026-12-12.jsonl" in out and "2026-12-13" not in out
    assert {p: p.read_bytes() for p in before} == before  # nothing changed

    main(["data", "redact", "--player", "alice", "--apply"])
    assert (hands / f"{TODAY}.jsonl").read_bytes() == _jsonl(_hand("Dad", "d1"))
    assert (traces / "2026-12-12.jsonl").read_bytes() == _jsonl(_trace("Dad", "c2"))
    assert (traces / "2026-12-13.jsonl").read_bytes() == before[traces / "2026-12-13.jsonl"]
    assert (traces / LOCK_NAME).exists()  # the lock file stays, empty, and is ignored
    main(["data", "redact", "--player", "alice"])
    assert "0 hand(s), 0 coach trace(s)" in capsys.readouterr().out


def test_forget_local_defaults_include_coach_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, traces = _volume(tmp_path / "state")
    (tmp_path / "state" / "hand_logs" / f"{TODAY}.jsonl").write_bytes(b"")  # traces only
    monkeypatch.setenv("CARDSIM_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    main(["data", "forget", "alice", "--local-only", "--apply"])
    assert "0 hand(s), 1 coach trace(s)" in capsys.readouterr().out
    assert b"ALICE" not in (traces / "2026-12-12.jsonl").read_bytes()


def test_hand_appended_during_redact_is_kept(tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """The app appends while redact holds the file: the line waits, then lands, unlost."""
    hands, _ = _volume(tmp_path)
    plan = forget.redact_files([hands], "alice")  # the dry run, made before the append
    log = HandLog(hands, names=True, lock_timeout=5.0)
    writers: list[threading.Thread] = []
    real = forget._redact

    def slow_redact(data: bytes, name: str) -> tuple[bytes, set[str], int]:
        for rec in (_hand("Bob", "b9"), _hand("Alice", "a9")):  # two players still playing
            t = threading.Thread(target=log.write, args=(rec,))
            t.start()
            writers.append(t)
        time.sleep(0.3)
        assert all(t.is_alive() for t in writers)  # blocked on the lock, not lost
        return real(data, name)

    monkeypatch.setattr(forget, "_redact", slow_redact)
    forget.apply_forget(None, plan)
    for t in writers:
        t.join(5)
    lines = [json.loads(x) for x in (hands / f"{TODAY}.jsonl").read_bytes().splitlines()]
    ids = [r["hand_id"] for r in lines]
    assert ids[0] == "d1" and sorted(ids[1:]) == ["a9", "b9"]  # a1 gone; both appends kept
    # The person's hand written after the rewrite stays until a second redact (or until
    # the invite is revoked first, as docs/deploy.md says); nothing is half-done.
    monkeypatch.setattr(forget, "_redact", real)
    forget.redact_files([hands], "alice", apply=True)
    ids = [json.loads(x)["hand_id"] for x in (hands / f"{TODAY}.jsonl").read_bytes().splitlines()]
    assert sorted(ids) == ["b9", "d1"]


def test_append_from_a_second_process_during_redact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process appends in a loop while redact rewrites: every line survives."""
    hands, _ = _volume(tmp_path)
    stop = tmp_path / "stop"
    script = (
        "import os, sys, time\n"
        "from cardsim.web.hand_log import HandLog\n"
        "log = HandLog(sys.argv[1], names=True, lock_timeout=5.0)\n"
        "i = 0\n"
        "while not os.path.exists(sys.argv[2]):\n"
        "    log.write({'kind': 'hand', 'player': 'Bob', 'hand_id': f'b{i}'})\n"
        "    i += 1\n"
        "    if i == 1:\n"
        "        print('started', flush=True)\n"
        "    time.sleep(0.002)\n"
        "print(i, flush=True)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script, str(hands), str(stop)],
                            stdout=subprocess.PIPE, text=True)  # fmt: skip
    assert proc.stdout is not None and proc.stdout.readline().strip() == "started"
    real = forget._redact

    def slow_redact(data: bytes, name: str) -> tuple[bytes, set[str], int]:
        time.sleep(0.02)  # widen the read-to-replace window, where an append was lost
        return real(data, name)

    monkeypatch.setattr(forget, "_redact", slow_redact)
    mine = HandLog(hands, names=True, lock_timeout=5.0)
    for i in range(20):  # each pass has a line of hers, so each one rewrites the file
        mine.write(_hand("Alice", f"a{i}"))
        assert f"a{i}" in forget.redact_files([hands], "alice", apply=True).hands
    stop.touch()
    n = int(proc.stdout.readline())
    assert proc.wait(30) == 0 and n > 20
    ids = [json.loads(x)["hand_id"] for x in (hands / f"{TODAY}.jsonl").read_bytes().splitlines()]
    assert ids[0] == "d1" and ids[1:] == [f"b{i}" for i in range(n)]


@pytest.fixture
def held(tmp_path: Path) -> Iterator[Path]:
    """Another process holding the folder's lock (as a stuck redact would)."""
    script = (
        "import fcntl, os, sys, time\n"
        "fd = os.open(os.path.join(sys.argv[1], sys.argv[2]), os.O_RDWR | os.O_CREAT)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('held', flush=True)\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script, str(tmp_path), LOCK_NAME],
                            stdout=subprocess.PIPE, text=True)  # fmt: skip
    assert proc.stdout is not None and proc.stdout.readline().strip() == "held"
    yield tmp_path
    proc.kill()
    proc.wait()


def test_writers_never_wait_long_or_fail_for_the_lock(
    held: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    t0 = time.monotonic()
    assert HandLog(held, names=True, lock_timeout=0.2).write(_hand("Dad", "d1"))
    JsonlTracer(held, lock_timeout=0.2).write(_trace("Dad", "c1"))
    assert time.monotonic() - t0 < 3
    assert len((held / f"{TODAY}.jsonl").read_bytes().splitlines()) == 2  # both written
    assert sum("writing anyway" in r.getMessage() for r in caplog.records) == 2
    with pytest.raises(TimeoutError), folder_lock(held, 0.1, required=True):
        pass  # redact gives up rather than rewrite unlocked
