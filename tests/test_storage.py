"""Hand-log shipping: stores, sealing, snapshots, isolation from the game, restore."""

from __future__ import annotations

import gzip
import io
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from cardsim.cli import _log_shipper, build_parser, main
from cardsim.storage import (
    LocalStore,
    S3Store,
    open_store,
    pull,
    restore,
    sealed_key,
    sha256,
    snapshot_key,
    sync_folder,
)
from cardsim.web.hand_log import HandLog
from cardsim.web.log_shipper import LogShipper
from cardsim.web.two_handed import WebGame

TODAY = "2026-12-13"
DAYS = {
    "2026-12-11": b'{"kind":"hand","hand_id":"a","seq":1}\n{"kind":"hand","hand_id":"b","seq":1}\n',
    "2026-12-12": b'{"kind":"hand","hand_id":"c","seq":1}\n',
    TODAY: b'{"kind":"hand","hand_id":"d","seq":1}\n',
}


def _folder(tmp_path: Path) -> Path:
    d = tmp_path / "hand_logs"
    d.mkdir()
    for day, data in DAYS.items():
        (d / f"{day}.jsonl").write_bytes(data)
    (d / "notes.txt").write_text("not a log")
    return d


class CountingStore(LocalStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.puts: list[str] = []

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None) -> None:
        self.puts.append(key)
        super().put(key, data, meta)


class FailingStore:
    def put(self, *a: Any, **k: Any) -> None:
        raise OSError("bucket down")

    def get(self, key: str) -> bytes:
        raise OSError("bucket down")

    def head(self, key: str) -> None:
        raise OSError("bucket down")

    def list(self, prefix: str) -> Any:
        raise OSError("bucket down")


class HangingStore(FailingStore):
    def __init__(self) -> None:
        self.release = threading.Event()

    def head(self, key: str) -> None:
        self.release.wait(5)
        raise OSError("timed out")


def _shipper(store: Any, folder: Path, **kw: Any) -> LogShipper:
    return LogShipper(store, folder, "production", today=lambda: TODAY, **kw)


# ---------------------------------------------------------------------- stores
def test_local_store(tmp_path: Path) -> None:
    s = LocalStore(tmp_path)
    assert s.head("a/b.txt") is None
    s.put("a/b.txt", b"hello", {"x": "1"})
    info = s.head("a/b.txt")
    assert info is not None and info.size == 5
    assert info.meta == {"x": "1", "sha256": sha256(b"hello")}
    assert s.get("a/b.txt") == b"hello"
    assert [i.key for i in s.list("a/")] == ["a/b.txt"]
    with pytest.raises(KeyError):
        s.get("missing")
    with pytest.raises(ValueError):
        s.put("../escape", b"")


class FakeS3:
    """Enough of a boto3 S3 client for S3Store (list pages of 2)."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}

    def put_object(
        self, Bucket: str, Key: str, Body: bytes, ContentMD5: str, Metadata: dict[str, str]
    ) -> None:
        import base64
        import hashlib

        assert base64.b64decode(ContentMD5) == hashlib.md5(Body).digest()
        self.objects[Key] = (Body, Metadata)

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise self.exceptions.NoSuchKey()
        return {"Body": io.BytesIO(self.objects[Key][0])}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        body, meta = self.objects[Key]
        return {"ContentLength": len(body), "Metadata": meta}

    def list_objects_v2(
        self, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, Any]:
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start : start + 2]
        out: dict[str, Any] = {
            "Contents": [{"Key": k, "Size": len(self.objects[k][0])} for k in page]
        }
        if start + 2 < len(keys):
            out.update(IsTruncated=True, NextContinuationToken=str(start + 2))
        return out


def test_s3_store_with_prefix() -> None:
    fake = FakeS3()
    s = S3Store("bucket", "pre/fix/", client=fake)
    for k in ("raw/a", "raw/b", "raw/c", "other"):
        s.put(k, k.encode())
    assert set(fake.objects) == {"pre/fix/raw/a", "pre/fix/raw/b", "pre/fix/raw/c", "pre/fix/other"}
    assert [i.key for i in s.list("raw/")] == ["raw/a", "raw/b", "raw/c"]
    assert s.head("raw/a").meta["sha256"] == sha256(b"raw/a")  # type: ignore[union-attr]
    assert s.head("nope") is None
    assert s.get("raw/b") == b"raw/b"
    with pytest.raises(KeyError):
        s.get("nope")


def test_open_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CARDSIM_STORE", raising=False)
    monkeypatch.delenv("BUCKET_NAME", raising=False)
    with pytest.raises(ValueError):
        open_store()
    assert isinstance(open_store(str(tmp_path)), LocalStore)
    assert open_store(f"file://{tmp_path}").root == tmp_path  # type: ignore[union-attr]
    monkeypatch.setenv("BUCKET_NAME", "cardsim-data")
    monkeypatch.setattr(
        "cardsim.storage.S3Store.__init__",
        lambda self, bucket, prefix="": setattr(self, "bucket", bucket),
    )
    assert open_store().bucket == "cardsim-data"  # type: ignore[union-attr]


# ---------------------------------------------------------------------- shipping
def test_seals_closed_days_and_snapshots_today(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = CountingStore(tmp_path / "bucket")
    sh = _shipper(store, folder)
    sh.start()
    assert sh.close()
    for day in ("2026-12-11", "2026-12-12"):
        key = sealed_key("production", day)
        assert gzip.decompress(store.get(key)) == DAYS[day]
        assert store.head(key).meta["raw_sha256"] == sha256(DAYS[day])  # type: ignore[union-attr]
    assert store.get(snapshot_key("production", TODAY)) == DAYS[TODAY]
    assert sealed_key("production", TODAY) not in store.puts  # today is never sealed
    assert sh.errors == 0
    # Gzip is deterministic: sealing the same file again gives the same bytes.
    again = CountingStore(tmp_path / "bucket2")
    _shipper(again, folder).ship_once(force=True)
    key = sealed_key("production", "2026-12-11")
    assert again.get(key) == store.get(key)


def test_sealing_is_idempotent_and_never_overwrites(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = CountingStore(tmp_path / "bucket")
    _shipper(store, folder).ship_once(force=True)
    n = len(store.puts)
    fresh = _shipper(store, folder)  # a restarted server: nothing new to upload
    fresh.ship_once(force=True)
    assert len(store.puts) == n + 1  # only today's snapshot (a new process re-sends it)
    key = sealed_key("production", "2026-12-12")
    original = store.get(key)
    (folder / "2026-12-12.jsonl").write_bytes(DAYS["2026-12-12"] + b'{"late":1}\n')
    fresh.ship_once()
    assert store.get(key) == original
    assert gzip.decompress(store.get(key + ".conflict-1")).endswith(b'{"late":1}\n')
    fresh.ship_once()
    assert store.head(key + ".conflict-2") is None


def test_snapshots_are_throttled(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = CountingStore(tmp_path / "bucket")
    sh = _shipper(store, folder, snapshot_every=3600)
    sh.start()
    assert sh.wait_idle()
    snap = snapshot_key("production", TODAY)
    assert store.puts.count(snap) == 1
    (folder / f"{TODAY}.jsonl").write_bytes(DAYS[TODAY] * 2)
    sh.notify()  # within the hour: no upload
    assert sh.wait_idle()
    assert store.puts.count(snap) == 1
    assert sh.close()  # shutdown always ships
    assert store.get(snap) == DAYS[TODAY] * 2


def test_a_failing_store_never_reaches_the_game(tmp_path: Path) -> None:
    folder = tmp_path / "hand_logs"
    sh = LogShipper(FailingStore(), folder, "development", snapshot_every=0)
    log = HandLog(folder, names=True, on_write=sh.notify)
    sh.start()
    g = WebGame(seed=5, samples=10, bot="heuristic", hand_log=log)
    g.set_player("Dad")
    for i in range(2):
        if i:
            g.new_hand()
        while not g._is_done(g.state):
            g.act(g.tracker.legal_moves()[0])
    g.close_hand_log()
    assert sh.close()
    assert sh.errors > 0
    assert len((folder / next(folder.glob("*.jsonl")).name).read_text().splitlines()) == 2


def test_a_hanging_store_blocks_nothing(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = HangingStore()
    sh = _shipper(store, folder, snapshot_every=0)
    sh.start()
    t = time.monotonic()
    for _ in range(100):
        sh.notify()
    assert time.monotonic() - t < 0.05
    t = time.monotonic()
    assert not sh.close(timeout=0.2)
    assert time.monotonic() - t < 1.0
    store.release.set()


def test_on_write_errors_are_contained(tmp_path: Path) -> None:
    def boom() -> None:
        raise RuntimeError("no")

    log = HandLog(tmp_path, on_write=boom)
    assert log.write({"kind": "hand"})


# ---------------------------------------------------------------------- restore
def test_restore_round_trip_is_byte_identical(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    bucket = LocalStore(tmp_path / "bucket")
    _shipper(bucket, folder).ship_once(force=True)
    mirror = tmp_path / "mirror"
    assert len(pull(bucket, mirror)) == 3
    assert pull(bucket, mirror) == []  # nothing new
    for source in (bucket, LocalStore(mirror)):
        out = tmp_path / f"restored-{id(source)}"
        files = restore(source, out)
        assert sorted(p.name for p in files) == sorted(f"{d}.jsonl" for d in DAYS)
        for day, data in DAYS.items():
            assert (out / f"{day}.jsonl").read_bytes() == data
    one = restore(bucket, tmp_path / "one", day="2026-12-12")
    assert [p.name for p in one] == ["2026-12-12.jsonl"]
    assert restore(bucket, tmp_path / "dev", environment="development") == []


def test_restore_merges_conflicts_and_snapshots(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    bucket = LocalStore(tmp_path / "bucket")
    sh = _shipper(bucket, folder)
    sh.ship_once(force=True)
    late = b'{"kind":"hand","hand_id":"z","seq":1}\n'
    (folder / "2026-12-12.jsonl").write_bytes(DAYS["2026-12-12"] + late)
    sh.ship_once()
    out = tmp_path / "out"
    restore(bucket, out)
    assert (out / "2026-12-12.jsonl").read_bytes() == DAYS["2026-12-12"] + late


def test_shipping_a_real_game_restores_it(tmp_path: Path) -> None:
    folder = tmp_path / "hand_logs"
    bucket = LocalStore(tmp_path / "bucket")
    sh = LogShipper(bucket, folder, "development", snapshot_every=0)
    log = HandLog(folder, names=True, environment="development", on_write=sh.notify)
    sh.start()
    g = WebGame(seed=9, samples=10, bot="heuristic", hand_log=log)
    for i in range(3):
        if i:
            g.new_hand()
        while not g._is_done(g.state):
            g.act(g.tracker.legal_moves()[0])
    g.close_hand_log()
    assert sh.close()
    out = tmp_path / "out"
    restore(bucket, out, environment="development")
    for f in folder.glob("*.jsonl"):
        assert (out / f.name).read_bytes() == f.read_bytes()


# ---------------------------------------------------------------------- CLI
def test_play_web_does_not_ship_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CARDSIM_SHIP_LOGS", raising=False)
    args = build_parser().parse_args(["play-web"])
    assert args.ship_logs is False
    assert _log_shipper(args, object()) is None
    monkeypatch.setenv("CARDSIM_SHIP_LOGS", "1")
    assert build_parser().parse_args(["play-web"]).ship_logs is True


def test_ship_logs_without_a_store_keeps_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CARDSIM_STORE", raising=False)
    monkeypatch.delenv("BUCKET_NAME", raising=False)
    args = build_parser().parse_args(["play-web", "--ship-logs"])
    assert _log_shipper(args, HandLog(tmp_path)) is None
    assert "ship logs: off" in capsys.readouterr().out
    args = build_parser().parse_args(["play-web", "--ship-logs", "--ship-to", str(tmp_path / "b")])
    log = HandLog(tmp_path / "logs")
    sh = _log_shipper(args, log)
    assert sh is not None and log.on_write == sh.notify
    assert sh.close()


def test_cli_pull_and_restore(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _folder(tmp_path)
    bucket = tmp_path / "bucket"
    _shipper(LocalStore(bucket), folder).ship_once(force=True)
    main(["data", "pull", "--from", str(bucket), "--to", str(tmp_path / "m")])
    main(["data", "restore", "--from", str(tmp_path / "m"), "--to", str(tmp_path / "r")])
    assert "wrote 3 day file(s)" in capsys.readouterr().out
    assert (tmp_path / "r" / "2026-12-11.jsonl").read_bytes() == DAYS["2026-12-11"]


# ------------------------------------------------------------------ AWS setup script
def _aws_script() -> Any:
    import importlib.util

    path = Path(__file__).parent.parent / "scripts" / "aws_storage.py"
    spec = importlib.util.spec_from_file_location("aws_storage", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_aws_policies_never_allow_delete() -> None:
    aws = _aws_script()
    for policy in (aws.shipper_policy("b"), aws.laptop_policy("b")):
        actions = [a for st in policy["Statement"] for a in
                   ([st["Action"]] if isinstance(st["Action"], str) else st["Action"])]  # fmt: skip
        assert not [a for a in actions if "Delete" in a or a.endswith("*")]
    shipper = aws.shipper_policy("b")["Statement"]
    assert {r for st in shipper for r in [st["Resource"]]} == {
        "arn:aws:s3:::b",
        "arn:aws:s3:::b/raw/*",
    }


def test_aws_env_file_keeps_other_lines(tmp_path: Path) -> None:
    aws = _aws_script()
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=x\nexport AWS_ACCESS_KEY_ID=old\n"
                   "AWS_ENDPOINT_URL_S3=https://fly.storage.tigris.dev\n# note\n")  # fmt: skip
    aws.write_env_file(env, aws.env_lines({"id": "AKIA1", "secret": "s"}, "bkt"))
    lines = env.read_text().splitlines()
    assert lines[:2] == ["ANTHROPIC_API_KEY=x", "# note"]
    assert "AWS_ACCESS_KEY_ID=AKIA1" in lines and "BUCKET_NAME=bkt" in lines
    assert "AWS_REGION=us-east-1" in lines
    assert not [x for x in lines if "old" in x or "ENDPOINT" in x]
    assert env.stat().st_mode & 0o777 == 0o600


def test_aws_script_refuses_a_sourced_env(monkeypatch: pytest.MonkeyPatch) -> None:
    aws = _aws_script()
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA1")
    with pytest.raises(SystemExit, match="clean shell"):
        aws.main(["--bucket", "b"])


def test_snapshot_gap_counts_wall_clock_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A suspended Fly machine's monotonic clock stops; the gap must count suspended time.
    import cardsim.web.log_shipper as ls

    folder = _folder(tmp_path)
    store = CountingStore(tmp_path / "bucket")
    sh = _shipper(store, folder, snapshot_every=900)
    sh.start()
    assert sh.wait_idle()
    snap = snapshot_key("production", TODAY)
    (folder / f"{TODAY}.jsonl").write_bytes(DAYS[TODAY] * 2)
    now = time.time()
    monkeypatch.setattr(ls.time, "time", lambda: now + 1000)  # 16+ minutes of wall time later
    monkeypatch.setattr(ls.time, "monotonic", lambda: 0.0)  # ... none of it awake
    sh.notify()
    assert sh.wait_idle()
    assert store.puts.count(snap) == 2
    assert store.get(snap) == DAYS[TODAY] * 2
    monkeypatch.undo()
    assert sh.close()


def test_sync_folder_replaces_changes_and_reports_leftovers(tmp_path: Path) -> None:
    src, store = tmp_path / "src", LocalStore(tmp_path / "bucket")
    (src / "a").mkdir(parents=True)
    (src / "a" / "x.parquet").write_bytes(b"x1")
    (src / "y.json").write_bytes(b"y1")
    (src / "_work").mkdir()
    (src / "_work" / "z").write_bytes(b"skip")
    up, stale = sync_folder(store, src, "derived/human")
    assert up == ["derived/human/a/x.parquet", "derived/human/y.json",
                  "derived/human/MANIFEST.sha256"] and stale == []  # fmt: skip
    assert sync_folder(store, src, "derived/human") == ([], [])  # nothing changed
    (src / "y.json").write_bytes(b"y2")  # rebuilt: replaced, not refused
    (src / "a" / "x.parquet").unlink()
    up, stale = sync_folder(store, src, "derived/human")
    assert up == ["derived/human/y.json", "derived/human/MANIFEST.sha256"]
    assert stale == ["derived/human/a/x.parquet"]  # cannot delete: left out of the manifest
    assert store.get("derived/human/y.json") == b"y2"
    assert store.get("derived/human/MANIFEST.sha256").decode().endswith("  y.json\n")
    up, _ = sync_folder(store, src, "derived/p", names=["y.json"])
    assert up == ["derived/p/y.json", "derived/p/MANIFEST.sha256"]
