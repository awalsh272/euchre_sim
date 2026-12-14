"""Hand-log shipping: stores, sealing, snapshots, isolation from the game, restore."""

from __future__ import annotations

import gzip
import io
import json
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
    status_key,
    sync_folder,
)
from cardsim.web.hand_log import HandLog
from cardsim.web.log_shipper import LogShipper, wrong_environment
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

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, **kw: Any) -> None:
        self.puts.append(key)
        super().put(key, data, meta, **kw)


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
    # Only today's snapshot (a new process re-sends it), and the heartbeat.
    assert sorted(store.puts[n:]) == [status_key("production"), snapshot_key("production", TODAY)]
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


class FlakyStore(CountingStore):
    """Fails its first ``fails`` calls (a network outage), then works."""

    def __init__(self, root: Path, fails: int) -> None:
        super().__init__(root)
        self.fails = fails

    def _maybe_fail(self) -> None:
        if self.fails > 0:
            self.fails -= 1
            raise OSError("connection reset")

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, **kw: Any) -> None:
        self._maybe_fail()
        super().put(key, data, meta, **kw)

    def head(self, key: str) -> Any:
        self._maybe_fail()
        return super().head(key)


def test_a_store_that_recovers_gets_everything_on_the_next_pass(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = FlakyStore(tmp_path / "bucket", fails=100)
    sh = _shipper(store, folder, snapshot_every=0)
    sh.ship_once(force=True)
    assert sh.errors == 2 and not store.puts  # sealing and the snapshot both failed
    store.fails = 0
    sh.ship_once(force=True)
    for day in ("2026-12-11", "2026-12-12"):
        assert gzip.decompress(store.get(sealed_key("production", day))) == DAYS[day]
    assert store.get(snapshot_key("production", TODAY)) == DAYS[TODAY]
    assert sh.errors == 2


class BadReadBackStore(CountingStore):
    """Stores sealed days, but reads them back the wrong size (a torn upload)."""

    def head(self, key: str) -> Any:
        info = super().head(key)
        if info is not None and key.endswith(".gz") and self.lie:
            return type(info)(info.key, info.size - 1, info.meta)
        return info

    lie = True


def test_a_sealed_day_that_does_not_read_back_is_an_error_and_retried(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = BadReadBackStore(tmp_path / "bucket")
    sh = _shipper(store, folder, snapshot_every=0)
    sh.ship_once(force=True)
    assert sh.errors == 1 and not sh._sealed  # not marked sealed, so it is tried again
    store.lie = False
    sh.ship_once(force=True)
    assert sh.errors == 1
    assert set(sh._sealed) == {"2026-12-11", "2026-12-12"}


def test_each_later_change_to_a_sealed_day_gets_its_own_conflict_copy(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = CountingStore(tmp_path / "bucket")
    sh = _shipper(store, folder)
    sh.ship_once(force=True)
    key = sealed_key("production", "2026-12-12")
    day = folder / "2026-12-12.jsonl"
    for n in (1, 2):
        day.write_bytes(day.read_bytes() + b'{"late":%d}\n' % n)
        sh.ship_once()
        assert gzip.decompress(store.get(f"{key}.conflict-{n}")) == day.read_bytes()
    _shipper(store, folder).ship_once()  # a restart finds both and uploads nothing new
    assert store.head(f"{key}.conflict-3") is None
    restored = restore(store, tmp_path / "back")
    assert (tmp_path / "back" / "2026-12-12.jsonl").read_bytes() == day.read_bytes()
    assert len(restored) == 3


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


# ---------------------------------------------------------------------- development logs
def _dev_folder(tmp_path: Path, name: str = "dev_logs") -> Path:
    d = tmp_path / name
    d.mkdir()
    for day, data in DAYS.items():
        (d / f"{day}.jsonl").write_bytes(
            data.replace(b'"seq"', b'"environment":"development","seq"')
        )
    return d


def test_wrong_environment_counts_other_and_missing() -> None:
    dev = b'{"environment":"development"}\n\n'
    assert wrong_environment(dev, "development") == 0
    assert wrong_environment(dev + b'{"environment":"production"}\n{}\nnot json\n',
                             "development") == 3  # fmt: skip


def test_ship_dev_goes_only_under_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bucket, folder = tmp_path / "bucket", _dev_folder(tmp_path)
    _shipper(LocalStore(bucket), _folder(tmp_path)).ship_once(force=True)  # production
    prod_before = {o.key: o.meta for o in LocalStore(bucket).list("raw/")}
    main(["data", "ship-dev", "--from", str(folder), "--to", str(bucket), "--dry-run"])
    out = capsys.readouterr().out
    assert "seal raw/hand_logs/env=development/2026/2026-12-11.jsonl.gz" in out
    assert "dry run" in out
    assert {o.key for o in LocalStore(bucket).list("raw/")} == set(prod_before)

    monkeypatch.setenv("CARDSIM_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "state").mkdir()
    folder.rename(tmp_path / "state" / "hand_logs")
    main(["data", "ship-dev", "--to", str(bucket)])  # the default folder
    store = LocalStore(bucket)
    new = {o.key for o in store.list("raw/")} - set(prod_before)
    assert new and all("/env=development/" in k for k in new)
    assert {o.key: o.meta for o in store.list("raw/") if o.key in prod_before} == prod_before
    main(["data", "restore", "--from", str(bucket), "--to", str(tmp_path / "r"),
          "--env", "development"])  # fmt: skip
    for p in (tmp_path / "state" / "hand_logs").glob("*.jsonl"):
        assert (tmp_path / "r" / p.name).read_bytes() == p.read_bytes()
    restore(store, tmp_path / "p")  # production restores without a dev line
    assert all(b"development" not in p.read_bytes() for p in (tmp_path / "p").glob("*"))
    main(["data", "ship-dev", "--to", str(bucket), "--dry-run"])
    assert "already sealed" in capsys.readouterr().out


def test_ship_dev_refuses_a_folder_with_other_records(tmp_path: Path) -> None:
    bucket, folder = tmp_path / "bucket", _dev_folder(tmp_path)
    with (folder / "2026-12-12.jsonl").open("ab") as f:
        f.write(b'{"kind":"hand","hand_id":"p","environment":"production"}\n')
    with pytest.raises(SystemExit, match=r"2026-12-12\.jsonl: 1 record"):
        main(["data", "ship-dev", "--from", str(folder), "--to", str(bucket)])
    assert not bucket.exists()
    with pytest.raises(SystemExit, match="no hand logs"):
        main(["data", "ship-dev", "--from", str(tmp_path / "none"), "--to", str(bucket)])


def test_require_env_refuses_a_mixed_file_but_ships_the_rest(tmp_path: Path) -> None:
    folder = _dev_folder(tmp_path)
    (folder / "2026-12-12.jsonl").write_bytes(DAYS["2026-12-12"])  # no environment
    store = CountingStore(tmp_path / "bucket")
    sh = LogShipper(store, folder, "development", today=lambda: TODAY, require_env=True)
    assert any(line.startswith("refuse 2026-12-12.jsonl") for line in sh.plan())
    sh.ship_once(force=True)
    assert sh.errors == 1
    assert store.puts == [sealed_key("development", "2026-12-11"),
                          snapshot_key("development", TODAY),
                          status_key("development")]  # fmt: skip


def test_local_play_web_never_ships_as_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("FLY_APP_NAME", raising=False)
    args = build_parser().parse_args(["play-web", "--ship-logs", "--ship-to", str(tmp_path / "b")])
    assert _log_shipper(args, HandLog(tmp_path / "l", environment="production")) is None
    assert "only from the hosted app" in capsys.readouterr().out
    dev = _log_shipper(args, HandLog(tmp_path / "l", environment="development"))
    assert dev is not None and dev.require_env and dev.close()
    monkeypatch.setenv("FLY_APP_NAME", "cardsim-euchre")
    prod = _log_shipper(args, HandLog(tmp_path / "l", environment="production"))
    assert prod is not None and not prod.require_env and prod.close()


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
    for policy in (aws.shipper_policy("b"), aws.laptop_policy("b"), aws.monitor_policy("b")):
        actions = [a for st in policy["Statement"] for a in
                   ([st["Action"]] if isinstance(st["Action"], str) else st["Action"])]  # fmt: skip
        assert not [a for a in actions if "Delete" in a or a.endswith("*")]
    laptop = [r for st in aws.laptop_policy("b")["Statement"] if "PutObject" in st["Action"]
              for r in st["Resource"]]  # fmt: skip
    assert sorted(r for r in laptop if "/raw/" in r) == [
        "arn:aws:s3:::b/raw/_status/env=development.json",
        "arn:aws:s3:::b/raw/hand_logs/env=development/*",
        "arn:aws:s3:::b/raw/hand_logs_today/env=development/*",
    ]
    monitor = aws.monitor_policy("b")["Statement"]
    assert {st["Action"] for st in monitor} == {"s3:ListBucket", "s3:GetObject"}
    assert [st["Resource"] for st in monitor if st["Action"] == "s3:GetObject"] == [
        "arn:aws:s3:::b/raw/_status/*"
    ]
    shipper = aws.shipper_policy("b")["Statement"]
    assert {r for st in shipper for r in [st["Resource"]]} == {
        "arn:aws:s3:::b",
        "arn:aws:s3:::b/raw/*",
    }


def test_aws_policies_hold_on_a_mocked_account(monkeypatch: pytest.MonkeyPatch) -> None:
    """The three keys' policies, enforced by moto's IAM: what each key can and cannot do."""
    moto = pytest.importorskip("moto")
    from moto.core import set_initial_no_auth_action_count

    for k, v in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                 "AWS_DEFAULT_REGION": "us-east-1"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    for k in ("AWS_ENDPOINT_URL_S3", "AWS_PROFILE", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    aws, bucket = _aws_script(), "cardsim-iam-test"
    import boto3

    def code(call: Any, **kw: Any) -> str:
        try:
            call(Bucket=bucket, **kw)
        except ClientError as exc:
            return str(exc.response["Error"]["Code"])
        return "ok"

    # The first 11 calls (the setup, as the admin) are not checked; every later one is.
    @moto.mock_aws
    @set_initial_no_auth_action_count(11)
    def run() -> dict[str, str]:
        s3, iam = boto3.client("s3"), boto3.client("iam")
        s3.create_bucket(Bucket=bucket)
        s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
        keys = {}
        for user, policy in (("shipper", aws.shipper_policy(bucket)),
                             ("laptop", aws.laptop_policy(bucket)),
                             ("monitor", aws.monitor_policy(bucket))):  # fmt: skip
            iam.create_user(UserName=user)
            iam.put_user_policy(UserName=user, PolicyName="p", PolicyDocument=json.dumps(policy))
            k = iam.create_access_key(UserName=user)["AccessKey"]
            keys[user] = boto3.client("s3", aws_access_key_id=k["AccessKeyId"],
                                      aws_secret_access_key=k["SecretAccessKey"])  # fmt: skip
        ship, lap, mon = keys["shipper"], keys["laptop"], keys["monitor"]
        vid = ship.put_object(Bucket=bucket, Key="raw/a", Body=b"1")["VersionId"]
        ship.put_object(Bucket=bucket, Key="raw/_status/env=production.json", Body=b"{}")
        lap.put_object(Bucket=bucket, Key="derived/a", Body=b"1")
        return {
            "ship get raw": code(ship.get_object, Key="raw/a"),
            "ship put derived": code(ship.put_object, Key="derived/b", Body=b"1"),
            "ship put generated": code(ship.put_object, Key="generated/b", Body=b"1"),
            "ship get derived": code(ship.get_object, Key="derived/a"),
            "ship delete": code(ship.delete_object, Key="raw/a"),
            "ship delete version": code(ship.delete_object, Key="raw/a", VersionId=vid),
            "lap put generated": code(lap.put_object, Key="generated/b", Body=b"1"),
            "lap get raw": code(lap.get_object, Key="raw/a"),
            "lap get version": code(lap.get_object, Key="raw/a", VersionId=vid),
            "lap put raw": code(lap.put_object, Key="raw/b", Body=b"1"),
            "lap put admin": code(lap.put_object, Key="admin/deletions.jsonl", Body=b"1"),
            "lap delete": code(lap.delete_object, Key="derived/a"),
            "lap delete version": code(lap.delete_object, Key="raw/a", VersionId=vid),
            "lap put dev status": code(lap.put_object, Key="raw/_status/env=development.json",
                                       Body=b"1"),
            "lap put prod status": code(lap.put_object, Key="raw/_status/env=production.json",
                                        Body=b"1"),
            "mon list raw": code(mon.list_objects_v2, Prefix="raw/"),
            "mon get status": code(mon.get_object, Key="raw/_status/env=production.json"),
            # Not here: listing outside raw/ (moto ignores the s3:prefix condition;
            # scripts/aws_storage.py --check tests it on AWS).
            "mon get raw": code(mon.get_object, Key="raw/a"),
            "mon put status": code(mon.put_object, Key="raw/_status/env=production.json",
                                   Body=b"1"),
            "mon delete": code(mon.delete_object, Key="raw/_status/env=production.json"),
        }  # fmt: skip

    got = run()
    allowed = {"ship get raw", "lap put generated", "lap get raw", "lap get version",
               "lap put dev status", "mon list raw", "mon get status"}  # fmt: skip
    assert {k for k, v in got.items() if v == "ok"} == allowed, got
    assert all(v == "AccessDenied" for k, v in got.items() if k not in allowed), got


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
