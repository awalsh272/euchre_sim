"""Backups that stop are noticed: the shipper's heartbeat, ``/healthz?deep=1`` and
``cardsim data status`` (the check the scheduled backup-alert workflow runs)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from cardsim.cli import _log_shipper, _shipping_health, build_parser, main
from cardsim.storage import LocalStore, S3Store, sealed_key, snapshot_key, status_key
from cardsim.web.hand_log import HandLog
from cardsim.web.log_shipper import LogShipper, heartbeat_problems
from cardsim.web.server import make_server
from cardsim.web.two_handed import WebGame

TODAY = "2026-12-13"
DAYS = {
    "2026-12-11": b'{"kind":"hand","hand_id":"a","seq":1}\n',
    "2026-12-12": b'{"kind":"hand","hand_id":"c","seq":1}\n',
    TODAY: b'{"kind":"hand","hand_id":"d","seq":1}\n',
}
STATUS = status_key("production")


def _folder(tmp_path: Path) -> Path:
    d = tmp_path / "hand_logs"
    d.mkdir()
    for day, data in DAYS.items():
        (d / f"{day}.jsonl").write_bytes(data)
    return d


def _shipper(store: Any, folder: Path, **kw: Any) -> LogShipper:
    return LogShipper(store, folder, "production", today=lambda: TODAY, **kw)


class LogsDownStore(LocalStore):
    """Hand-log uploads fail (until ``down`` is cleared); the heartbeat still lands."""

    down = True

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, **kw: Any) -> None:
        if self.down and not key.startswith("raw/_status/"):
            raise OSError("bucket down")
        super().put(key, data, meta, **kw)


class HeartbeatDownStore(LocalStore):
    """Everything works except writing the heartbeat."""

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, **kw: Any) -> None:
        if key.startswith("raw/_status/"):
            raise PermissionError("AccessDenied")
        super().put(key, data, meta, **kw)


def _status(store_root: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, str]:
    try:
        main(["data", "status", "--from", str(store_root), *extra])
        code = 0
    except SystemExit as exc:
        code = int(exc.code or 0)
    return code, capsys.readouterr().out


# ---------------------------------------------------------------------- the heartbeat
def test_each_pass_writes_a_heartbeat(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = LocalStore(tmp_path / "bucket")
    sh = _shipper(store, _folder(tmp_path))
    sh.ship_once(force=True)
    hb = json.loads(store.get(STATUS))
    assert hb["state"] == "ok" and hb["environment"] == "production"
    assert hb["errors"] == 0 and hb["last_error"] is None and hb["last_ok"]
    assert hb["last_sealed_day"] == "2026-12-12"
    assert hb["last_hand"] and hb["schema"] == 1
    assert heartbeat_problems(hb) == []
    code, out = _status(tmp_path / "bucket", capsys)
    assert code == 0 and out.rstrip().endswith("ok"), out


def test_a_failing_store_is_an_error_and_alerts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    store = LogsDownStore(tmp_path / "bucket")
    sh = _shipper(store, _folder(tmp_path))
    with caplog.at_level(logging.WARNING, logger="cardsim.web.log_shipper"):
        sh.ship_once(force=True)
    failures = [r for r in caplog.records if "failed" in r.getMessage()]
    assert failures and all(r.levelno == logging.ERROR for r in failures)
    hb = json.loads(store.get(STATUS))
    assert hb["state"] == "error" and hb["errors"] == 2 and hb["last_ok"] is None
    assert "bucket down" in hb["last_error_message"]
    code, out = _status(tmp_path / "bucket", capsys)
    assert code == 1 and "newer than the last success" in out, out

    store.down = False  # the bucket comes back: the next pass clears the alert
    time.sleep(0.01)
    sh.ship_once(force=True)
    hb = json.loads(store.get(STATUS))
    assert hb["state"] == "ok" and hb["errors"] == 2 and hb["last_ok"] > hb["last_error"]
    assert _status(tmp_path / "bucket", capsys)[0] == 0


def test_a_failing_heartbeat_never_stops_shipping(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = HeartbeatDownStore(tmp_path / "bucket")
    sh = _shipper(store, _folder(tmp_path))
    with caplog.at_level(logging.ERROR, logger="cardsim.web.log_shipper"):
        sh.ship_once(force=True)  # does not raise
    assert store.head(sealed_key("production", "2026-12-12")) is not None
    assert store.head(snapshot_key("production", TODAY)) is not None
    assert sh.errors == 0 and sh.heartbeat_errors == 1 and sh.state() == "ok"
    assert any("heartbeat not written" in r.getMessage() for r in caplog.records)


def test_a_stale_heartbeat_alerts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bucket = tmp_path / "bucket"
    store = LocalStore(bucket)
    _shipper(store, _folder(tmp_path)).ship_once(force=True)
    hour_ago = time.time() - 3600
    hb = json.loads(store.get(STATUS))
    # A shipper without a heartbeat (or whose heartbeats fail) keeps writing hand logs:
    # the heartbeat is older than the newest hand log in the bucket.
    then = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(hour_ago))
    store.put(STATUS, json.dumps({**hb, "updated": then, "last_ok": then,
                                  "last_hand": then}).encode())  # fmt: skip
    os.utime(bucket / STATUS, (hour_ago, hour_ago))
    code, out = _status(bucket, capsys)
    assert code == 1 and "heartbeats are not being written" in out, out
    assert _status(bucket, capsys, "--slack-minutes", "120")[0] == 0


def test_no_heartbeat_alerts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = LocalStore(tmp_path / "bucket")
    _shipper(store, _folder(tmp_path), heartbeat=False).ship_once(force=True)
    code, out = _status(tmp_path / "bucket", capsys)
    assert code == 1 and "no heartbeat" in out, out


def test_heartbeat_problems_rules() -> None:
    hb = {"state": "ok", "updated": "2026-12-13T10:00:00+00:00",
          "last_ok": "2026-12-13T10:00:00+00:00", "last_error": None, "errors": 0,
          "last_hand": "2026-12-13T09:59:00+00:00", "snapshot_every": 900}  # fmt: skip
    assert heartbeat_problems(hb) == []
    # A hand well past the last success never shipped.
    late = heartbeat_problems({**hb, "last_hand": "2026-12-13T11:00:00+00:00"})
    assert len(late) == 1 and "had not shipped" in late[0]
    # An error before the last success is history, not a problem.
    assert heartbeat_problems({**hb, "last_error": "2026-12-13T09:00:00+00:00"}) == []
    assert heartbeat_problems({**hb, "heartbeat_errors": 2})  # some heartbeats were lost
    # The app's own view: shipping disabled, or a hand newer than the last success.
    off = heartbeat_problems(hb, app={"state": "disabled", "reason": "ValueError"})
    assert off == ["the app says shipping is disabled: ValueError"]
    app = {"state": "ok", "last_hand": "2026-12-14T08:00:00+00:00"}
    assert "newer than the heartbeat's last success" in heartbeat_problems(hb, app=app)[0]
    assert heartbeat_problems(hb, app={"state": "ok", "last_hand": hb["last_hand"]}) == []
    assert heartbeat_problems(None, app={"state": "off"})[1].startswith("the app says")


# ---------------------------------------------------------------------- a missing store
def test_a_missing_store_disables_shipping_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("CARDSIM_STORE", raising=False)
    monkeypatch.delenv("BUCKET_NAME", raising=False)
    monkeypatch.setenv("FLY_APP_NAME", "cardsim-test")
    args = build_parser().parse_args(["play-web", "--ship-logs"])
    with caplog.at_level(logging.ERROR):
        assert _log_shipper(args, HandLog(tmp_path / "l", environment="production")) is None
    assert "BACKUPS DISABLED" in capsys.readouterr().out
    assert any(r.levelno == logging.ERROR and "DISABLED" in r.getMessage()
               for r in caplog.records)  # fmt: skip
    assert _shipping_health(args, None)() == {"state": "disabled", "reason": "ValueError"}
    off = build_parser().parse_args(["play-web", "--no-ship-logs"])
    assert _shipping_health(off, None)()["state"] == "off"


# ---------------------------------------------------------------------- /healthz?deep=1
def _get(port: int, path: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


@pytest.fixture
def serve_with() -> Any:
    servers = []

    def start(health: Any) -> int:
        srv = make_server(WebGame(seed=1, samples=10), port=0, health=health)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return int(srv.server_address[1])

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def test_deep_healthz_reports_the_shipper(
    tmp_path: Path, serve_with: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    store = LogsDownStore(tmp_path / "bucket")
    sh = _shipper(store, _folder(tmp_path))
    sh.ship_once(force=True)  # in error
    port = serve_with(lambda: sh.status(public=True))
    assert _get(port, "/healthz") == (200, b"ok")  # Fly's check: unchanged
    code, body = _get(port, "/healthz?deep=1")
    data = json.loads(body)
    assert code == 503 and data["status"] == "degraded"
    shipper = data["shipper"]
    assert shipper["state"] == "error" and shipper["last_error_kind"] == "OSError"
    assert "last_error_message" not in shipper and "bucket down" not in body.decode()

    # data status --url asks the app too.
    code, out = _status(tmp_path / "bucket", capsys, "--url", f"http://127.0.0.1:{port}")
    assert code == 1 and "the app says shipping is error" in out, out

    store.down = False
    time.sleep(0.01)
    sh.ship_once(force=True)
    code, body = _get(port, "/healthz?deep=1")
    assert code == 200 and json.loads(body)["shipper"]["state"] == "ok"
    assert _status(tmp_path / "bucket", capsys, "--url", f"http://127.0.0.1:{port}")[0] == 0


def test_deep_healthz_without_a_shipper_and_with_a_broken_reporter(serve_with: Any) -> None:
    port = serve_with(None)
    code, body = _get(port, "/healthz?deep=1")
    assert code == 200 and json.loads(body)["shipper"] == {"state": "off"}

    def broken() -> dict[str, Any]:
        raise RuntimeError("boom")

    port = serve_with(broken)
    code, body = _get(port, "/healthz?deep=1")
    assert code == 503 and json.loads(body)["shipper"]["state"] == "unknown"
    assert _get(port, "/healthz") == (200, b"ok")


# ---------------------------------------------------------------------- on S3 (moto)
def test_status_on_a_mocked_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    moto = pytest.importorskip("moto")
    import boto3

    for k, v in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                 "AWS_DEFAULT_REGION": "us-east-1"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    for k in ("AWS_ENDPOINT_URL_S3", "AWS_PROFILE", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    folder = _folder(tmp_path)
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="bkt")
        store = S3Store("bkt")
        assert next(iter(store.list("raw/")), None) is None
        _shipper(store, folder).ship_once(force=True)
        assert all(i.modified is not None for i in store.list("raw/"))
        main(["data", "status", "--from", "s3://bkt"])
        assert capsys.readouterr().out.rstrip().endswith("ok")
        with pytest.raises(SystemExit):
            main(["data", "status", "--from", "s3://bkt", "--env", "development"])
        assert "no heartbeat" in capsys.readouterr().out
