"""End to end on a versioned S3 bucket (moto): ship, grade and push, forget, ship again.

The real pieces, in the order they run in production: games write hand logs on the
volume, the log shipper seals a closed day and snapshots today (versions pile up), the
laptop restores, grades and pushes ``derived/``, then one player is forgotten (the
volume first, then the bucket), and the shipper keeps working on the redacted volume.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("moto")
pytest.importorskip("pyarrow")

import boto3
from moto import mock_aws

from cardsim.analysis.hand_logs import load_hands
from cardsim.analysis.players import player_stats
from cardsim.cli import main
from cardsim.data.check import check_paths
from cardsim.forget import DELETIONS_KEY, apply_forget, name_hash, plan_forget
from cardsim.storage import S3Store, restore, sha256
from cardsim.web.hand_log import HandLog
from cardsim.web.log_shipper import LogShipper
from cardsim.web.two_handed import WebGame

CLOSED = "2026-12-11"
BUCKET = "cardsim-test"


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> Any:
    for k, v in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                 "AWS_DEFAULT_REGION": "us-east-1", "AWS_REGION": "us-east-1"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    for k in ("AWS_ENDPOINT_URL_S3", "AWS_PROFILE", "CARDSIM_STORE", "BUCKET_NAME"):
        monkeypatch.delenv(k, raising=False)
    with mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket=BUCKET)
        c.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
        yield c


def _play(log: HandLog, player: str, seed: int, hands: int) -> None:
    g = WebGame(seed=seed, samples=10, bot="heuristic", hand_log=log)
    g.set_player(player)
    for i in range(hands):
        if i:
            g.new_hand()
        first = True
        while not g._is_done(g.state):
            moves = g.tracker.legal_moves()
            if first and len(moves) > 1:  # a choice taken back: an undone line
                g.act(moves[-1])
                g.undo()
                first = False
            g.act(moves[0])
    g.close_hand_log()


def _every_version(c: Any) -> list[tuple[str, bytes]]:
    out = []
    for v in c.list_object_versions(Bucket=BUCKET).get("Versions", []):
        body = c.get_object(Bucket=BUCKET, Key=v["Key"], VersionId=v["VersionId"])["Body"].read()
        out.append((v["Key"], gzip.decompress(body) if ".gz" in v["Key"] else body))
    return out


def _ship(store: S3Store, vol: Path, today: str) -> None:
    sh = LogShipper(store, vol, "production", snapshot_every=0, today=lambda: today)
    sh.start()
    assert sh.close() and sh.errors == 0


def test_ship_grade_push_forget_ship(s3: Any, tmp_path: Path) -> None:
    store = S3Store("cardsim-test", client=s3)
    vol = tmp_path / "volume"
    _play(HandLog(vol, names=True), "Alice", seed=1, hands=2)
    _play(HandLog(vol, names=True), "Dad", seed=2, hands=2)
    (today_file,) = vol.glob("*.jsonl")
    today = today_file.stem
    today_file.rename(vol / f"{CLOSED}.jsonl")  # yesterday, closed
    _play(HandLog(vol, names=True), "alice", seed=3, hands=1)  # same person, other case
    _ship(store, vol, today)  # seals the closed day, snapshots today
    _play(HandLog(vol, names=True), "Dad", seed=4, hands=1)
    _ship(store, vol, today)  # a second snapshot version
    keys = {k for k, _ in _every_version(s3)}
    assert any(CLOSED in k for k in keys) and any(today in k for k in keys)
    assert sum(today in k for k, _ in _every_version(s3)) > 1  # snapshot versions

    restored, out = tmp_path / "restored", tmp_path / "players"
    restore(store, restored)
    assert len(load_hands(restored)) == 6
    main(["players", str(restored), "--out", str(out), "--samples", "10", "--push",
          "--to", "s3://cardsim-test"])  # fmt: skip
    assert any(k.startswith("derived/human/decisions/") for k, _ in _every_version(s3))

    # Forget her: the volume first (fly ssh: cardsim data redact), then the bucket.
    main(["data", "redact", str(vol), "--player", "ALICE", "--apply"])
    plan = plan_forget(store, "Alice", local=[restored, out])
    assert len(plan.hands) == 3
    entry = apply_forget(store, plan, salt="pepper")

    versions = _every_version(s3)
    assert not [k for k, b in versions if b"alice" in b.lower()], "a version still names her"
    assert all(b"alice" not in f.read_bytes().lower() for f in vol.glob("*.jsonl"))
    log_lines = [json.loads(x) for x in store.get(DELETIONS_KEY).splitlines()]
    assert log_lines == [entry] and entry["name_sha256"] == name_hash("alice", "pepper")
    sealed = next(k for k, _ in versions if CLOSED in k and k.startswith("raw/hand_logs/"))
    head = store.head(sealed)
    assert head is not None
    assert head.meta["raw_sha256"] == sha256((vol / f"{CLOSED}.jsonl").read_bytes())

    # The shipper on the redacted volume: no conflict copy, nothing of hers comes back.
    _play(HandLog(vol, names=True), "Dad", seed=5, hands=1)
    _ship(store, vol, today)
    versions = _every_version(s3)
    assert not [k for k, _ in versions if ".conflict-" in k]
    assert not [k for k, b in versions if b"alice" in b.lower()]

    # The bucket restores to exactly the volume, and the stats rebuild without her.
    again = tmp_path / "again"
    restore(store, again)
    by_hand = {h["hand_id"] for h in load_hands(again)}
    assert by_hand == {h["hand_id"] for h in load_hands(vol)} and len(by_hand) == 4
    a, b = player_stats(load_hands(again)), player_stats(load_hands(vol))
    a.pop("generated"), b.pop("generated")
    assert a == b and {p["player"] for p in a["players"]} == {"Dad"}
    main(["players", str(again), "--out", str(out), "--samples", "10", "--push",
          "--to", "s3://cardsim-test"])  # fmt: skip
    pulled = tmp_path / "pulled"
    for key, body in ((o.key, store.get(o.key)) for o in store.list("derived/human/")):
        (pulled / key).parent.mkdir(parents=True, exist_ok=True)
        (pulled / key).write_bytes(body)
    assert check_paths([pulled / "derived" / "human"]).ok
    manifest = store.get("derived/human/MANIFEST.sha256").decode().splitlines()
    assert all(not any(line.split("  ")[1].rsplit("/", 1)[-1].startswith(f"{h}-")
                       for h in plan.hands) for line in manifest)  # fmt: skip
    assert b"alice" not in store.get("derived/players/players.json").lower()


def test_ship_dev_restore_forget(s3: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = S3Store(BUCKET, client=s3)
    vol, dev = tmp_path / "volume", tmp_path / "state" / "hand_logs"
    _play(HandLog(vol, names=True, environment="production"), "Dad", seed=1, hands=1)
    (today,) = (p.stem for p in vol.glob("*.jsonl"))
    _ship(store, vol, today)
    prod = {k: b for k, b in _every_version(s3)}
    _play(HandLog(dev, names=True, environment="development"), "Alice", seed=2, hands=1)
    _play(HandLog(dev, names=True, environment="development"), "Dad", seed=3, hands=1)

    monkeypatch.setenv("CARDSIM_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)  # forget's default local copies are relative
    main(["data", "ship-dev", "--to", f"s3://{BUCKET}"])
    dev_keys = {k for k, _ in _every_version(s3)} - set(prod)
    assert dev_keys == {f"raw/hand_logs_today/env=development/{today}.jsonl"}
    assert {k: b for k, b in _every_version(s3) if k in prod} == prod
    main(["data", "restore", "--from", f"s3://{BUCKET}", "--to", "r", "--env", "development"])
    assert (tmp_path / "r" / f"{today}.jsonl").read_bytes() == (dev / f"{today}.jsonl").read_bytes()

    # forget finds her under env=development, and in the local app's logs by default.
    main(["data", "forget", "Alice", "--from", f"s3://{BUCKET}"])  # dry run
    assert b"Alice" in (dev / f"{today}.jsonl").read_bytes()
    monkeypatch.setenv("CARDSIM_FORGET_SALT", "pepper")
    main(["data", "forget", "Alice", "--from", f"s3://{BUCKET}", "--apply"])
    assert b"alice" not in (dev / f"{today}.jsonl").read_bytes().lower()
    assert not [k for k, b in _every_version(s3) if b"alice" in b.lower()]
    main(["data", "ship-dev", "--to", f"s3://{BUCKET}"])  # nothing of hers comes back
    assert not [k for k, b in _every_version(s3) if b"alice" in b.lower()]
    assert {k: b for k, b in _every_version(s3) if k in prod} == prod
