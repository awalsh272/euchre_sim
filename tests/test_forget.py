"""Forgetting one person: the bucket (every version), derived/, local copies, the log."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("botocore")

from botocore.exceptions import ClientError

from cardsim.cli import main
from cardsim.forget import DELETIONS_KEY, apply_forget, name_hash, plan_forget, redact
from cardsim.storage import S3Store, gzip_bytes, sha256


class VersionedS3:
    """Enough of a versioned boto3 S3 client for forget."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self) -> None:
        self.versions: dict[str, list[tuple[str, bytes, dict[str, str]]]] = {}
        self.n = 0

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentMD5: str,
                   Metadata: dict[str, str]) -> None:  # fmt: skip
        self.n += 1
        self.versions.setdefault(Key, []).append((f"v{self.n}", Body, Metadata))

    def _find(self, key: str, vid: str | None) -> tuple[str, bytes, dict[str, str]]:
        vs = self.versions.get(key) or []
        if not vs:
            raise self.exceptions.NoSuchKey()
        if vid is None:
            return vs[-1]
        return next(v for v in vs if v[0] == vid)

    def get_object(self, Bucket: str, Key: str, VersionId: str | None = None) -> dict[str, Any]:
        return {"Body": io.BytesIO(self._find(Key, VersionId)[1])}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if not self.versions.get(Key):
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        _, body, meta = self.versions[Key][-1]
        return {"ContentLength": len(body), "Metadata": meta}

    def list_objects_v2(self, Bucket: str, Prefix: str, **kw: Any) -> dict[str, Any]:
        keys = sorted(k for k, v in self.versions.items() if v and k.startswith(Prefix))
        return {"Contents": [{"Key": k, "Size": len(self.versions[k][-1][1])} for k in keys]}

    def list_object_versions(self, Bucket: str, Prefix: str, **kw: Any) -> dict[str, Any]:
        out = []
        for k in sorted(self.versions):
            if k.startswith(Prefix):
                vs = self.versions[k]
                out += [{"Key": k, "VersionId": vid, "IsLatest": i == len(vs) - 1}
                        for i, (vid, _, _) in enumerate(vs)]  # fmt: skip
        return {"Versions": out}

    def delete_object(self, Bucket: str, Key: str, VersionId: str) -> None:
        self.versions[Key] = [v for v in self.versions[Key] if v[0] != VersionId]

    def every_body(self) -> list[bytes]:
        return [gzip.decompress(b) if ".gz" in k else b
                for k, vs in self.versions.items() for _, b, _ in vs]  # fmt: skip


def _line(player: str, hand: str) -> bytes:
    return json.dumps({"kind": "hand", "player": player, "hand_id": hand}).encode() + b"\n"


SEALED = "raw/hand_logs/env=production/2026/2026-12-11.jsonl.gz"
TODAY = "raw/hand_logs_today/env=production/2026-12-13.jsonl"


@pytest.fixture
def bucket() -> tuple[S3Store, VersionedS3]:
    fake = VersionedS3()
    s = S3Store("b", client=fake)
    day = _line("Dad", "d1") + _line("Alice", "a1") + _line("Dad", "d2")
    s.put(SEALED, gzip_bytes(day), {"raw_sha256": sha256(day), "raw_size": str(len(day))})
    s.put(TODAY, _line("alice", "a2"))  # an older snapshot: a version of its own
    s.put(TODAY, _line("alice", "a2") + _line("Dad", "d3"))
    for h in ("a1", "d1"):
        s.put(f"derived/human/decisions/variant=two_handed/{h}-1-w200-review-2.parquet", b"x")
    s.put("derived/human/MANIFEST.sha256",
          b"aa  decisions/variant=two_handed/a1-1-w200-review-2.parquet\n"
          b"bb  decisions/variant=two_handed/d1-1-w200-review-2.parquet\n")  # fmt: skip
    s.put("derived/players/players.json", b'{"players": ["Alice", "Dad"]}')
    s.put("derived/players/players.json", b'{"players": ["Alice", "Dad"], "v": 2}')
    s.put("generated/2h-mix/v1/card.json", b"{}")
    return s, fake


def test_redact_keeps_other_lines_byte_for_byte() -> None:
    data = _line("Dad", "d1") + b"not json\n" + _line("ALICE", "a1") + _line("Dad", "d2")
    kept, ids = redact(data, "alice")
    assert ids == {"a1"} and kept == _line("Dad", "d1") + b"not json\n" + _line("Dad", "d2")


def test_forget_everywhere(bucket: tuple[S3Store, VersionedS3], tmp_path: Path) -> None:
    s, fake = bucket
    mirror = tmp_path / "mirror" / "raw" / "hand_logs" / "env=production" / "2026"
    mirror.mkdir(parents=True)
    day = _line("Dad", "d1") + _line("Alice", "a1")
    (mirror / "2026-12-11.jsonl.gz").write_bytes(gzip_bytes(day))
    (mirror / "2026-12-11.jsonl.gz.meta").write_text("sha256=old\n")
    graded = tmp_path / "players" / "graded" / "decisions" / "variant=two_handed"
    graded.mkdir(parents=True)
    (graded / "a1-1-w200-review-2.parquet").write_bytes(b"x")
    (graded / "d1-1-w200-review-2.parquet").write_bytes(b"x")
    (tmp_path / "players" / "players.json").write_text("{}")

    plan = plan_forget(s, "Alice", local=[tmp_path / "mirror", tmp_path / "players"])
    assert plan.hands == {"a1", "a2"}
    assert sorted(plan.replace) == [SEALED, TODAY]
    assert fake.versions[TODAY][-1][1].count(b"alice") == 1  # dry run: nothing changed yet
    with pytest.raises(ValueError, match="CARDSIM_FORGET_SALT"):
        apply_forget(s, plan)
    entry = apply_forget(s, plan, salt="pepper")

    assert not any(b"lice" in b for b in fake.every_body())  # no version anywhere has her
    assert s.get(TODAY) == _line("Dad", "d3") and len(fake.versions[TODAY]) == 1
    kept = _line("Dad", "d1") + _line("Dad", "d2")
    assert gzip.decompress(s.get(SEALED)) == kept
    assert s.head(SEALED).meta["raw_sha256"] == sha256(kept)  # type: ignore[union-attr]
    keys = [i.key for i in s.list("")]
    assert "derived/human/decisions/variant=two_handed/a1-1-w200-review-2.parquet" not in keys
    assert "derived/human/decisions/variant=two_handed/d1-1-w200-review-2.parquet" in keys
    assert b"a1-" not in s.get("derived/human/MANIFEST.sha256")
    assert not fake.versions["derived/players/players.json"]  # rebuilt by players --push
    assert "generated/2h-mix/v1/card.json" in keys
    log = [json.loads(x) for x in s.get(DELETIONS_KEY).splitlines()]
    assert log == [entry] and entry["name_sha256"] == name_hash("ALICE", "pepper")
    assert entry["hands"] == 2

    assert gzip.decompress((mirror / "2026-12-11.jsonl.gz").read_bytes()) == _line("Dad", "d1")
    assert "raw_sha256=" in (mirror / "2026-12-11.jsonl.gz.meta").read_text()
    assert sorted(p.name for p in graded.iterdir()) == ["d1-1-w200-review-2.parquet"]
    assert not (tmp_path / "players" / "players.json").exists()
    assert not plan_forget(s, "Alice").hands  # nothing left to find


def test_cli_dry_run_and_redact(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    logs = tmp_path / "hand_logs"
    logs.mkdir()
    day = logs / "2026-12-13.jsonl"
    day.write_bytes(_line("Dad", "d1") + _line("Alice", "a1"))
    main(["data", "redact", str(logs), "--player", "alice"])
    assert "dry run" in capsys.readouterr().out and b"Alice" in day.read_bytes()
    main(["data", "redact", str(logs), "--player", "alice", "--apply"])
    assert day.read_bytes() == _line("Dad", "d1")
    store = tmp_path / "store"
    (store / "raw" / "hand_logs_today").mkdir(parents=True)
    (store / "raw" / "hand_logs_today" / "x.jsonl").write_bytes(_line("Dad", "d9"))
    main(["data", "forget", "alice", "--from", str(store), "--local", str(logs)])
    assert "nothing found" in capsys.readouterr().out
