"""Storage integrity: write-once keys, verified ``derived/`` reads, restore and its drill.

Audit gaps 6, 7, 8 and the restore part of 12 (``docs/data_pipeline_audit.md``).
"""

from __future__ import annotations

import fnmatch
import gzip
import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cardsim.cli import main
from cardsim.storage import (
    LocalStore,
    S3Store,
    gzip_bytes,
    pull_verified,
    push_folder,
    restore,
    restore_drill,
    sealed_key,
    sha256,
    snapshot_key,
    source_hashes,
    sync_folder,
)
from cardsim.web.log_shipper import LogShipper

TODAY = "2026-12-13"
BUCKET = "cardsim-integrity-test"
DAYS = {
    "2026-12-11": b'{"kind":"hand","hand_id":"a","seq":1}\n',
    "2026-12-12": b'{"kind":"hand","hand_id":"c","seq":1}\n',
    TODAY: b'{"kind":"hand","hand_id":"d","seq":1}\n',
}


def _folder(tmp_path: Path) -> Path:
    d = tmp_path / "hand_logs"
    d.mkdir(parents=True)
    for day, data in DAYS.items():
        (d / f"{day}.jsonl").write_bytes(data)
    return d


def _shipper(store: Any, folder: Path) -> LogShipper:
    return LogShipper(store, folder, "production", today=lambda: TODAY, snapshot_every=0)


def _aws_script() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "aws_storage.py"
    spec = importlib.util.spec_from_file_location("aws_storage_integrity", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def moto_s3(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """A boto3 S3 client on a versioned moto bucket."""
    moto = pytest.importorskip("moto")
    import boto3

    for k, v in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                 "AWS_DEFAULT_REGION": "us-east-1"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    for k in ("AWS_ENDPOINT_URL_S3", "AWS_PROFILE", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    with moto.mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket=BUCKET)
        client.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
        yield client


# ---------------------------------------------------------------------- gap 6: write once
def test_local_store_if_none_match(tmp_path: Path) -> None:
    s = LocalStore(tmp_path)
    s.put("k", b"one", if_none_match=True)
    with pytest.raises(FileExistsError):
        s.put("k", b"two", if_none_match=True)
    assert s.get("k") == b"one" and s.head("k").meta["sha256"] == sha256(b"one")  # type: ignore[union-attr]
    assert not list(tmp_path.glob("*.part"))
    s.put("k", b"three")  # without it, a plain overwrite as before
    assert s.get("k") == b"three"


def test_s3_store_if_none_match_on_moto(moto_s3: Any) -> None:
    s = S3Store(BUCKET, "pre", client=moto_s3)
    s.put("raw/hand_logs/x.gz", b"one", {"raw_sha256": "r"}, if_none_match=True)
    with pytest.raises(FileExistsError):
        s.put("raw/hand_logs/x.gz", b"two", if_none_match=True)
    assert s.get("raw/hand_logs/x.gz") == b"one"
    versions = moto_s3.list_object_versions(Bucket=BUCKET, Prefix="pre/")["Versions"]
    assert len(versions) == 1  # the refused write made no version
    s.put("raw/hand_logs/x.gz", b"two")  # unconditional still works (the policy forbids it)
    assert s.get("raw/hand_logs/x.gz") == b"two"


def test_shipper_seals_and_copies_conflicts_on_moto(moto_s3: Any, tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    store = S3Store(BUCKET, client=moto_s3)
    sh = _shipper(store, folder)
    sh.ship_once(force=True)
    assert sh.errors == 0
    key = sealed_key("production", "2026-12-12")
    day = folder / "2026-12-12.jsonl"
    for n in (1, 2):
        day.write_bytes(day.read_bytes() + b'{"late":%d}\n' % n)
        sh.ship_once(force=True)
        assert gzip.decompress(store.get(f"{key}.conflict-{n}")) == day.read_bytes()
    (folder / f"{TODAY}.jsonl").write_bytes(DAYS[TODAY] + b'{"more":1}\n')
    sh.ship_once(force=True)  # today's snapshot is overwritten, as before
    assert store.get(snapshot_key("production", TODAY)).endswith(b'{"more":1}\n')
    assert sh.errors == 0
    out = tmp_path / "back"
    restore(store, out)
    assert (out / "2026-12-12.jsonl").read_bytes() == day.read_bytes()


class StaleHeadStore(LocalStore):
    """A store whose first ``head`` of one key says missing: another writer raced us."""

    def __init__(self, root: Path, stale: str) -> None:
        super().__init__(root)
        self.stale: str | None = stale

    def head(self, key: str) -> Any:
        if key == self.stale:
            self.stale = None
            return None
        return super().head(key)


def test_a_412_on_sealing_finds_the_same_day_already_sealed(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    key = sealed_key("production", "2026-12-12")
    store = StaleHeadStore(tmp_path / "bucket", key)
    data = DAYS["2026-12-12"]
    store.put(key, gzip_bytes(data), {"raw_sha256": sha256(data)}, if_none_match=True)
    sh = _shipper(store, folder)
    sh.ship_once(force=True)
    assert sh.errors == 0 and sh._sealed["2026-12-12"] == sha256(data)
    assert store.head(f"{key}.conflict-1") is None  # identical: no conflict copy


def test_a_412_on_sealing_other_content_makes_a_conflict_copy(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    key = sealed_key("production", "2026-12-12")
    store = StaleHeadStore(tmp_path / "bucket", key)
    other = b'{"kind":"hand","hand_id":"other","seq":1}\n'
    store.put(key, gzip_bytes(other), {"raw_sha256": sha256(other)}, if_none_match=True)
    sh = _shipper(store, folder)
    sh.ship_once(force=True)
    assert sh.errors == 0
    assert gzip.decompress(store.get(key)) == other  # never replaced
    assert gzip.decompress(store.get(f"{key}.conflict-1")) == DAYS["2026-12-12"]


def test_push_folder_after_a_412(tmp_path: Path) -> None:
    src = tmp_path / "v1"
    src.mkdir()
    (src / "a.parquet").write_bytes(b"a")
    store = StaleHeadStore(tmp_path / "bucket", "generated/d/v1/a.parquet")
    store.put("generated/d/v1/a.parquet", b"a")  # identical, written since our head
    assert push_folder(store, src, "generated/d/v1") == []
    store.stale = "generated/d/v1/a.parquet"
    (src / "a.parquet").write_bytes(b"changed")
    with pytest.raises(FileExistsError, match="immutable"):
        push_folder(store, src, "generated/d/v1")
    assert store.get("generated/d/v1/a.parquet") == b"a"


def test_push_folder_on_moto_never_replaces(moto_s3: Any, tmp_path: Path) -> None:
    src = tmp_path / "v1"
    src.mkdir()
    (src / "a.parquet").write_bytes(b"a")
    (src / "card.json").write_bytes(b"{}")
    store = S3Store(BUCKET, client=moto_s3)
    assert push_folder(store, src, "generated/d/v1") == ["generated/d/v1/a.parquet",
                                                         "generated/d/v1/card.json"]  # fmt: skip
    assert push_folder(store, src, "generated/d/v1") == []  # resume: nothing to do
    (src / "a.parquet").write_bytes(b"b")
    with pytest.raises(FileExistsError):
        push_folder(store, src, "generated/d/v1")


# The bucket policy's WriteOnceOnly statement, evaluated the way S3 does for the
# condition keys it uses: Null (true when the header is absent) and ArnLike (wildcards).
SHIPPER_ARN = "arn:aws:iam::123456789012:user/cardsim/cardsim-shipper"
LAPTOP_ARN = "arn:aws:iam::123456789012:user/cardsim/cardsim-laptop"
OWNER_ARN = "arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_Admin/owner"


def _denied(policy: dict[str, Any], principal: str, key: str, if_none_match: bool) -> bool:
    for st in policy["Statement"]:
        if st["Effect"] != "Deny" or st["Action"] not in ("s3:PutObject", "s3:*"):
            continue
        resources = st["Resource"] if isinstance(st["Resource"], list) else [st["Resource"]]
        if not any(fnmatch.fnmatchcase(f"arn:aws:s3:::b/{key}", r) for r in resources):
            continue
        cond, hit = st.get("Condition", {}), True
        for op, pairs in cond.items():
            for name, want in pairs.items():
                if op == "Null" and name == "s3:if-none-match":
                    hit &= (not if_none_match) == (want == "true")
                elif op == "ArnLike" and name == "aws:PrincipalArn":
                    hit &= fnmatch.fnmatchcase(principal, want)
                elif op == "Bool" and name == "aws:SecureTransport":
                    hit &= want == "false" and False  # every call here is over TLS
                else:
                    raise AssertionError(f"unexpected condition {op} {name}")
        if hit:
            return True
    return False


def test_bucket_policy_denies_unconditional_writes_where_immutable() -> None:
    policy = _aws_script().bucket_policy("b")
    sealed = sealed_key("production", "2026-12-12")
    cases = {
        (SHIPPER_ARN, sealed, False): True,
        (SHIPPER_ARN, sealed, True): False,
        (SHIPPER_ARN, f"{sealed}.conflict-3", True): False,
        (SHIPPER_ARN, f"{sealed}.conflict-3", False): True,
        (SHIPPER_ARN, snapshot_key("production", TODAY), False): False,  # overwritten
        (SHIPPER_ARN, "raw/_status/env=production.json", False): False,
        (LAPTOP_ARN, "generated/d/v1/card.json", False): True,
        (LAPTOP_ARN, "generated/d/v1/card.json", True): False,
        (LAPTOP_ARN, "derived/human/MANIFEST.sha256", False): False,  # rebuilt in place
        (LAPTOP_ARN, sealed_key("development", "2026-12-12"), True): False,
        (LAPTOP_ARN, snapshot_key("development", TODAY), False): False,
        (OWNER_ARN, sealed, False): False,  # forget replaces a day with its redacted copy
        (OWNER_ARN, "admin/deletions.jsonl", False): False,
    }
    got = {case: _denied(policy, *case) for case in cases}
    assert got == cases


class PolicyStore(LocalStore):
    """A store that refuses what the bucket policy would refuse for one principal."""

    def __init__(self, root: Path, principal: str) -> None:
        super().__init__(root)
        self.policy = _aws_script().bucket_policy("b")
        self.principal = principal

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, *,
            if_none_match: bool = False) -> None:  # fmt: skip
        if _denied(self.policy, self.principal, key, if_none_match):
            raise PermissionError(f"AccessDenied: {key}")
        super().put(key, data, meta, if_none_match=if_none_match)


def test_the_policy_blocks_none_of_our_own_writes(tmp_path: Path) -> None:
    """Every write the shipper, push and sync make passes the policy."""
    folder = _folder(tmp_path)
    ship = PolicyStore(tmp_path / "bucket", SHIPPER_ARN)
    sh = _shipper(ship, folder)
    sh.ship_once(force=True)
    (folder / "2026-12-12.jsonl").write_bytes(DAYS["2026-12-12"] + b'{"late":1}\n')
    (folder / f"{TODAY}.jsonl").write_bytes(DAYS[TODAY] + b'{"more":1}\n')
    sh.ship_once(force=True)
    assert sh.errors == 0
    assert ship.head(sealed_key("production", "2026-12-12") + ".conflict-1") is not None
    lap = PolicyStore(tmp_path / "bucket", LAPTOP_ARN)
    src = tmp_path / "v1"
    src.mkdir()
    (src / "card.json").write_bytes(b"{}")
    assert push_folder(lap, src, "generated/d/v1") == ["generated/d/v1/card.json"]
    sync_folder(lap, src, "derived/human")
    (src / "card.json").write_bytes(b'{"a":1}')
    sync_folder(lap, src, "derived/human")  # derived/ is replaced in place
    dev = LogShipper(lap, _folder(tmp_path / "dev"), "development", today=lambda: TODAY)
    dev.ship_once(force=True)
    assert dev.errors == 0


# ---------------------------------------------------------------------- gap 7: derived/
def _derived(tmp_path: Path) -> LocalStore:
    src = tmp_path / "graded"
    (src / "h").mkdir(parents=True)
    (src / "h" / "x.parquet").write_bytes(b"x1")
    (src / "y.parquet").write_bytes(b"y1")
    store = LocalStore(tmp_path / "bucket")
    sync_folder(store, src, "derived/human")
    store.put("derived/human/leftover.parquet", b"stale")  # not in the manifest
    return store


def test_pull_verified_copies_what_the_manifest_lists(tmp_path: Path) -> None:
    store = _derived(tmp_path)
    out = tmp_path / "out"
    assert pull_verified(store, "derived/human", out) == ["h/x.parquet", "y.parquet"]
    assert (out / "h" / "x.parquet").read_bytes() == b"x1"
    assert (out / "MANIFEST.sha256").is_file() and not (out / "leftover.parquet").exists()
    assert pull_verified(store, "derived/human", out) == []  # nothing new
    assert not [p for p in out.rglob("*") if p.name.endswith(".tmp")]


class MidPushStore(LocalStore):
    """``derived/human/y.parquet`` reads as a newer file than the manifest says, ``n`` times."""

    def __init__(self, root: Path, n: int) -> None:
        super().__init__(root)
        self.n = n

    def get(self, key: str) -> bytes:
        if key == "derived/human/y.parquet" and self.n > 0:
            self.n -= 1
            return b"y2 (the push has replaced it; the manifest is not up yet)"
        return super().get(key)


def test_pull_verified_retries_during_a_push_then_fails_clearly(tmp_path: Path) -> None:
    _derived(tmp_path)
    store = MidPushStore(tmp_path / "bucket", n=1)
    out = tmp_path / "out"
    assert "y.parquet" in pull_verified(store, "derived/human", out, wait=0)
    assert (out / "y.parquet").read_bytes() == b"y1"
    store.n, out2 = 5, tmp_path / "out2"
    with pytest.raises(ValueError, match=r"does not match MANIFEST\.sha256"):
        pull_verified(store, "derived/human", out2, attempts=2, wait=0)
    assert not (out2 / "MANIFEST.sha256").exists()  # no manifest: the copy is not complete


def test_pull_verified_missing_manifest_or_file(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "bucket")
    with pytest.raises(FileNotFoundError, match=r"MANIFEST\.sha256 is missing"):
        pull_verified(store, "derived/human", tmp_path / "o")
    store.put("derived/human/MANIFEST.sha256", f"{sha256(b'z')}  gone.parquet\n".encode())
    with pytest.raises(FileNotFoundError, match=r"listed in MANIFEST\.sha256 but missing"):
        pull_verified(store, "derived/human", tmp_path / "o", attempts=1)


def test_cli_pull_derived(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _derived(tmp_path)
    main(["data", "pull", "--from", str(tmp_path / "bucket"), "--to", str(tmp_path / "m"),
          "--prefix", "derived/human"])  # fmt: skip
    assert "copied 2 file(s)" in capsys.readouterr().out
    assert (tmp_path / "m" / "derived" / "human" / "y.parquet").read_bytes() == b"y1"


# ---------------------------------------------------------------------- gap 12: restore
def test_restore_orders_conflict_copies_by_number(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "bucket")
    key = sealed_key("production", "2026-12-12")
    store.put(key, gzip_bytes(b"a\n"))
    store.put(f"{key}.conflict-2", gzip_bytes(b"a\nb\n"))
    store.put(f"{key}.conflict-10", gzip_bytes(b"a\nc\nb\n"))
    restore(store, tmp_path / "out")
    assert (tmp_path / "out" / "2026-12-12.jsonl").read_bytes() == b"a\nb\nc\n"


def test_restore_never_leaves_a_half_written_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder(tmp_path)
    store = LocalStore(tmp_path / "bucket")
    _shipper(store, folder).ship_once(force=True)
    out = tmp_path / "out"
    out.mkdir()
    (out / "2026-12-11.jsonl").write_bytes(b"the old copy\n")

    def boom(self: Path, target: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        restore(store, out)
    monkeypatch.undo()
    assert (out / "2026-12-11.jsonl").read_bytes() == b"the old copy\n"
    assert sorted(p.name for p in out.iterdir()) == ["2026-12-11.jsonl"]  # no temp files
    restore(store, out)
    assert (out / "2026-12-11.jsonl").read_bytes() == DAYS["2026-12-11"]


# ---------------------------------------------------------------------- gap 8: the drill
def _drill_store(tmp_path: Path) -> LocalStore:
    store = LocalStore(tmp_path / "bucket")
    _shipper(store, _folder(tmp_path)).ship_once(force=True)
    return store


def test_restore_drill_matches_a_copied_folder(tmp_path: Path) -> None:
    store = _drill_store(tmp_path)
    volume = tmp_path / "volume"
    volume.mkdir()
    for day, data in DAYS.items():
        (volume / f"{day}.jsonl").write_bytes(data)
    (volume / f"{TODAY}.jsonl").write_bytes(DAYS[TODAY] + b'{"since the snapshot":1}\n')
    got = {r.day: r.status for r in restore_drill(store, volume)}
    assert got == {"2026-12-11": "match", "2026-12-12": "match", TODAY: "behind"}


def test_restore_drill_reports_problems_from_a_sha256sum_listing(tmp_path: Path) -> None:
    store = _drill_store(tmp_path)
    listing = tmp_path / "volume.sha256"
    listing.write_text(
        f"{sha256(b'tampered')}  /data/hand_logs/2026-12-11.jsonl\n"  # differs
        f"{sha256(b'x')} */data/hand_logs/2026-12-10.jsonl\n"  # not in the backup
        f"{sha256(DAYS[TODAY])}  /data/hand_logs/{TODAY}.jsonl\n"
        "not a hash line\n"
    )
    assert set(source_hashes(listing)) == {"2026-12-10", "2026-12-11", TODAY}
    results = {r.day: r for r in restore_drill(store, listing)}
    assert {d: r.status for d, r in results.items()} == {
        "2026-12-10": "missing", "2026-12-11": "differs",
        "2026-12-12": "extra", TODAY: "match",
    }  # fmt: skip
    assert [d for d, r in results.items() if not r.ok] == ["2026-12-10", "2026-12-11",
                                                           "2026-12-12"]  # fmt: skip


def test_cli_restore_drill(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _drill_store(tmp_path)
    listing = tmp_path / "volume.sha256"
    listing.write_text("".join(f"{sha256(d)}  /data/hand_logs/{day}.jsonl\n"
                               for day, d in DAYS.items()))  # fmt: skip
    main(["data", "restore-drill", "--from", str(tmp_path / "bucket"), "--against", str(listing)])
    assert "3 of 3 day(s) match" in capsys.readouterr().out
    listing.write_text(f"{sha256(b'no')}  /data/hand_logs/2026-12-11.jsonl\n"
                       f"{sha256(b'no')}  /data/hand_logs/{TODAY}.jsonl\n")  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        main(["data", "restore-drill", "--from", str(tmp_path / "bucket"),
              "--against", str(listing)])  # fmt: skip
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "2026-12-11  differs" in out and "2026-12-12  extra" in out
