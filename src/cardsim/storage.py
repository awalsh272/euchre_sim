"""Object storage for the hand logs: a second copy off the server, and getting it back.

The hosted app writes its hand logs to one Fly volume. :class:`~cardsim.web.log_shipper.LogShipper`
(``play-web --ship-logs``) uploads them to a bucket; ``cardsim data pull`` mirrors the
bucket's ``raw/`` to a laptop, and ``cardsim data restore`` rebuilds a hand-log folder
from either. This module holds the stores and the layout.

Stores
------
:class:`ObjectStore` is the little the shipper needs: ``put``, ``get``, ``head``,
``list``; never ``delete`` (the app's key cannot delete). :class:`LocalStore` keeps
objects as files under a folder (tests, dry runs, the laptop mirror);
:class:`S3Store` talks to an S3 bucket (AWS, or any S3-compatible store) through boto3 (the
``storage`` extra). :func:`open_store` picks one from a URL: ``s3://bucket/prefix``, or
a path.

Every object carries its content's SHA-256 in its metadata (``sha256``), so an upload is
verified by reading it back with ``head``, whatever the store's ETag means.

Layout
------
::

    raw/hand_logs/env=<env>/<yyyy>/<yyyy-mm-dd>.jsonl.gz   a sealed (closed) day, written once
    raw/hand_logs/env=<env>/<yyyy>/<day>.jsonl.gz.conflict-<n>   a sealed day that changed later
    raw/hand_logs_today/env=<env>/<yyyy-mm-dd>.jsonl       today's file so far, overwritten
    raw/_status/env=<env>.json                             the shipper's heartbeat, overwritten

Sealed days are gzip'd with a fixed header (no time or name), so the same file always
gives the same bytes; ``raw_sha256`` in their metadata is the uncompressed file's hash.

Immutability
------------
Sealed days (and their conflict copies) and released dataset versions (``generated/``)
are written with ``put(..., if_none_match=True)``: an S3 conditional write
(``If-None-Match: *``), so the bucket itself refuses to replace an object that exists
(``412``, raised here as :class:`FileExistsError`). The bucket policy
(``scripts/aws_storage.py``) denies the app's and laptop's keys any ``PutObject`` under
``raw/hand_logs/`` and ``generated/`` that is not conditional, so a bug cannot overwrite
one either.

Rebuildable folders (``derived/``) are replaced in place by :func:`sync_folder` with a
manifest written last; :func:`pull_verified` reads them safely during a push by checking
every file against that manifest.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

__all__ = [
    "DrillResult",
    "LocalStore",
    "ObjectInfo",
    "ObjectStore",
    "S3Store",
    "gzip_bytes",
    "open_store",
    "pull",
    "pull_verified",
    "push_folder",
    "restore",
    "restore_drill",
    "sealed_key",
    "sha256",
    "snapshot_key",
    "source_hashes",
    "status_key",
    "sync_folder",
]

SEALED_PREFIX = "raw/hand_logs"
SNAPSHOT_PREFIX = "raw/hand_logs_today"
STATUS_PREFIX = "raw/_status"
_DAY = re.compile(r"(\d{4}-\d{2}-\d{2})\.jsonl")
_CONFLICT = re.compile(r"\.conflict-(\d+)$")


def sha256(data: bytes) -> str:
    """Return the hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def gzip_bytes(data: bytes) -> bytes:
    """Gzip ``data`` deterministically (no time or file name in the header).

    Parameters
    ----------
    data : bytes
        The content.

    Returns
    -------
    bytes
        The same bytes for the same content, every time.
    """
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        gz.write(data)
    return buf.getvalue()


def sealed_key(environment: str, day: str) -> str:
    """Return the key of a sealed day's hand log.

    Parameters
    ----------
    environment : str
        ``production`` or ``development``.
    day : str
        ``YYYY-MM-DD`` (UTC).

    Returns
    -------
    str
        ``raw/hand_logs/env=<env>/<yyyy>/<day>.jsonl.gz``.
    """
    return f"{SEALED_PREFIX}/env={environment}/{day[:4]}/{day}.jsonl.gz"


def snapshot_key(environment: str, day: str) -> str:
    """Return the key of today's hand-log snapshot.

    Parameters
    ----------
    environment : str
        ``production`` or ``development``.
    day : str
        ``YYYY-MM-DD`` (UTC).

    Returns
    -------
    str
        ``raw/hand_logs_today/env=<env>/<day>.jsonl``.
    """
    return f"{SNAPSHOT_PREFIX}/env={environment}/{day}.jsonl"


def status_key(environment: str) -> str:
    """Return the key of the shipper's heartbeat for one environment.

    Parameters
    ----------
    environment : str
        ``production`` or ``development``.

    Returns
    -------
    str
        ``raw/_status/env=<env>.json``.
    """
    return f"{STATUS_PREFIX}/env={environment}.json"


@dataclass(frozen=True)
class ObjectInfo:
    """What a store knows about one object.

    Attributes
    ----------
    key : str
        The object's key.
    size : int
        Bytes.
    meta : dict
        User metadata (``sha256``, and ``raw_sha256`` for sealed days).
    modified : datetime or None
        When it was last written (UTC), if the store says; not compared.
    """

    key: str
    size: int
    meta: dict[str, str]
    modified: datetime | None = field(default=None, compare=False)


class ObjectStore(Protocol):
    """The operations the shipper, pull and restore use (no delete)."""

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, *,
            if_none_match: bool = False) -> None:  # fmt: skip
        """Write an object (replacing one of the same key, unless ``if_none_match``).

        With ``if_none_match`` the write is refused with :class:`FileExistsError` if
        the key exists.
        """
        ...

    def get(self, key: str) -> bytes:
        """Read an object (``KeyError`` if missing)."""
        ...

    def head(self, key: str) -> ObjectInfo | None:
        """Return an object's info, or ``None`` if it does not exist."""
        ...

    def list(self, prefix: str) -> Iterator[ObjectInfo]:
        """Yield every object whose key starts with ``prefix``, in key order."""
        ...


class LocalStore:
    """Objects as files under a folder; metadata in a ``.meta`` sidecar per object.

    Parameters
    ----------
    root : str or Path
        The folder (made on first write).
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def __repr__(self) -> str:
        return f"LocalStore({str(self.root)!r})"

    def _path(self, key: str) -> Path:
        if key.startswith("/") or ".." in key.split("/"):
            raise ValueError(f"bad key {key!r}")
        return self.root / key

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, *,
            if_none_match: bool = False) -> None:  # fmt: skip
        """Write an object (replacing one of the same key, unless ``if_none_match``).

        Parameters
        ----------
        key : str
            The object's key.
        data : bytes
            The content.
        meta : dict, optional
            User metadata (``sha256`` is added).
        if_none_match : bool, default False
            Refuse to replace an existing object, as S3's ``If-None-Match: *`` does.

        Raises
        ------
        FileExistsError
            With ``if_none_match``, if the key exists.
        """
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(data)
        if if_none_match:
            try:
                os.link(tmp, p)  # atomic, and fails if the key exists
            except FileExistsError:
                raise FileExistsError(f"{key} exists (if_none_match)") from None
            finally:
                tmp.unlink(missing_ok=True)
        else:
            tmp.replace(p)
        side = p.with_name(p.name + ".meta")
        meta = {**(meta or {}), "sha256": sha256(data)}
        side.write_text("".join(f"{k}={v}\n" for k, v in sorted(meta.items())))

    def get(self, key: str) -> bytes:
        """Read an object (``KeyError`` if missing)."""
        p = self._path(key)
        if not p.is_file():
            raise KeyError(key)
        return p.read_bytes()

    def head(self, key: str) -> ObjectInfo | None:
        """Return an object's info, or ``None`` if it does not exist."""
        p = self._path(key)
        if not p.is_file():
            return None
        side = p.with_name(p.name + ".meta")
        meta = {}
        if side.is_file():
            meta = dict(line.split("=", 1) for line in side.read_text().splitlines() if "=" in line)
        st = p.stat()
        return ObjectInfo(key, st.st_size, meta, datetime.fromtimestamp(st.st_mtime, UTC))

    def versions(self, prefix: str) -> Iterator[tuple[str, str | None, bool]]:
        """Yield ``(key, version_id, is_latest)`` under ``prefix`` (a folder keeps one)."""
        for info in self.list(prefix):
            yield info.key, None, True

    def get_version(self, key: str, version_id: str | None) -> bytes:
        """Read one version of an object (a folder has only the current one)."""
        return self.get(key)

    def delete(self, key: str, version_id: str | None = None) -> None:
        """Delete an object (admin only: ``cardsim data forget``)."""
        p = self._path(key)
        p.unlink(missing_ok=True)
        p.with_name(p.name + ".meta").unlink(missing_ok=True)

    def list(self, prefix: str) -> Iterator[ObjectInfo]:
        """Yield every object whose key starts with ``prefix``, in key order."""
        if not self.root.is_dir():
            return
        keys = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and not p.name.endswith((".meta", ".part")))  # fmt: skip
        for key in keys:
            if key.startswith(prefix):
                info = self.head(key)
                if info is not None:
                    yield info


class S3Store:
    """An S3 bucket (AWS, or any S3-compatible store), through boto3.

    Credentials and endpoint come from the environment as boto3 reads them
    (``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY``, ``AWS_REGION``; plus
    ``AWS_ENDPOINT_URL_S3`` for a non-AWS store), as ``scripts/aws_storage.py`` sets them.

    Parameters
    ----------
    bucket : str
        Bucket name.
    prefix : str, default ""
        Key prefix inside the bucket (no leading or trailing slash).
    client : optional
        A boto3 S3 client (default: ``boto3.client("s3")``, with short timeouts and
        few retries, so a slow bucket cannot hold the shipper long).
    """

    def __init__(self, bucket: str, prefix: str = "", client: Any = None) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is None:
            import boto3
            from botocore.config import Config

            cfg = Config(connect_timeout=5, read_timeout=30, retries={"max_attempts": 3})
            client = boto3.client("s3", config=cfg)
        self.client = client

    def __repr__(self) -> str:
        return f"S3Store(s3://{self.bucket}/{self.prefix})"

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def _unkey(self, key: str) -> str:
        return key[len(self.prefix) + 1 :] if self.prefix else key

    def put(self, key: str, data: bytes, meta: dict[str, str] | None = None, *,
            if_none_match: bool = False) -> None:  # fmt: skip
        """Write an object (replacing one of the same key, unless ``if_none_match``).

        The body's MD5 is checked by S3.

        Parameters
        ----------
        key : str
            The object's key.
        data : bytes
            The content.
        meta : dict, optional
            User metadata (``sha256`` is added).
        if_none_match : bool, default False
            Send ``If-None-Match: *`` (an S3 conditional write): the bucket refuses to
            replace an existing object. The bucket policy requires it under
            ``raw/hand_logs/`` and ``generated/``.

        Raises
        ------
        FileExistsError
            With ``if_none_match``, if the key exists (``412 PreconditionFailed``) or
            another conditional write to it is in flight (``409``).
        """
        import base64

        from botocore.exceptions import ClientError

        md5 = base64.b64encode(hashlib.md5(data).digest()).decode()
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": self._key(key), "Body": data,
                                  "ContentMD5": md5,
                                  "Metadata": {**(meta or {}), "sha256": sha256(data)}}  # fmt: skip
        if if_none_match:
            kwargs["IfNoneMatch"] = "*"
        try:
            self.client.put_object(**kwargs)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if if_none_match and (code in ("PreconditionFailed", "ConditionalRequestConflict")
                                  or status in (409, 412)):  # fmt: skip
                raise FileExistsError(f"{key} exists (If-None-Match)") from None
            raise

    def get(self, key: str) -> bytes:
        """Read an object (``KeyError`` if missing)."""
        try:
            out = self.client.get_object(Bucket=self.bucket, Key=self._key(key))
        except self.client.exceptions.NoSuchKey:
            raise KeyError(key) from None
        return out["Body"].read()  # type: ignore[no-any-return]

    def head(self, key: str) -> ObjectInfo | None:
        """Return an object's info, or ``None`` if it does not exist."""
        from botocore.exceptions import ClientError

        try:
            out = self.client.head_object(Bucket=self.bucket, Key=self._key(key))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        return ObjectInfo(key, int(out["ContentLength"]), dict(out.get("Metadata", {})),
                          out.get("LastModified"))  # fmt: skip

    def list(self, prefix: str) -> Iterator[ObjectInfo]:
        """Yield every object whose key starts with ``prefix``, in key order.

        ``meta`` is empty here (listing does not return metadata); use :meth:`head`.
        """
        kwargs = {"Bucket": self.bucket, "Prefix": self._key(prefix)}
        while True:
            out = self.client.list_objects_v2(**kwargs)
            for obj in out.get("Contents", []):
                yield ObjectInfo(self._unkey(obj["Key"]), int(obj["Size"]), {},
                                 obj.get("LastModified"))  # fmt: skip
            if not out.get("IsTruncated"):
                return
            kwargs["ContinuationToken"] = out["NextContinuationToken"]

    def versions(self, prefix: str) -> Iterator[tuple[str, str | None, bool]]:
        """Yield ``(key, version_id, is_latest)`` for every version under ``prefix``.

        Delete markers are left out. Needs ``s3:ListBucketVersions``.
        """
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": self._key(prefix)}
        while True:
            out = self.client.list_object_versions(**kwargs)
            for v in out.get("Versions", []):
                yield self._unkey(v["Key"]), v["VersionId"], bool(v["IsLatest"])
            if not out.get("IsTruncated"):
                return
            kwargs["KeyMarker"] = out["NextKeyMarker"]
            kwargs["VersionIdMarker"] = out["NextVersionIdMarker"]

    def get_version(self, key: str, version_id: str | None) -> bytes:
        """Read one version of an object."""
        if version_id is None:
            return self.get(key)
        out = self.client.get_object(Bucket=self.bucket, Key=self._key(key), VersionId=version_id)
        return out["Body"].read()  # type: ignore[no-any-return]

    def delete(self, key: str, version_id: str | None = None) -> None:
        """Delete one version for good (or, without one, add a delete marker).

        Admin only (``cardsim data forget`` under the owner's ``aws login``): neither
        IAM user can delete.
        """
        kwargs = {"Bucket": self.bucket, "Key": self._key(key)}
        if version_id is not None:
            kwargs["VersionId"] = version_id
        self.client.delete_object(**kwargs)


def open_store(url: str | None = None) -> ObjectStore:
    """Open a store from a URL: ``s3://bucket[/prefix]``, ``file://path`` or a path.

    Parameters
    ----------
    url : str, optional
        Where. Default: ``$CARDSIM_STORE``, else ``s3://$BUCKET_NAME``.

    Returns
    -------
    ObjectStore
        The store.

    Raises
    ------
    ValueError
        If no URL is given and neither variable is set.
    """
    url = url or os.environ.get("CARDSIM_STORE") or (
        f"s3://{os.environ['BUCKET_NAME']}" if os.environ.get("BUCKET_NAME") else None)  # fmt: skip
    if not url:
        raise ValueError("no store: pass a URL, or set CARDSIM_STORE or BUCKET_NAME")
    if url.startswith("s3://"):
        bucket, _, prefix = url[5:].partition("/")
        return S3Store(bucket, prefix)
    return LocalStore(url.removeprefix("file://"))


# ---------------------------------------------------------------------- push
def push_folder(
    store: ObjectStore,
    folder: str | Path,
    prefix: str,
    *,
    last: tuple[str, ...] = ("MANIFEST.sha256", "card.json"),
) -> list[str]:
    """Upload a folder's files under ``prefix``, never replacing a different object.

    Files and folders whose names start with ``_`` (work files) are skipped. Objects
    already there with the same SHA-256 are skipped, so an interrupted push resumes.
    The ``last`` files go up after the rest, so a reader that waits for ``card.json``
    sees a complete version.

    Parameters
    ----------
    store : ObjectStore
        Where to.
    folder : str or Path
        The folder.
    prefix : str
        Key prefix, e.g. ``"generated/2h-mix/v1"``.
    last : tuple of str
        File names (relative paths) uploaded last, in this order.

    Returns
    -------
    list of str
        Keys uploaded.

    Raises
    ------
    FileExistsError
        If an object exists with other content (versions are immutable).
    """
    folder = Path(folder)
    rels = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and not any(part.startswith("_")
                                             for part in p.relative_to(folder).parts))  # fmt: skip
    rels = [r for r in rels if r not in last] + [r for r in last if r in rels]
    uploaded = []
    for rel in rels:
        key = f"{prefix.strip('/')}/{rel}"
        data = (folder / rel).read_bytes()
        info = store.head(key)
        if info is None:
            try:
                store.put(key, data, if_none_match=True)
            except FileExistsError:  # written since the head (the bucket said 412)
                info = store.head(key)
            else:
                uploaded.append(key)
                continue
        if info is not None and info.meta.get("sha256") == sha256(data):
            continue
        raise FileExistsError(f"{key} exists with other content; versions are immutable")
    return uploaded


def sync_folder(
    store: ObjectStore,
    folder: str | Path,
    prefix: str,
    *,
    names: Iterable[str] | None = None,
    manifest: str = "MANIFEST.sha256",
) -> tuple[list[str], list[str]]:
    """Mirror a rebuildable folder under ``prefix``: upload what changed, then a manifest.

    For ``derived/``, which is rebuilt from ``raw/``: an object whose content differs is
    replaced (the bucket keeps the old version for 30 days), unchanged ones are skipped.
    The manifest (``"<sha256>  <path>"`` per file, every file of the folder) goes up
    last, so it always lists a complete set. No key can delete, so an object under
    ``prefix`` that the folder no longer has stays; it is left out of the manifest and
    returned, and readers go by the manifest.

    Parameters
    ----------
    store : ObjectStore
        Where to.
    folder : str or Path
        The folder (names starting with ``_`` or ending in ``.tmp`` are skipped).
    prefix : str
        Key prefix, e.g. ``"derived/human"``.
    names : iterable of str, optional
        Only these files (paths relative to ``folder``); default every file.
    manifest : str, default "MANIFEST.sha256"
        Name of the manifest under ``prefix``.

    Returns
    -------
    tuple of list of str
        ``(uploaded, stale)``: keys written (the manifest included) and keys under
        ``prefix`` that are no longer in the folder.
    """
    folder, prefix = Path(folder), prefix.strip("/")
    rels = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and not p.name.endswith(".tmp") and p.name != manifest
                  and not any(part.startswith("_")
                              for part in p.relative_to(folder).parts))  # fmt: skip
    if names is not None:
        wanted = set(names)
        rels = [r for r in rels if r in wanted]
    uploaded, lines = [], []
    for rel in rels:
        key, data = f"{prefix}/{rel}", (folder / rel).read_bytes()
        digest = sha256(data)
        lines.append(f"{digest}  {rel}\n")
        info = store.head(key)
        if info is None or info.meta.get("sha256") != digest:
            store.put(key, data)
            uploaded.append(key)
    key = f"{prefix}/{manifest}"
    body = "".join(lines).encode()
    info = store.head(key)
    if info is None or info.meta.get("sha256") != sha256(body):
        store.put(key, body)
        uploaded.append(key)
    keep = {f"{prefix}/{r}" for r in rels} | {key}
    stale = [o.key for o in store.list(prefix + "/") if o.key not in keep]
    return uploaded, stale


# ---------------------------------------------------------------------- pull and restore
def pull(store: ObjectStore, to: str | Path, prefix: str = "raw/") -> list[str]:
    """Mirror a store's objects under ``prefix`` into a local folder (a :class:`LocalStore`).

    Objects already there with the same SHA-256 are skipped, so repeated pulls are cheap.
    The shipper's heartbeat (``raw/_status/``) is not data and is not mirrored.

    Parameters
    ----------
    store : ObjectStore
        The bucket.
    to : str or Path
        The mirror folder.
    prefix : str, default "raw/"
        What to copy.

    Returns
    -------
    list of str
        Keys copied.
    """
    mirror = LocalStore(to)
    copied = []
    for info in store.list(prefix):
        if info.key.startswith(f"{STATUS_PREFIX}/"):
            continue
        mine = mirror.head(info.key)
        theirs = store.head(info.key)
        if theirs is None:
            continue
        if mine is not None and mine.meta.get("sha256") == theirs.meta.get("sha256"):
            continue
        data = store.get(info.key)
        if theirs.meta.get("sha256") not in (None, sha256(data)):
            raise ValueError(f"{info.key}: downloaded bytes do not match its sha256")
        mirror.put(info.key, data, {k: v for k, v in theirs.meta.items() if k != "sha256"})
        copied.append(info.key)
    return copied


def _manifest(body: bytes) -> dict[str, str]:
    """Parse ``"<sha256>  <path>"`` lines into ``{path: sha256}``."""
    out = {}
    for line in body.decode().splitlines():
        digest, sep, rel = line.partition("  ")
        if sep and rel:
            out[rel] = digest
    return out


def pull_verified(
    store: ObjectStore,
    prefix: str,
    to: str | Path,
    *,
    manifest: str = "MANIFEST.sha256",
    attempts: int = 3,
    wait: float = 5.0,
) -> list[str]:
    """Copy a manifest-listed folder (``derived/...``), checking every file against it.

    :func:`sync_folder` replaces files one by one and writes the manifest last, so a
    reader during a push can see a new file under the old manifest. This reads the
    manifest first, then each file it lists, and checks the file's SHA-256 against the
    manifest. A mismatch means a push is running: the whole copy starts again after
    ``wait`` seconds (with the new manifest), up to ``attempts`` times. Only the files
    the manifest lists are copied, so leftovers ``sync_folder`` could not delete are
    ignored. Files are written to a temporary name and renamed, and the manifest is
    written last, so the local copy is complete whenever its manifest is there.

    Parameters
    ----------
    store : ObjectStore
        The bucket.
    prefix : str
        The folder's key prefix, e.g. ``"derived/human"``.
    to : str or Path
        The local folder (its files mirror the keys under ``prefix``).
    manifest : str, default "MANIFEST.sha256"
        The manifest's name under ``prefix``.
    attempts : int, default 3
        How many times to try.
    wait : float, default 5.0
        Seconds between attempts.

    Returns
    -------
    list of str
        Paths (relative to ``to``) written; files already there with the right hash are
        skipped.

    Raises
    ------
    FileNotFoundError
        If the manifest is missing, or a file it lists is still missing after
        ``attempts`` tries.
    ValueError
        If the files still disagree with the manifest after ``attempts`` tries.
    """
    import time

    prefix, out = prefix.strip("/"), Path(to)
    problem, missing = "", False
    for attempt in range(attempts):
        if attempt:
            time.sleep(wait)
        try:
            body = store.get(f"{prefix}/{manifest}")
        except KeyError:
            raise FileNotFoundError(f"{prefix}/{manifest} is missing; nothing to verify "
                                    "against (was the folder pushed?)") from None  # fmt: skip
        written: list[str] = []
        problem, missing = "", False
        for rel, digest in sorted(_manifest(body).items()):
            path = out / rel
            if path.is_file() and sha256(path.read_bytes()) == digest:
                continue
            try:
                data = store.get(f"{prefix}/{rel}")
            except KeyError:
                problem, missing = f"{prefix}/{rel} is listed in {manifest} but missing", True
                break
            if sha256(data) != digest:
                problem = f"{prefix}/{rel} does not match {manifest} (a push in progress?)"
                break
            _write_atomic(path, data)
            written.append(rel)
        if not problem:
            _write_atomic(out / manifest, body)
            return written
    raise (FileNotFoundError if missing else ValueError)(f"{problem}, after {attempts} attempt(s)")


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file and a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _restore_order(item: tuple[int, str]) -> tuple[int, int, str]:
    """Sealed file, then conflict copies by number (``-2`` before ``-10``), then snapshot."""
    rank, key = item
    m = _CONFLICT.search(key)
    return rank, int(m.group(1)) if m else 0, key


def restore(store: ObjectStore, to: str | Path, *, environment: str = "production",
            day: str | None = None) -> list[Path]:  # fmt: skip
    """Rebuild a hand-log folder (``YYYY-MM-DD.jsonl`` files) from a store.

    Each day is its sealed file, plus any lines that only its conflict copies or a
    snapshot hold (a hand written to a day after it was sealed), deduplicated line by
    line in that order (conflict copies by number); a day never sealed comes from its
    snapshot. A day with only a sealed file comes back byte for byte. Each file is
    written to a temporary name and renamed, so an interrupted restore never leaves a
    half-written day.

    Parameters
    ----------
    store : ObjectStore
        The bucket or a pulled mirror.
    to : str or Path
        The folder to write (``cardsim players`` reads it).
    environment : str, default "production"
        Whose logs.
    day : str, optional
        Only this day (``YYYY-MM-DD``).

    Returns
    -------
    list of Path
        Files written.
    """
    parts: dict[str, list[tuple[int, str]]] = {}
    for prefix, rank in ((f"{SEALED_PREFIX}/env={environment}/", 0),
                         (f"{SNAPSHOT_PREFIX}/env={environment}/", 2)):  # fmt: skip
        for info in store.list(prefix):
            m = _DAY.search(info.key.rsplit("/", 1)[-1])
            if not m or (day and m.group(1) != day):
                continue
            r = 1 if ".conflict-" in info.key else rank
            parts.setdefault(m.group(1), []).append((r, info.key))
    out = Path(to)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for d, keys in sorted(parts.items()):
        seen: set[bytes] = set()
        lines: list[bytes] = []
        for _, key in sorted(keys, key=_restore_order):
            data = store.get(key)
            if key.endswith(".gz") or ".gz.conflict-" in key:
                data = gzip.decompress(data)
            for line in data.splitlines(keepends=True):
                body = line.rstrip(b"\n")
                if body and body not in seen:
                    seen.add(body)
                    lines.append(line if line.endswith(b"\n") else line + b"\n")
        path = out / f"{d}.jsonl"
        _write_atomic(path, b"".join(lines))
        written.append(path)
    return written


@dataclass(frozen=True)
class DrillResult:
    """One day of a restore drill.

    Attributes
    ----------
    day : str
        ``YYYY-MM-DD``.
    status : str
        ``match``; ``behind`` (the newest source day only: the backup has an older copy
        or none yet, as expected within the snapshot interval); ``differs``; ``missing`` (in the
        source, not in the backup); ``extra`` (in the backup, not in the source).
    backup : str or None
        SHA-256 of the restored day.
    source : str or None
        SHA-256 of the source's day.
    """

    day: str
    status: str
    backup: str | None
    source: str | None

    @property
    def ok(self) -> bool:
        """Whether this day passes (``match`` or ``behind``)."""
        return self.status in ("match", "behind")


def source_hashes(source: str | Path) -> dict[str, str]:
    """Read each day's SHA-256 from a hand-log folder or a ``sha256sum`` listing.

    Parameters
    ----------
    source : str or Path
        A folder of ``YYYY-MM-DD.jsonl`` files (e.g. copied from the volume), or a text
        file in ``sha256sum`` format (``"<sha256>  <path>"`` lines, e.g. from
        ``fly ssh console -C "sh -c 'sha256sum /data/hand_logs/*.jsonl'"``).

    Returns
    -------
    dict
        ``{day: sha256}``.
    """
    source = Path(source)
    out = {}
    if source.is_dir():
        for p in sorted(source.glob("????-??-??.jsonl")):
            out[p.stem] = sha256(p.read_bytes())
        return out
    for line in source.read_text().splitlines():
        digest, _, name = line.strip().partition(" ")
        m = _DAY.search(name.strip().lstrip("*").rsplit("/", 1)[-1])
        if m and re.fullmatch(r"[0-9a-f]{64}", digest):
            out[m.group(1)] = digest
    return out


def restore_drill(store: ObjectStore, source: str | Path, *,
                  environment: str = "production") -> list[DrillResult]:  # fmt: skip
    """Restore every day to a temporary folder and compare each with a source of truth.

    Parameters
    ----------
    store : ObjectStore
        The bucket (or a pulled mirror).
    source : str or Path
        What the backup should hold: a hand-log folder or a ``sha256sum`` listing (see
        :func:`source_hashes`), normally of the Fly volume's ``/data/hand_logs``.
    environment : str, default "production"
        Whose logs.

    Returns
    -------
    list of DrillResult
        One per day in either, in day order. The newest source day may be ``behind``
        (its snapshot lags the volume by up to the snapshot interval); every other day
        must ``match``.
    """
    import tempfile

    want = source_hashes(source)
    newest = max(want, default="")
    with tempfile.TemporaryDirectory(prefix="cardsim-restore-drill-") as tmp:
        got = {p.stem: sha256(p.read_bytes())
               for p in restore(store, tmp, environment=environment)}  # fmt: skip
    results = []
    for day in sorted(set(want) | set(got)):
        b, s = got.get(day), want.get(day)
        if b == s:
            status = "match"
        elif day == newest:  # its snapshot may lag the volume, or not exist yet
            status = "behind"
        elif b is None:
            status = "missing"
        elif s is None:
            status = "extra"
        else:
            status = "differs"
        results.append(DrillResult(day, status, b, s))
    return results
