"""Set up the AWS side of the hand-log backups: one S3 bucket and two scoped IAM users.

Run once by the owner, signed in with ``aws login`` (short-lived credentials; no admin
access key is ever stored). It is idempotent: running it again changes only what
differs. It creates or updates

- the bucket (us-east-1, next to Fly's ``iad``): private (public access blocked),
  TLS only, write-once under ``raw/hand_logs/`` and ``generated/`` for the two keys (a
  ``PutObject`` there must carry ``If-None-Match: *``), SSE-S3 encryption, versioning on
  (an overwrite keeps the old version), and a
  lifecycle (today's snapshots expire after 30 days, their old versions after 7, old
  versions under ``derived/`` after 30; unfinished multipart uploads after 7);
- ``cardsim-shipper``, the app's user: list the bucket, read and write ``raw/`` only, no
  delete. Its key goes to the Fly app's secrets (``--fly-app``);
- ``cardsim-laptop``, the owner's laptop: read everything (old versions too), write
  ``derived/``, ``generated/`` and the ``env=development`` hand logs under ``raw/``
  (``cardsim data ship-dev``; never ``env=production``) and their heartbeat, no
  delete. Its key goes in a gitignored ``.env`` (``--env-file``);
- ``cardsim-monitor``, the GitHub Action that checks the shipper's heartbeat
  (``cardsim data status``, ``.github/workflows/backup-alert.yml``): list ``raw/`` and
  read ``raw/_status/`` only; it cannot read a hand log or write anything. Its key goes
  to the repository's Actions secrets (``--github-repo``, through ``gh``).

Deletes (``cardsim data forget``, later) run under the owner's ``aws login`` session, so
no stored key can delete anything. A key is created only for a user that has none, and is
written straight to its destination; secrets are never printed. ``--rotate`` replaces a
user's key. ``--check`` then proves each new key can do what it should and nothing more.

Usage::

    aws login
    uv run --extra storage --with "botocore[crt]" python scripts/aws_storage.py --bucket NAME \
        [--fly-app cardsim-euchre] [--env-file ../../.env] [--github-repo OWNER/REPO] \
        [--check] [--rotate] [--dry-run]

Do not source ``.env`` first: its laptop key would win over the ``aws login`` session.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REGION = "us-east-1"
SHIPPER = "cardsim-shipper"
LAPTOP = "cardsim-laptop"
MONITOR = "cardsim-monitor"
IAM_PATH = "/cardsim/"
TAGS = [{"Key": "project", "Value": "cardsim"}]
ENV_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "BUCKET_NAME")


# ---------------------------------------------------------------------------- policies
IMMUTABLE_PREFIXES = ("raw/hand_logs/", "generated/")
"""tuple: Prefixes whose objects are written once: sealed days (and their conflict
copies) and released dataset versions. ``raw/hand_logs_today/`` (overwritten snapshots)
and ``derived/`` (rebuilt) are not among them."""


def bucket_policy(bucket: str) -> dict[str, Any]:
    """Refuse any request not over TLS, and any overwrite of an immutable object.

    ``WriteOnceOnly`` denies the two stored keys (IAM users under ``/cardsim/``) any
    ``PutObject`` under :data:`IMMUTABLE_PREFIXES` that is not an S3 conditional write
    (``If-None-Match: *``, so it can only create a key, never replace one). The owner's
    ``aws login`` session is not a ``/cardsim/`` user, so ``cardsim data forget`` can
    still replace a sealed day with its redacted copy.
    """
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "TLSOnly",
                "Effect": "Deny",
                "Principal": "*",
                "Action": "s3:*",
                "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"],
                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
            },
            {
                "Sid": "WriteOnceOnly",
                "Effect": "Deny",
                "Principal": "*",
                "Action": "s3:PutObject",
                "Resource": [f"arn:aws:s3:::{bucket}/{p}*" for p in IMMUTABLE_PREFIXES],
                "Condition": {
                    "Null": {"s3:if-none-match": "true"},
                    "ArnLike": {"aws:PrincipalArn": f"arn:aws:iam::*:user{IAM_PATH}*"},
                },
            },
        ],
    }


def shipper_policy(bucket: str) -> dict[str, Any]:
    """The app: list (so a missing key reads as 404), read and write ``raw/``; no delete."""
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "List",
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": f"arn:aws:s3:::{bucket}",
            },
            {
                "Sid": "RawReadWrite",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:PutObject"],
                "Resource": f"arn:aws:s3:::{bucket}/raw/*",
            },
        ],
    }


DEV_LOG_PREFIXES = ("raw/hand_logs", "raw/hand_logs_today")
"""tuple: The raw/ prefixes whose ``env=development/`` the laptop may write."""


def laptop_policy(bucket: str) -> dict[str, Any]:
    """The laptop: read everything, write ``derived/``, ``generated/`` and dev logs; no delete.

    The dev logs are ``raw/hand_logs/env=development/`` and
    ``raw/hand_logs_today/env=development/`` (``cardsim data ship-dev``); the rest of
    ``raw/``, production included, stays the app's alone.
    """
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "List",
                "Effect": "Allow",
                "Action": ["s3:ListBucket", "s3:ListBucketVersions"],
                "Resource": f"arn:aws:s3:::{bucket}",
            },
            {
                "Sid": "ReadAll",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:GetObjectVersion"],
                "Resource": f"arn:aws:s3:::{bucket}/*",
            },
            {
                "Sid": "WriteDerived",
                "Effect": "Allow",
                "Action": "s3:PutObject",
                "Resource": [
                    f"arn:aws:s3:::{bucket}/derived/*",
                    f"arn:aws:s3:::{bucket}/generated/*",
                ],
            },
            {
                "Sid": "WriteDevelopmentLogs",
                "Effect": "Allow",
                "Action": "s3:PutObject",
                "Resource": [
                    f"arn:aws:s3:::{bucket}/{p}/env=development/*" for p in DEV_LOG_PREFIXES
                ]
                + [f"arn:aws:s3:::{bucket}/raw/_status/env=development.json"],
            },
        ],
    }


def monitor_policy(bucket: str) -> dict[str, Any]:
    """The backup alert (a GitHub Action): list ``raw/``, read ``raw/_status/``; nothing else.

    Listing shows key names, sizes and times (no names of players are in keys); the
    hand logs themselves stay unreadable.
    """
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "ListRaw",
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": f"arn:aws:s3:::{bucket}",
                "Condition": {"StringLike": {"s3:prefix": ["raw/*"]}},
            },
            {
                "Sid": "ReadStatus",
                "Effect": "Allow",
                "Action": "s3:GetObject",
                "Resource": f"arn:aws:s3:::{bucket}/raw/_status/*",
            },
        ],
    }


LIFECYCLE = {
    "Rules": [
        {
            "ID": "today-snapshots",
            "Status": "Enabled",
            "Filter": {"Prefix": "raw/hand_logs_today/"},
            "Expiration": {"Days": 30},
            "NoncurrentVersionExpiration": {"NoncurrentDays": 7},
        },
        {
            "ID": "heartbeat-old-versions",
            "Status": "Enabled",
            "Filter": {"Prefix": "raw/_status/"},
            "NoncurrentVersionExpiration": {"NoncurrentDays": 7},
        },
        {
            "ID": "derived-old-versions",
            "Status": "Enabled",
            "Filter": {"Prefix": "derived/"},
            "NoncurrentVersionExpiration": {"NoncurrentDays": 30},
        },
        {
            "ID": "abort-multipart",
            "Status": "Enabled",
            "Filter": {"Prefix": ""},
            "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7},
        },
    ]
}


# ---------------------------------------------------------------------------- the bucket
def ensure_bucket(s3: Any, bucket: str) -> None:
    """Create the bucket if needed, then apply every setting (idempotent)."""
    from botocore.exceptions import ClientError

    try:
        s3.head_bucket(Bucket=bucket)
        print(f"bucket {bucket}: exists (yours)")
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "403":
            sys.exit(f"bucket name {bucket!r} is taken by another account; pick another")
        if exc.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
        try:
            s3.create_bucket(Bucket=bucket)  # us-east-1 takes no LocationConstraint
        except ClientError as exc2:
            if exc2.response["Error"]["Code"] == "BucketAlreadyExists":
                sys.exit(f"bucket name {bucket!r} is taken by another account; pick another")
            raise
        print(f"bucket {bucket}: created")
    s3.get_waiter("bucket_exists").wait(Bucket=bucket)
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_ownership_controls(
        Bucket=bucket, OwnershipControls={"Rules": [{"ObjectOwnership": "BucketOwnerEnforced"}]}
    )
    s3.put_bucket_encryption(
        Bucket=bucket,
        ServerSideEncryptionConfiguration={
            "Rules": [
                {
                    "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"},
                    "BucketKeyEnabled": True,
                }
            ]
        },
    )
    s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
    s3.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration=LIFECYCLE)
    s3.put_bucket_policy(Bucket=bucket, Policy=json.dumps(bucket_policy(bucket)))
    s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": TAGS})
    print(
        f"bucket {bucket}: private, TLS only, write-once where immutable, encrypted, "
        "versioned, lifecycle set"
    )


# ---------------------------------------------------------------------------- users, keys
def ensure_user(iam: Any, user: str, policy: dict[str, Any]) -> None:
    """Create the IAM user if needed and set its one inline policy."""
    try:
        iam.create_user(UserName=user, Path=IAM_PATH, Tags=TAGS)
        print(f"user {user}: created")
    except iam.exceptions.EntityAlreadyExistsException:
        print(f"user {user}: exists")
    iam.put_user_policy(UserName=user, PolicyName="cardsim-bucket",
                        PolicyDocument=json.dumps(policy))  # fmt: skip
    print(f"user {user}: policy set")


def new_key(iam: Any, user: str, rotate: bool) -> tuple[dict[str, str] | None, list[str]]:
    """Create an access key for ``user`` unless it has one (or ``rotate``).

    Returns
    -------
    key : dict or None
        ``{"id", "secret"}`` of the new key, or ``None`` if none was made.
    old : list of str
        Ids of the user's earlier keys, to delete once the new one is in place.
    """
    old = [k["AccessKeyId"] for k in iam.list_access_keys(UserName=user)["AccessKeyMetadata"]]
    if old and not rotate:
        print(f"user {user}: already has a key (pass --rotate to replace it)")
        return None, []
    if len(old) >= 2:
        sys.exit(f"user {user} has two keys; delete one in the IAM console first")
    out = iam.create_access_key(UserName=user)["AccessKey"]
    print(f"user {user}: new access key {out['AccessKeyId'][:8]}...")
    return {"id": out["AccessKeyId"], "secret": out["SecretAccessKey"]}, old


def env_lines(key: dict[str, str], bucket: str) -> dict[str, str]:
    """The variables ``cardsim.storage`` reads, for one key."""
    return {"AWS_ACCESS_KEY_ID": key["id"], "AWS_SECRET_ACCESS_KEY": key["secret"],
            "AWS_REGION": REGION, "BUCKET_NAME": bucket}  # fmt: skip


def write_env_file(path: Path, values: dict[str, str]) -> None:
    """Set ``values`` in a dotenv file, keeping its other lines; mode 600.

    A Tigris endpoint left from an earlier setup (``AWS_ENDPOINT_URL_S3``) is removed.
    """
    drop = (*values, "AWS_ENDPOINT_URL_S3")
    keep = []
    if path.exists():
        for line in path.read_text().splitlines():
            name = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
            if not (name and name.group(1) in drop):
                keep.append(line)
    keep += [f"{k}={v}" for k, v in values.items()]
    path.touch(mode=0o600, exist_ok=True)
    os.chmod(path, 0o600)
    path.write_text("\n".join(keep) + "\n")
    print(f"{path}: {', '.join(values)} set")


def set_fly_secrets(app: str, values: dict[str, str]) -> None:
    """Stage the app's secrets (they apply at the next deploy, so nothing restarts now)."""
    body = "".join(f"{k}={v}\n" for k, v in values.items())
    run = subprocess.run(["fly", "secrets", "import", "--stage", "-a", app], input=body,
                         text=True, capture_output=True, check=False)  # fmt: skip
    if run.returncode:
        raise RuntimeError(f"fly secrets import failed: {run.stderr.strip()[-300:]}")
    print(f"fly app {app}: {', '.join(values)} staged (live at the next deploy)")


MONITOR_SECRETS = ("CARDSIM_MONITOR_AWS_ACCESS_KEY_ID", "CARDSIM_MONITOR_AWS_SECRET_ACCESS_KEY")
"""tuple: The Actions secrets the backup alert reads (key id, secret)."""


def set_github_secrets(repo: str, values: dict[str, str]) -> None:
    """Store the monitor key as the repository's Actions secrets, and the bucket as a variable.

    The values go to ``gh`` on stdin, never on its command line.
    """
    secrets = {MONITOR_SECRETS[0]: values["AWS_ACCESS_KEY_ID"],
               MONITOR_SECRETS[1]: values["AWS_SECRET_ACCESS_KEY"]}  # fmt: skip
    for name, value in secrets.items():
        run = subprocess.run(["gh", "secret", "set", name, "--repo", repo], input=value,
                             text=True, capture_output=True, check=False)  # fmt: skip
        if run.returncode:
            raise RuntimeError(f"gh secret set {name} failed: {run.stderr.strip()[-300:]}")
    run = subprocess.run(["gh", "variable", "set", "CARDSIM_BUCKET", "--repo", repo,
                          "--body", values["BUCKET_NAME"]],
                         text=True, capture_output=True, check=False)  # fmt: skip
    if run.returncode:
        raise RuntimeError(f"gh variable set CARDSIM_BUCKET failed: {run.stderr.strip()[-300:]}")
    print(f"github {repo}: {', '.join(secrets)} and the variable CARDSIM_BUCKET set")


# ---------------------------------------------------------------------------- the check
def _allowed(call: Any) -> bool:
    from botocore.exceptions import ClientError

    try:
        call()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("AccessDenied", "403"):
            return False
        raise
    return True


def _wait_for_key(client: Any, bucket: str) -> None:
    """A new IAM key is unknown to S3 for a few seconds; wait until it is accepted."""
    from botocore.exceptions import ClientError

    for _ in range(30):
        try:
            client.list_objects_v2(Bucket=bucket, Prefix="raw/", MaxKeys=1)
            return
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in (
                "InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied"):  # fmt: skip
                raise
        time.sleep(2)
    raise RuntimeError("the new key was not accepted after 60 s")


def check(admin_s3: Any, bucket: str, keys: dict[str, dict[str, str]]) -> bool:
    """Prove each new key can do what it should and nothing more; clean up after."""
    import boto3

    from cardsim.storage import S3Store

    probe = f"raw/_setup_check/{int(time.time())}.txt"
    dev = f"raw/hand_logs_today/env=development/_setup_check-{int(time.time())}.txt"
    prod = f"raw/hand_logs_today/env=production/_setup_check-{int(time.time())}.txt"
    derived = f"derived/_setup_check/{int(time.time())}.txt"
    status = f"raw/_status/_setup_check-{int(time.time())}.json"
    sealed = f"raw/hand_logs/_setup_check/{int(time.time())}.txt"
    released = f"generated/_setup_check/{int(time.time())}.txt"
    admin_s3.put_object(Bucket=bucket, Key=derived, Body=b"probe")
    admin_s3.put_object(Bucket=bucket, Key=status, Body=b"{}")
    ok = True
    expect = {
        SHIPPER: [
            ("put raw/", True, lambda c: c.put_object(Bucket=bucket, Key=probe, Body=b"probe")),
            ("read raw/", True, lambda c: c.get_object(Bucket=bucket, Key=probe)),
            (
                "head a missing raw/ key (404, not 403)",
                True,
                lambda c: S3Store(bucket, client=c).head("raw/_setup_check/missing"),
            ),
            ("read derived/", False, lambda c: c.get_object(Bucket=bucket, Key=derived)),
            ("put derived/", False, lambda c: c.put_object(Bucket=bucket, Key=derived, Body=b"x")),
            ("delete raw/", False, lambda c: c.delete_object(Bucket=bucket, Key=probe)),
            (
                "create a sealed key (If-None-Match)",
                True,
                lambda c: c.put_object(Bucket=bucket, Key=sealed, Body=b"s", IfNoneMatch="*"),
            ),
            (
                "overwrite a sealed key (no If-None-Match)",
                False,
                lambda c: c.put_object(Bucket=bucket, Key=sealed, Body=b"t"),
            ),
        ],
        LAPTOP: [
            ("list", True, lambda c: c.list_objects_v2(Bucket=bucket, Prefix="raw/")),
            ("read derived/", True, lambda c: c.get_object(Bucket=bucket, Key=derived)),
            ("put derived/", True, lambda c: c.put_object(Bucket=bucket, Key=derived, Body=b"y")),
            ("put raw/", False, lambda c: c.put_object(Bucket=bucket, Key=probe, Body=b"z")),
            (
                "put raw/ env=development",
                True,
                lambda c: c.put_object(Bucket=bucket, Key=dev, Body=b"d"),
            ),
            (
                "put raw/ env=production",
                False,
                lambda c: c.put_object(Bucket=bucket, Key=prod, Body=b"p"),
            ),
            ("delete derived/", False, lambda c: c.delete_object(Bucket=bucket, Key=derived)),
            (
                "create in generated/ (If-None-Match)",
                True,
                lambda c: c.put_object(Bucket=bucket, Key=released, Body=b"g", IfNoneMatch="*"),
            ),
            (
                "overwrite in generated/ (no If-None-Match)",
                False,
                lambda c: c.put_object(Bucket=bucket, Key=released, Body=b"h"),
            ),
        ],
        MONITOR: [
            ("list raw/", True, lambda c: c.list_objects_v2(Bucket=bucket, Prefix="raw/")),
            ("read raw/_status/", True, lambda c: c.get_object(Bucket=bucket, Key=status)),
            ("list derived/", False, lambda c: c.list_objects_v2(Bucket=bucket, Prefix="derived/")),
            ("read derived/", False, lambda c: c.get_object(Bucket=bucket, Key=derived)),
            (
                "put raw/_status/",
                False,
                lambda c: c.put_object(Bucket=bucket, Key=status, Body=b"x"),
            ),
            ("delete raw/_status/", False, lambda c: c.delete_object(Bucket=bucket, Key=status)),
        ],
    }
    for user, key in keys.items():
        client = boto3.client("s3", region_name=REGION, aws_access_key_id=key["id"],
                              aws_secret_access_key=key["secret"])  # fmt: skip
        _wait_for_key(client, bucket)
        for what, want, call in expect[user]:
            got = _allowed(lambda call=call, c=client: call(c))
            mark = "ok " if got == want else "BAD"
            ok &= got == want
            print(f"  [{mark}] {user}: {what}: {'allowed' if got else 'denied'}")
    for prefix in (
        "raw/_setup_check/",
        "raw/_status/_setup_check",
        "raw/hand_logs/_setup_check/",
        "generated/_setup_check/",
        "derived/_setup_check/",
        dev.rsplit("-", 1)[0],
        prod.rsplit("-", 1)[0],
    ):  # every version
        vs = admin_s3.list_object_versions(Bucket=bucket, Prefix=prefix)
        for v in vs.get("Versions", []) + vs.get("DeleteMarkers", []):
            admin_s3.delete_object(Bucket=bucket, Key=v["Key"], VersionId=v["VersionId"])
    return ok


# ---------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bucket", required=True, help="bucket name (globally unique)")
    ap.add_argument("--fly-app", help="stage the shipper key as this Fly app's secrets")
    ap.add_argument("--env-file", type=Path, help="write the laptop key to this .env")
    ap.add_argument("--github-repo",
                    help="store the monitor key as this repository's Actions secrets (gh)")  # fmt: skip
    ap.add_argument("--rotate", action="store_true", help="replace existing keys")
    ap.add_argument("--check", action="store_true", help="test the new keys' permissions")
    ap.add_argument("--dry-run", action="store_true", help="print the policies; change nothing")
    args = ap.parse_args(argv)

    if args.dry_run:
        for name, doc in (
            ("bucket", bucket_policy(args.bucket)),
            (SHIPPER, shipper_policy(args.bucket)),
            (LAPTOP, laptop_policy(args.bucket)),
            (MONITOR, monitor_policy(args.bucket)),
            ("lifecycle", LIFECYCLE),
        ):
            print(f"# {name}\n{json.dumps(doc, indent=2)}")
        return 0
    if os.environ.get("AWS_ACCESS_KEY_ID"):
        sys.exit(
            "AWS_ACCESS_KEY_ID is set (a sourced .env?); run in a clean shell after `aws login`"
        )

    import boto3

    session = boto3.Session(region_name=REGION)
    who = session.client("sts").get_caller_identity()["Arn"]
    print(f"signed in as {who.split(':')[-1]}")
    s3, iam = session.client("s3"), session.client("iam")

    ensure_bucket(s3, args.bucket)
    ensure_user(iam, SHIPPER, shipper_policy(args.bucket))
    ensure_user(iam, LAPTOP, laptop_policy(args.bucket))
    ensure_user(iam, MONITOR, monitor_policy(args.bucket))

    made: dict[str, dict[str, str]] = {}
    plans = (
        (SHIPPER, args.fly_app, lambda v: set_fly_secrets(args.fly_app, v)),
        (LAPTOP, args.env_file, lambda v: write_env_file(args.env_file, v)),
        (MONITOR, args.github_repo, lambda v: set_github_secrets(args.github_repo, v)),
    )
    for user, dest, deliver in plans:
        if not dest:
            continue
        key, old = new_key(iam, user, args.rotate)
        if key is None:
            continue
        try:
            deliver(env_lines(key, args.bucket))
        except Exception:
            iam.delete_access_key(UserName=user, AccessKeyId=key["id"])  # never strand a key
            raise
        for kid in old:
            iam.delete_access_key(UserName=user, AccessKeyId=kid)
            print(f"user {user}: old key {kid[:8]}... deleted")
        made[user] = key

    if args.check and made:
        print("checking the new keys:")
        if not check(s3, args.bucket, made):
            print("a permission is not as intended; see BAD above")
            return 1
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
