"""Write a new coach version config, or lock a released one.

``uv run python scripts/new_coach_version.py VERSION --from OLD [--changelog TEXT]``
copies ``OLD``'s config to ``VERSION`` with the code's current tools fingerprint
(``--set KEY=VALUE`` changes a field), so the prompt can then be edited in the new
file. ``--lock VERSION`` records a finished
config's hash in its line's ``coach_configs/<line>/lock.json`` (do it in the PR that
releases it); from then on the file must not change. The new version goes in the same
line (folder) as ``OLD``; four-handed versions are named ``4h-X.Y.Z``.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import tomllib

from cardsim.assistant.coaches import (
    LATER_FIELDS,
    CoachConfig,
    config_dir,
    file_hash,
    line_of,
    tools_fingerprint,
)


def _toml_str(text: str) -> str:
    """Return ``text`` as a TOML multi-line basic string, wrapped at 86 columns.

    Long lines are split at spaces with a line-ending backslash, which TOML removes
    together with the newline, so the value is unchanged.
    """
    text = text.replace("\\", "\\\\")
    if '"""' in text:
        raise ValueError('a prompt may not contain """')
    out = []
    for line in text.split("\n"):
        parts = textwrap.wrap(line, 86, break_long_words=False, break_on_hyphens=False)
        parts = parts or [""]
        out += [p + " \\" for p in parts[:-1]] + [parts[-1]]
    return '"""\\\n' + "\n".join(out) + '"""'


def render(c: CoachConfig) -> str:
    """Return the TOML text of a config."""
    return (
        f"# Coach version {c.version}. Once listed in lock.json this file must not change:\n"
        f"# make a new version with scripts/new_coach_version.py.\n"
        f"version = {json.dumps(c.version)}\n"
        f"changelog = {json.dumps(c.changelog)}\n"
        f"model = {json.dumps(c.model)}\n"
        f"effort = {json.dumps(c.effort)}\n"
        f"max_steps = {c.max_steps}\n"
        f"tools_fingerprint = {json.dumps(c.tools_fingerprint)}\n"
        + "".join(f"{k} = {json.dumps(getattr(c, k))}\n" for k in LATER_FIELDS if k != "line")
        + f"\nread_only_extra = {_toml_str(c.read_only_extra)}\n\n"
        f"system = {_toml_str(c.system)}\n"
    )


def write(c: CoachConfig) -> None:
    """Write a config, checking that it reads back unchanged."""
    path = config_dir(c.line) / f"{c.version}.toml"
    if path.exists():
        sys.exit(f"{path} exists; versions are never overwritten")
    text = render(c)
    if CoachConfig(**tomllib.loads(text), line=c.line) != c:
        sys.exit("internal error: the config does not read back unchanged")
    path.write_text(text)
    print(f"wrote {path}")


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("version", nargs="?")
    ap.add_argument("--from", dest="base", help="version to copy")
    ap.add_argument("--changelog", default="TODO: what changed")
    ap.add_argument("--lock", action="store_true", help="lock VERSION in lock.json")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="change a field of the copy, e.g. bid_guard=true or effort=medium",
    )
    a = ap.parse_args()
    if not a.version:
        ap.error("give a VERSION")
    if a.lock:
        folder = config_dir(line_of(a.version))
        lock_path = folder / "lock.json"
        locks = json.loads(lock_path.read_text()) if lock_path.exists() else {}
        locks[a.version] = file_hash(folder / f"{a.version}.toml")
        lock_path.write_text(json.dumps(locks, indent=2, sort_keys=True) + "\n")
        print(f"locked {a.version}")
        return
    if not a.base:
        ap.error("give --from OLD_VERSION to copy")
    old = CoachConfig.load(a.base)
    fields = {**old.__dict__, "version": a.version, "changelog": a.changelog,
              "tools_fingerprint": tools_fingerprint(old.line)}  # fmt: skip
    for item in a.set:
        key, _, value = item.partition("=")
        if key not in fields or key in ("version", "tools_fingerprint", "line"):
            ap.error(f"--set: cannot set {key!r}")
        fields[key] = json.loads(value) if key not in ("system", "model", "effort",
                                                        "read_only_extra") else value  # fmt: skip
    write(CoachConfig(**fields))


if __name__ == "__main__":
    main()
