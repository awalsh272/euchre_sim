"""Manage the coach versions in Langfuse: push configs, promote, roll back.

Examples::

    # every coach config not yet in Langfuse becomes a version of the prompt `coach`
    # (the first push labels the bundled default `production`)
    uv run python scripts/coach_registry.py push
    uv run python scripts/coach_registry.py push --candidate 1.1.0

    # what is in Langfuse, with labels
    uv run python scripts/coach_registry.py status

    # move `production` to 1.1.0 if a saved eval run shows no regression against the
    # version now in production (newest run under results/coach_evals holding both,
    # each at its own model and effort; or name the run folders)
    uv run python scripts/coach_registry.py promote 1.1.0
    uv run python scripts/coach_registry.py promote 1.1.0 --run results/coach_evals/RUN

    # move `production` back to the version labelled `previous` (or to one you name)
    uv run python scripts/coach_registry.py rollback
    uv run python scripts/coach_registry.py rollback --to 1.0.0

    # the four-handed coach line has its own prompt, `coach-4h`
    uv run python scripts/coach_registry.py push --line four_handed
    uv run python scripts/coach_registry.py status --line four_handed

Needs ``uv sync --extra trace`` and the ``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY``
and ``LANGFUSE_BASE_URL`` (or ``LANGFUSE_HOST``) environment variables. The hosted app
picks up a label move within a few minutes, without a redeploy.
"""

from __future__ import annotations

import argparse
import sys

from cardsim.assistant.coaches import lines, list_versions, tools_fingerprint
from cardsim.assistant.registry import (
    RegistryError,
    promote,
    push,
    remote_versions,
    rollback,
)
from cardsim.assistant.tracing import langfuse_client


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push", help="push coach configs not yet in Langfuse")
    p.add_argument("versions", nargs="*", help="only these versions (default all)")
    p.add_argument("--candidate", help="label this version `candidate`")
    sub.add_parser("status", help="list the versions in Langfuse and their labels")
    p = sub.add_parser("promote", help="move `production` to VERSION if evals allow")
    p.add_argument("version")
    p.add_argument("--run", nargs="+", help="eval run folder(s) to compare (default: newest)")
    p.add_argument("--runs-dir", default="results/coach_evals")
    p = sub.add_parser("rollback", help="move `production` back")
    p.add_argument("--to", help="coach version (default: the one labelled `previous`)")
    ap.add_argument("--line", default="two_handed", choices=lines(),
                    help="coach line (its own Langfuse prompt); promote and rollback --to "
                    "take it from the version")  # fmt: skip
    a = ap.parse_args()

    try:
        client = langfuse_client()
        if a.cmd == "push":
            out = push(client, a.versions or None, a.candidate, a.line) or ["nothing to push"]
        elif a.cmd == "status":
            tools, bundled = tools_fingerprint(a.line), set(list_versions(a.line))
            out = []
            remote = remote_versions(client, a.line)
            for v, r in sorted(remote.items(), key=lambda x: x[1].prompt_version):
                note = "" if v in bundled else "  (not in this build)"
                if r.config.get("tools_fingerprint") != tools:
                    note += "  (other tools)"
                out.append(f"prompt v{r.prompt_version}: coach {v}  "
                             f"[{', '.join(r.labels)}]  {r.config.get('commit') or ''}{note}")  # fmt: skip
            out = out or ["no coach versions in Langfuse; run `push`"]
        elif a.cmd == "promote":
            out = promote(client, a.version, a.run, a.runs_dir)
        else:
            out = rollback(client, a.to, None if a.to else a.line)
        client.flush()
    except (RegistryError, RuntimeError, ValueError) as exc:
        sys.exit(f"coach_registry {a.cmd}: {exc}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
