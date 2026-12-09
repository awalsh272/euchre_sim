"""Run the coach eval cases against one or more coach versions, or compare two runs.

Examples::

    # baseline: the default version, 5 runs per case (needs Anthropic credentials)
    uv run python scripts/coach_eval.py --repeats 5

    # two versions side by side on the same cases
    uv run python scripts/coach_eval.py --coach 1.0.0 --coach 1.1.0

    # only some cases, another effort
    uv run python scripts/coach_eval.py --tags review rules --effort medium

    # compare two saved runs (folders under results/coach_evals/), or the two
    # coaches of one run
    uv run python scripts/coach_eval.py --compare RUN_A RUN_B
    uv run python scripts/coach_eval.py --compare RUN

    # score a saved run again after a scorer or expectation fix (no model calls)
    uv run python scripts/coach_eval.py --rescore RUN

    # list coach versions
    uv run python scripts/coach_eval.py --versions

    # the four-handed coach: its own cases (picked when --coach is a 4h version)
    uv run python scripts/coach_eval.py --coach 4h-1.1.0

    # also record the run in Langfuse: the cases sync to the dataset `coach-cases` and
    # each coach becomes an experiment with the scorers' results as scores (needs
    # `uv sync --extra trace` and the LANGFUSE_* variables); or upload a saved run
    uv run python scripts/coach_eval.py --repeats 5 --upload
    uv run python scripts/coach_eval.py --upload-run RUN

Costs money: a few cents per conversation on Haiku at low effort. Results go to
``results/coach_evals/<time>-<coaches>/`` (``turns.jsonl``, ``summary.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cardsim.assistant.coaches import CoachConfig, all_versions, line_of
from cardsim.assistant.evals import (
    CASES_4H,
    DEFAULT_CASES,
    CoachRun,
    compare,
    load_cases,
    rescore,
    run_suite,
)


def _pct(x: float | None) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}%"


def print_summary(summary: dict) -> None:
    """Print each coach's case pass rate, scorer rates and cost."""
    for label, s in summary["coaches"].items():
        cr = s["case_runs"]
        lo, hi = cr["ci"]
        print(f"\n{label}  ({s['model']}, {s['effort']}, fingerprint {s['fingerprint']})")
        print(f"  cases passed {cr['passed']}/{cr['n']} = {_pct(cr['rate'])} "
              f"(95% {_pct(lo)}-{_pct(hi)}), errors {s['errors']}")  # fmt: skip
        print(f"  {s['questions']} questions, ${s['cost_usd']:.3f} "
              f"(${s['cost_per_question_usd']} each), latency mean {s['latency_mean_s']} s, "
              f"p95 {s['latency_p95_s']} s")  # fmt: skip
        for name, r in s["scorers"].items():
            kind = "gate" if r["gate"] else "monitor"
            print(f"  {name:32s} {kind:8s} {r['passed']:4d}/{r['n']:<4d} {_pct(r['rate'])}")
        bad = {k: v for k, v in s["cases"].items() if v["passed"] < v["n"]}
        for k, v in bad.items():
            print(f"  case {k}: {v['passed']}/{v['n']}")


def print_compare(a_label: str, a: dict, b_label: str, b: dict) -> int:
    """Print a comparison; return the number of regressions."""
    res = compare(a, b)
    print(f"\n{a_label}  ->  {b_label}")
    for r in res["rows"]:
        if r["diff"] is None:
            print(f"  {r['name']:48s} {_pct(r['a'])} -> {_pct(r['b'])}   n/a")
            continue
        flag = {"worse": "  WORSE", "better": "  better"}.get(r["verdict"], "")
        print(f"  {r['name']:48s} {_pct(r['a'])} -> {_pct(r['b'])}  "
              f"{100 * r['diff']:+5.1f} ± {100 * r['se']:4.1f}{flag}")  # fmt: skip
    print(f"\nregressions: {res['regressions'] or 'none'}")
    return len(res["regressions"])


def _load(folder: str) -> dict:
    """Read a run's summary, the rescored one if there is one."""
    f = Path(folder)
    best = f / "summary.rescored.json"
    return json.loads((best if best.exists() else f / "summary.json").read_text())


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--coach", action="append", help="coach version (repeat to compare)")
    ap.add_argument("--model", help="override the version's model")
    ap.add_argument("--effort", help="override the version's effort")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--tags", nargs="*", default=[], help="only cases with these tags or ids")
    ap.add_argument("--cases", default=None,
                    help=f"case file (default {DEFAULT_CASES}, or {CASES_4H} for a 4h coach)")  # fmt: skip
    ap.add_argument("--samples", type=int, default=60, help="worlds per analysis")
    ap.add_argument("--jobs", type=int, default=4, help="conversations at once")
    ap.add_argument("--out", default="results/coach_evals")
    ap.add_argument("--compare", nargs="+", metavar="RUN", help="compare saved runs")
    ap.add_argument("--versions", action="store_true", help="list coach versions")
    ap.add_argument("--rescore", metavar="RUN", help="score a saved run again (no model calls)")
    ap.add_argument(
        "--upload",
        action="store_true",
        help="record the run in Langfuse (dataset coach-cases + experiments)",
    )
    ap.add_argument("--upload-run", metavar="RUN", help="record a saved run in Langfuse")
    a = ap.parse_args()
    if a.cases is None:
        four = a.coach and line_of(a.coach[0]) == "four_handed"
        a.cases = str(CASES_4H if four else DEFAULT_CASES)

    if a.upload_run:
        upload(a.upload_run, a.cases, a.jobs)
        return
    if a.upload and Path(a.cases).name != DEFAULT_CASES.name:
        sys.exit("--upload records only the two-handed cases (dataset coach-cases) so far")
    client = _client() if a.upload else None  # fail before spending money

    if a.versions:
        for v in all_versions():
            c = CoachConfig.load(v)
            ok = "" if c.tools_match() else "  (tools changed: cannot run)"
            print(f"{v:9s} {c.model} / {c.effort}  {c.changelog}{ok}")
        return

    if a.rescore:
        summary = rescore(a.rescore, a.cases)
        print_summary(summary)
        if summary["skipped"]:
            print(f"\nskipped (case gone or changed): {summary['skipped']}")
        print(f"\nwritten to {Path(a.rescore) / 'summary.rescored.json'}")
        return

    if a.compare:
        sums = [_load(f)["coaches"] for f in a.compare]
        if len(sums) == 1:
            pairs = list(sums[0].items())
            if len(pairs) != 2:
                sys.exit("one run compares only if it has exactly two coaches")
        elif len(sums) == 2:
            if len(sums[0]) != 1 or len(sums[1]) != 1:
                sys.exit("give runs of one coach each, or one run of two coaches")
            pairs = [next(iter(s.items())) for s in sums]
        else:
            sys.exit("--compare takes one or two run folders")
        (la, sa), (lb, sb) = pairs
        sys.exit(1 if print_compare(la, sa, lb, sb) else 0)

    cases = load_cases(a.cases, a.tags)
    if not cases:
        sys.exit("no cases match")
    line = "four_handed" if cases[0].variant == "four_handed" else "two_handed"
    runs = [CoachRun(CoachConfig.load(v, None if v else line), a.model, a.effort)
            for v in (a.coach or [None])]  # fmt: skip
    if any(r.coach.line != line for r in runs):
        sys.exit(f"the cases are {cases[0].variant}; give coaches of that line")
    n = len(cases) * a.repeats * len(runs)
    print(f"{n} conversations: {len(cases)} cases x {a.repeats} repeats x {len(runs)} coaches")
    folder, summary = run_suite(cases, runs, repeats=a.repeats, out_dir=a.out,
                                samples=a.samples, jobs=a.jobs, progress=print)  # fmt: skip
    print_summary(summary)
    if len(runs) == 2:
        (la, sa), (lb, sb) = summary["coaches"].items()
        print_compare(la, sa, lb, sb)
    print(f"\nwritten to {folder}")
    if client is not None:
        upload(folder, a.cases, a.jobs, client)


def _client():
    from cardsim.assistant.tracing import langfuse_client

    try:
        return langfuse_client()
    except RuntimeError as exc:
        sys.exit(f"--upload: {exc}")


def upload(folder, cases: str, jobs: int, client=None) -> None:
    """Record a saved run in Langfuse and print what was done."""
    from cardsim.assistant.langfuse_evals import upload_run

    client = client or _client()
    for line in upload_run(client, folder, cases, jobs=jobs):
        print(line)


if __name__ == "__main__":
    main()
