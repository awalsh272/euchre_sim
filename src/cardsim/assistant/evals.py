"""Offline evaluation of coach versions on scripted cases.

Cases live in ``evals/coach/cases.toml`` (format described at its top). Each case is a
conversation: a starting position, player messages and what must be true after each.
:func:`run_case` plays one case against a coach and scores every turn with
:mod:`cardsim.assistant.scorers`; :func:`run_suite` runs every case several times for
one or more coach versions (the model is not deterministic, so a slip that happens one
time in thirty needs repeats to show), writes every turn to ``turns.jsonl`` and a
``summary.json`` with pass rates and Wilson 95% intervals; :func:`rescore` scores a
saved run again without calling the model; :func:`compare` sets two runs side by
side and flags regressions.

A case passes when every gate score of every turn passes (see
:class:`~cardsim.assistant.scorers.Score`); monitor scores are rated but do not fail a
case. ``scripts/coach_eval.py`` is the command line.
"""

from __future__ import annotations

import json
import math
import time
import tomllib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardsim.assistant.agent import Assistant
from cardsim.assistant.backends import Backend, make_backend
from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.scorers import Score, ToolRecord, Turn, check_expect, score_turn
from cardsim.variants import get_variant

__all__ = [
    "CASES_4H",
    "DEFAULT_CASES",
    "Case",
    "CaseRun",
    "CoachRun",
    "backend_for",
    "compare",
    "load_cases",
    "rescore",
    "run_case",
    "run_suite",
    "saved_runs",
    "wilson",
]

DEFAULT_CASES = Path("evals/coach/cases.toml")
CASES_4H = Path("evals/coach/cases_4h.toml")
"""Path: the four-handed coach's cases (``variant = "four_handed"``)."""
"""Path: the case file, relative to the repository root."""


@dataclass
class Case:
    """One scripted conversation.

    Parameters
    ----------
    id : str
        Unique name.
    turns : list of dict
        ``{"user": message, "expect": {...}}`` in order, preludes included.
    tags : list of str
        For selecting cases.
    read_only : bool
        Run the coach read-only (the web game).
    table : dict or None
        The variant tracker's ``new`` arguments for a starting hand, if any.
    actions : list of list
        Tracker calls applied to the starting hand, e.g. ``["bid", "diamonds"]``.
    variant : str
        The variant the case plays (``variant`` at the top of the case file; default
        ``"two_handed"``): its tracker builds ``table`` and its coach session runs.
    """

    id: str
    turns: list[dict[str, Any]]
    tags: list[str] = field(default_factory=list)
    read_only: bool = False
    table: dict[str, Any] | None = None
    actions: list[list[Any]] = field(default_factory=list)
    variant: str = "two_handed"


def load_cases(path: str | Path = DEFAULT_CASES, tags: Iterable[str] = ()) -> list[Case]:
    """Read the case file, expanding preludes and ``{name}`` texts.

    Parameters
    ----------
    path : str or Path
        The TOML case file.
    tags : iterable of str
        Keep only cases with at least one of these tags (or ids); empty keeps all.

    Returns
    -------
    list of Case
        The cases, in file order.

    Raises
    ------
    ValueError
        On a duplicate id or an unknown prelude.
    """
    data = tomllib.loads(Path(path).read_text())
    variant = data.get("variant", "two_handed")
    get_variant(variant)  # an unknown variant fails here
    text = data.get("text", {})
    preludes = {p["id"]: p.get("turn", []) for p in data.get("prelude", [])}
    want = set(tags)
    cases, seen = [], set()
    for c in data.get("case", []):
        if c["id"] in seen:
            raise ValueError(f"duplicate case id {c['id']!r}")
        seen.add(c["id"])
        if want and not (want & {c["id"], *c.get("tags", [])}):
            continue
        pre = c.get("prelude")
        if pre is not None and pre not in preludes:
            raise ValueError(f"case {c['id']!r}: unknown prelude {pre!r}")
        turns = [
            {"user": t["user"].format_map(text), "expect": t.get("expect", {})}
            for t in [*preludes.get(pre, []), *c.get("turn", [])]
        ]
        cases.append(Case(c["id"], turns, c.get("tags", []), c.get("read_only", False),
                          c.get("table"), c.get("actions", []), variant))  # fmt: skip
    return cases


def backend_for(coach: CoachConfig, model: str | None = None, effort: str | None = None):
    """Build the Anthropic backend a coach version is meant to run on.

    Parameters
    ----------
    coach : CoachConfig
        The version.
    model, effort : str, optional
        Overrides of the version's own model and effort.

    Returns
    -------
    Backend
        A fresh backend.
    """
    return make_backend("anthropic", model=model or coach.model, effort=effort or coach.effort)


@dataclass
class CaseRun:
    """One run of one case: its turns, their scores and whether it passed."""

    case: str
    turns: list[Turn]
    scores: list[list[Score]]
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Whether it ran and every gate score of every turn passed."""
        return self.error is None and all(
            s.passed is not False for ss in self.scores for s in ss if s.gate
        )

    def failures(self, gates_only: bool = True) -> list[str]:
        """Return ``"turn N: scorer: reason"`` for every failed score."""
        out = [f"error: {self.error}"] if self.error else []
        for i, ss in enumerate(self.scores):
            out += [f"turn {i + 1}: {s.name}: {s.reason}" for s in ss
                    if s.passed is False and (s.gate or not gates_only)]  # fmt: skip
        return out


def run_case(case: Case, coach: CoachConfig, backend: Backend, samples: int = 60) -> CaseRun:
    """Play one case against a coach and score every turn.

    Parameters
    ----------
    case : Case
        The conversation.
    coach : CoachConfig
        The version (its prompt and step limit).
    backend : Backend
        A fresh backend for this conversation.
    samples : int, default 60
        Worlds per analysis (fewer than the app's default, for speed).

    Returns
    -------
    CaseRun
        The turns and scores; ``error`` is set if the run raised (an API error).
    """
    v = get_variant(case.variant)
    tracker = None
    if case.table is not None:
        tracker = v.load("tracker").new(**case.table)
        for name, *args in case.actions:
            getattr(tracker, name)(*args)
    session = v.load("coach_session")(tracker=tracker, samples=samples, read_only=case.read_only)
    calls: list[ToolRecord] = []

    def on_tool(name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        calls.append(ToolRecord(name, dict(args), result))

    assistant = Assistant(session, backend, coach=coach, on_tool=on_tool)
    run = CaseRun(case.id, [], [])
    player_text, earlier = "", []
    usage = getattr(backend, "usage", None)
    model = getattr(backend, "model", "")
    try:
        for spec in case.turns:
            msg = spec["user"]
            player_text += msg + "\n"
            before = session.tracker.to_dict() if session.tracker else None
            calls.clear()
            used = usage.copy() if usage is not None else None
            t0 = time.perf_counter()
            reply = assistant.ask(msg)
            latency = time.perf_counter() - t0
            turn = Turn(
                message=msg, player_text=player_text, reply=reply, calls=list(calls),
                stop=assistant.last_stop, read_only=case.read_only, table_before=before,
                table_after=session.tracker.to_dict() if session.tracker else None,
                earlier_tools=list(earlier), model_calls=assistant.last_model_calls,
                cost_usd=usage.minus(used).cost(model) if usage is not None else 0.0,
                latency_s=latency,
            )  # fmt: skip
            earlier += [c.name for c in calls]
            history = list(run.turns)
            run.turns.append(turn)
            run.scores.append(score_turn(turn, history) + check_expect(turn, spec["expect"]))
    except Exception as exc:  # an API or tool crash: record it, keep the suite going
        run.error = f"{type(exc).__name__}: {exc}"
    return run


# ------------------------------------------------------------------ suites
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class CoachRun:
    """A coach version as run in a suite, with any model or effort override."""

    coach: CoachConfig
    model: str | None = None
    effort: str | None = None

    @property
    def label(self) -> str:
        """``version`` plus ``@model/effort`` when overridden."""
        if self.model is None and self.effort is None:
            return self.coach.version
        model, effort = self.model or self.coach.model, self.effort or self.coach.effort
        return f"{self.coach.version}@{model}/{effort}"

    @property
    def fingerprint(self) -> str:
        """The coach fingerprint as run."""
        return self.coach.fingerprint(model=self.model, effort=self.effort)

    def meta(self) -> dict[str, Any]:
        """Return the label, version, fingerprint, model and effort as run."""
        return {"label": self.label, "version": self.coach.version,
                "fingerprint": self.fingerprint, "model": self.model or self.coach.model,
                "effort": self.effort or self.coach.effort}  # fmt: skip


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"n": n, "passed": k, "rate": k / n if n else None, "ci": wilson(k, n)}


def summarize(runs: list[tuple[dict[str, Any], CaseRun]]) -> dict[str, Any]:
    """Pass rates per coach, scorer and case, cost and latency.

    Parameters
    ----------
    runs : list of (dict, CaseRun)
        Every case run of a suite with its coach: ``label``, ``version``,
        ``fingerprint``, ``model`` and ``effort`` (:meth:`CoachRun.meta`).

    Returns
    -------
    dict
        ``{label: {...}}`` as written to ``summary.json``.
    """
    out: dict[str, Any] = {}
    metas = {m["label"]: m for m, _ in runs}
    for label, meta in metas.items():
        mine = [r for m, r in runs if m["label"] == label]
        scorers: dict[str, list[int]] = {}
        gates: dict[str, bool] = {}
        cases: dict[str, list[int]] = {}
        turns = [t for r in mine for t in r.turns]
        for r in mine:
            cases.setdefault(r.case, [0, 0])
            cases[r.case][0] += r.passed
            cases[r.case][1] += 1
            for ss in r.scores:
                for s in ss:
                    if s.passed is None:
                        continue
                    k = scorers.setdefault(s.name, [0, 0])
                    k[0] += s.passed
                    k[1] += 1
                    gates[s.name] = s.gate
        lat = sorted(t.latency_s for t in turns)
        cost = sum(t.cost_usd for t in turns)
        out[label] = {
            **{k: meta[k] for k in ("version", "fingerprint", "model", "effort")},
            "case_runs": _rate(sum(r.passed for r in mine), len(mine)),
            "errors": sum(r.error is not None for r in mine),
            "scorers": {k: {**_rate(*v), "gate": gates[k]} for k, v in sorted(scorers.items())},
            "cases": {k: _rate(*v) for k, v in cases.items()},
            "questions": len(turns),
            "cost_usd": round(cost, 4),
            "cost_per_question_usd": round(cost / len(turns), 5) if turns else None,
            "latency_mean_s": round(sum(lat) / len(lat), 2) if lat else None,
            "latency_p95_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2)
            if lat
            else None,
        }
    return out


def run_suite(
    cases: list[Case],
    coaches: list[CoachRun],
    *,
    repeats: int = 5,
    out_dir: str | Path = "results/coach_evals",
    samples: int = 60,
    jobs: int = 4,
    make: Callable[[CoachRun], Backend] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run every case ``repeats`` times for every coach and write the results.

    Parameters
    ----------
    cases : list of Case
        What to run.
    coaches : list of CoachRun
        The versions (and overrides) to compare; each must match the code's tools.
    repeats : int, default 5
        Runs per case and coach.
    out_dir : str or Path
        Parent folder; the run gets its own subfolder named by time and labels.
    samples : int, default 60
        Worlds per analysis.
    jobs : int, default 4
        Conversations run at once.
    make : callable, optional
        ``make(coach_run)`` returns a fresh backend; default :func:`backend_for`.
    progress : callable, optional
        Called with one line per finished case run.

    Returns
    -------
    (Path, dict)
        The run folder and its summary.
    """
    for cr in coaches:
        cr.coach.check_tools()
    labels = [cr.label for cr in coaches]
    if len(set(labels)) != len(labels):
        raise ValueError(f"the same coach twice: {labels}")
    make = make or (lambda cr: backend_for(cr.coach, cr.model, cr.effort))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(out_dir) / f"{stamp}-{'-vs-'.join(labels).replace('/', '_')}"
    folder.mkdir(parents=True)
    jobs_list = [(cr, i, c) for cr in coaches for i in range(repeats) for c in cases]
    done: list[tuple[dict[str, Any], CaseRun]] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool, \
            (folder / "turns.jsonl").open("w") as f:  # fmt: skip
        futs = {pool.submit(run_case, c, cr.coach, make(cr), samples): (cr, i, c)
                for cr, i, c in jobs_list}  # fmt: skip
        for fut in as_completed(futs):
            cr, i, c = futs[fut]
            run = fut.result()
            done.append((cr.meta(), run))
            for n, (turn, ss) in enumerate(zip(run.turns, run.scores, strict=True)):
                rec = {"coach": cr.label, "version": cr.coach.version,
                       "fingerprint": cr.fingerprint, "case": c.id, "repeat": i, "turn": n,
                       "data": turn.to_dict(),
                       "scores": [s.__dict__ for s in ss]}  # fmt: skip
                f.write(json.dumps(rec, default=str) + "\n")
            if run.error:
                f.write(json.dumps({"coach": cr.label, "case": c.id, "repeat": i,
                                    "error": run.error}) + "\n")  # fmt: skip
            if progress:
                why = "" if run.passed else f"  ({'; '.join(run.failures())[:160]})"
                progress(f"{cr.label} {c.id} #{i + 1}: {'pass' if run.passed else 'FAIL'}{why}")
    summary = {
        "created": stamp,
        "repeats": repeats,
        "samples": samples,
        "cases": [c.id for c in cases],
        "coaches": summarize(done),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return folder, summary


def saved_runs(
    folder: str | Path, cases_path: str | Path = DEFAULT_CASES
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], int, CaseRun]], list[str]]:
    """Read a saved run and score it with today's scorers and case expectations.

    No model is called: the stored turns are re-read from ``turns.jsonl``.
    Conversations whose case is gone or now has a different number of turns are left
    out.

    Parameters
    ----------
    folder : str or Path
        A run folder written by :func:`run_suite`.
    cases_path : str or Path
        The case file whose expectations to apply.

    Returns
    -------
    (dict, list, list of str)
        The run's ``summary.json``; ``(meta, repeat, CaseRun)`` for every
        conversation, where ``meta`` is as in :func:`summarize`; and the
        conversations left out.
    """
    folder = Path(folder)
    old = json.loads((folder / "summary.json").read_text())
    cases = {c.id: c for c in load_cases(cases_path)}
    convs: dict[tuple[str, str, int], dict[str, Any]] = {}
    for line in (folder / "turns.jsonl").read_text().splitlines():
        rec = json.loads(line)
        conv = convs.setdefault((rec["coach"], rec["case"], rec["repeat"]),
                                {"turns": {}, "error": None})  # fmt: skip
        if "error" in rec:
            conv["error"] = rec["error"]
        else:
            conv["turns"][rec["turn"]] = Turn.from_dict(rec["data"])
    runs, skipped = [], []
    for (label, case_id, repeat), conv in sorted(convs.items()):
        case = cases.get(case_id)
        turns = [conv["turns"][i] for i in sorted(conv["turns"])]
        if case is None or (conv["error"] is None and len(turns) != len(case.turns)):
            skipped.append(f"{label} {case_id} #{repeat + 1}")
            continue
        run = CaseRun(case_id, turns, [], conv["error"])
        for i, turn in enumerate(turns):
            run.scores.append(score_turn(turn, turns[:i])
                              + check_expect(turn, case.turns[i]["expect"]))  # fmt: skip
        info = old["coaches"][label]
        meta = {
            "label": label,
            **{k: info[k] for k in ("version", "fingerprint", "model", "effort")},
        }
        runs.append((meta, repeat, run))
    return old, runs, skipped


def rescore(folder: str | Path, cases_path: str | Path = DEFAULT_CASES) -> dict[str, Any]:
    """Score a saved run again with today's scorers and case expectations.

    No model is called (see :func:`saved_runs`), so a fixed scorer or a corrected
    expectation can be applied to old runs.

    Parameters
    ----------
    folder : str or Path
        A run folder written by :func:`run_suite`.
    cases_path : str or Path
        The case file whose expectations to apply.

    Returns
    -------
    dict
        A summary like ``summary.json``'s, also written to ``summary.rescored.json``,
        with ``skipped`` listing what was left out.
    """
    folder = Path(folder)
    old, runs, skipped = saved_runs(folder, cases_path)
    summary = {**old, "rescored": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
               "skipped": skipped,
               "coaches": summarize([(m, r) for m, _, r in runs])}  # fmt: skip
    (folder / "summary.rescored.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _diff(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float]:
    pa, pb = a["rate"], b["rate"]
    se = math.sqrt(pa * (1 - pa) / a["n"] + pb * (1 - pb) / b["n"])
    return pb - pa, se


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare two coaches' summaries (entries of ``summary.json``'s ``coaches``).

    A rate counts as worse when it drops by more than two standard errors of the
    difference (or drops at all when both rates are 0 or 1, so the error is zero).

    Parameters
    ----------
    a, b : dict
        The baseline and the candidate.

    Returns
    -------
    dict
        ``rows`` (name, baseline rate, candidate rate, difference, standard error,
        verdict) for the case pass rate, every scorer and every case, and
        ``regressions`` (the names of rows that got worse).
    """
    rows = []

    def row(name: str, x: dict[str, Any] | None, y: dict[str, Any] | None) -> None:
        if not x or not y or not x["n"] or not y["n"]:
            rows.append({"name": name, "a": x and x["rate"], "b": y and y["rate"],
                         "diff": None, "se": None, "verdict": "n/a"})  # fmt: skip
            return
        d, se = _diff(x, y)
        worse = d < -2 * se if se > 0 else d < 0
        better = d > 2 * se if se > 0 else d > 0
        verdict = "worse" if worse else "better" if better else "same"
        rows.append({"name": name, "a": x["rate"], "b": y["rate"], "diff": d, "se": se,
                     "verdict": verdict})  # fmt: skip

    row("cases passed", a["case_runs"], b["case_runs"])
    for k in sorted(set(a["scorers"]) | set(b["scorers"])):
        row(f"scorer {k}", a["scorers"].get(k), b["scorers"].get(k))
    for k in sorted(set(a["cases"]) | set(b["cases"])):
        row(f"case {k}", a["cases"].get(k), b["cases"].get(k))
    return {"rows": rows, "regressions": [r["name"] for r in rows if r["verdict"] == "worse"]}
