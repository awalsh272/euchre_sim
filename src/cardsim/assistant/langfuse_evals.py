"""Upload the eval cases and saved eval runs to Langfuse.

* :func:`upload_cases` syncs ``evals/coach/cases.toml`` to the Langfuse dataset
  ``coach-cases``: one item per case, keyed by case id (input: the starting position
  and the player's messages; expected output: each turn's expectations). Cases no
  longer in the file are archived.
* :func:`upload_run` records a run saved by :func:`~cardsim.assistant.evals.run_suite`
  as one Langfuse experiment per coach (``<version> <model>/<effort>``), through the
  SDK's experiment runner, so the Langfuse UI can compare versions side by side. No
  model is called: the task replays each stored conversation as a trace (a span per
  turn, a tool span per tool call), and the evaluators report today's scorers
  (:func:`~cardsim.assistant.evals.saved_runs`) as scores: ``case_passed``, each
  scorer's pass rate over the conversation's turns, ``cost_usd`` and ``latency_s``.

The scorers themselves stay free of any Langfuse import; this module only carries
their results.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from cardsim.assistant.evals import DEFAULT_CASES, Case, CaseRun, load_cases, saved_runs

__all__ = ["DATASET", "case_scores", "item_id", "upload_cases", "upload_run"]

DATASET = "coach-cases"
"""str: the Langfuse dataset of eval cases."""


def item_id(case_id: str, dataset: str = DATASET) -> str:
    """Return the dataset item id of a case (unique across the Langfuse project)."""
    return f"{dataset}-{case_id}"


def _item_fields(case: Case) -> dict[str, Any]:
    return {
        "input": {"case": case.id, "read_only": case.read_only, "table": case.table,
                  "actions": case.actions, "messages": [t["user"] for t in case.turns]},
        "expected_output": {"turns": [t["expect"] for t in case.turns]},
        "metadata": {"case": case.id, "tags": case.tags},
    }  # fmt: skip


def upload_cases(
    client: Any, cases_path: str | Path = DEFAULT_CASES, dataset: str = DATASET
) -> list[str]:
    """Create or update the dataset from the case file; archive cases no longer there.

    Parameters
    ----------
    client : langfuse.Langfuse
        The client.
    cases_path : str or Path
        The case file (all its cases are synced).
    dataset : str
        Dataset name.

    Returns
    -------
    list of str
        One line per change.
    """
    cases = load_cases(cases_path)
    lines = []
    try:
        existing = {it.id: it for it in client.get_dataset(dataset).items}
    except Exception:
        client.create_dataset(name=dataset, description="Coach eval cases "
                              "(evals/coach/cases.toml in the cardsim repository)")  # fmt: skip
        existing = {}
        lines.append(f"created dataset {dataset}")
    ids = set()
    for c in cases:
        iid = item_id(c.id, dataset)
        ids.add(iid)
        client.create_dataset_item(dataset_name=dataset, id=iid, **_item_fields(c))
    lines.append(f"synced {len(cases)} cases to {dataset}")
    for iid, it in existing.items():
        if iid not in ids and str(getattr(it, "status", "")).upper() != "ARCHIVED":
            client.create_dataset_item(dataset_name=dataset, id=iid, input=it.input,
                                       status="ARCHIVED")  # fmt: skip
            lines.append(f"archived {iid} (no longer in {cases_path})")
    return lines


def case_scores(run: CaseRun) -> dict[str, float]:
    """Return the scores of one conversation, as uploaded.

    Parameters
    ----------
    run : CaseRun
        A scored conversation.

    Returns
    -------
    dict
        ``case_passed`` (1 or 0), each scorer's share of turns passed (scorers that
        did not apply to any turn are left out), ``cost_usd`` and ``latency_s``.
    """
    out: dict[str, float] = {"case_passed": float(run.passed)}
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ss in run.scores:
        for s in ss:
            if s.passed is not None:
                tally[s.name][0] += s.passed
                tally[s.name][1] += 1
    out.update({k: v[0] / v[1] for k, v in sorted(tally.items())})
    out["cost_usd"] = round(sum(t.cost_usd for t in run.turns), 6)
    out["latency_s"] = round(sum(t.latency_s for t in run.turns), 3)
    return out


def _replay(client: Any, run: CaseRun) -> None:
    """Write a stored conversation as spans under the current experiment span."""
    for n, t in enumerate(run.turns):
        with client.start_as_current_observation(
            name=f"turn {n + 1}", as_type="agent", input={"message": t.message},
            metadata={"stop": t.stop, "model_calls": t.model_calls,
                      "cost_usd": t.cost_usd, "latency_s": t.latency_s},
        ) as span:  # fmt: skip
            for c in t.calls:
                tool = span.start_observation(name=c.name, as_type="tool", input=c.args)
                err = c.result.get("error") if isinstance(c.result, dict) else None
                tool.update(output=c.result, level="ERROR" if err else None)
                tool.end()
            span.update(output={"reply": t.reply})


def upload_run(
    client: Any,
    folder: str | Path,
    cases_path: str | Path = DEFAULT_CASES,
    dataset: str = DATASET,
    jobs: int = 4,
) -> list[str]:
    """Record a saved eval run as Langfuse experiments, one per coach.

    Parameters
    ----------
    client : langfuse.Langfuse
        The client.
    folder : str or Path
        A run folder written by :func:`~cardsim.assistant.evals.run_suite`.
    cases_path : str or Path
        The case file (synced first, and used to score the run).
    dataset : str
        Dataset name.
    jobs : int, default 4
        Conversations uploaded at once.

    Returns
    -------
    list of str
        One line per change, with a link to each experiment run when the SDK gives one.
    """
    folder = Path(folder)
    lines = upload_cases(client, cases_path, dataset)
    summary, runs, skipped = saved_runs(folder, cases_path)
    if skipped:
        lines.append(f"left out (case gone or changed): {', '.join(skipped)}")
    items = {(it.metadata or {}).get("case"): it for it in client.get_dataset(dataset).items}
    by_label: dict[str, list[tuple[dict[str, Any], int, CaseRun]]] = defaultdict(list)
    for meta, repeat, run in runs:
        by_label[meta["label"]].append((meta, repeat, run))
    for label, mine in by_label.items():
        meta = mine[0][0]
        queues: dict[str, deque[tuple[int, CaseRun]]] = defaultdict(deque)
        for _, repeat, run in sorted(mine, key=lambda x: x[1]):
            queues[run.case].append((repeat, run))
        data = [items[run.case] for _, _, run in mine if run.case in items]
        lock = threading.Lock()

        def task(*, item: Any, _queues: Any = queues, _lock: Any = lock, **_: Any) -> Any:
            with _lock:
                repeat, run = _queues[item.metadata["case"]].popleft()
            _replay(client, run)
            return {"case": run.case, "repeat": repeat, "passed": run.passed,
                    "failures": run.failures(), "replies": [t.reply for t in run.turns],
                    "scores": case_scores(run)}  # fmt: skip

        def evaluator(*, output: Any, **_: Any) -> list[Any]:
            from langfuse import Evaluation

            fails = "; ".join(output["failures"])[:500] or None
            return [Evaluation(name=k, value=v, comment=fails if k == "case_passed" else None)
                    for k, v in output["scores"].items()]  # fmt: skip

        def run_evaluator(*, item_results: Any, **_: Any) -> list[Any]:
            from langfuse import Evaluation

            outs = [r.output for r in item_results if isinstance(r.output, dict)]
            passed = sum(o["passed"] for o in outs)
            return [Evaluation(name="case_pass_rate", value=passed / len(outs) if outs else 0.0,
                               comment=f"{passed}/{len(outs)} conversations passed")]  # fmt: skip

        name = f"{meta['version']} {meta['model']}/{meta['effort']}"
        result = client.run_experiment(
            name=name,
            run_name=f"{label} {summary['created']}",
            description=f"cardsim coach eval run {folder.name}",
            data=data,
            task=task,
            evaluators=[evaluator],
            run_evaluators=[run_evaluator],
            max_concurrency=jobs,
            metadata={"run": folder.name, "fingerprint": meta["fingerprint"],
                      "version": meta["version"], "model": meta["model"],
                      "effort": meta["effort"], "repeats": str(summary["repeats"])},
        )  # fmt: skip
        url = getattr(result, "experiment_url", None)
        lines.append(
            f"experiment {name!r}: {len(data)} conversations" + (f", {url}" if url else "")
        )
    client.flush()
    return lines
