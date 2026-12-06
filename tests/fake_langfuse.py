"""In-memory stand-ins for the parts of the Langfuse client the coach uses (no network)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


@dataclass
class FakeObs:
    name: str
    kw: dict[str, Any]
    children: list[FakeObs] = field(default_factory=list)
    updates: list[dict[str, Any]] = field(default_factory=list)
    ended: bool = False

    @property
    def trace_id(self) -> str:
        return (self.kw.get("trace_context") or {}).get("trace_id", "t")

    def start_observation(self, **kw: Any) -> FakeObs:
        child = FakeObs(kw["name"], kw)
        self.children.append(child)
        return child

    def update(self, **kw: Any) -> FakeObs:
        self.updates.append(kw)
        return self

    def end(self, **kw: Any) -> FakeObs:
        self.ended = True
        return self

    def merged(self) -> dict[str, Any]:
        out = dict(self.kw)
        for u in self.updates:
            out.update({k: v for k, v in u.items() if v is not None})
        return out


@dataclass
class FakePrompt:
    name: str
    version: int
    prompt: str
    config: dict[str, Any]
    labels: list[str]
    is_fallback: bool = False


class FakeLangfuse:
    """Records observations, keeps prompts, datasets and experiment runs in memory."""

    def __init__(self) -> None:
        self.roots: list[FakeObs] = []
        self._stack: list[FakeObs] = []
        self.prompts: list[FakePrompt] = []
        self.get_prompt_error: Exception | None = None
        self.get_prompt_calls = 0
        self.datasets: dict[str, dict[str, SimpleNamespace]] = {}
        self.experiments: list[dict[str, Any]] = []
        self.flushed = 0
        self.api = SimpleNamespace(prompts=SimpleNamespace(list=self._list, get=self._get))

    # ---------------------------------------------------------------- tracing
    @contextmanager
    def start_as_current_observation(self, **kw: Any):
        obs = FakeObs(kw["name"], kw)
        (self._stack[-1].children if self._stack else self.roots).append(obs)
        self._stack.append(obs)
        try:
            yield obs
        finally:
            self._stack.pop()
            obs.ended = True

    def flush(self) -> None:
        self.flushed += 1

    # ---------------------------------------------------------------- prompts
    def create_prompt(self, *, name, prompt, labels=(), type="text", config=None,
                      commit_message=None, tags=None) -> FakePrompt:  # fmt: skip
        for p in self.prompts:
            p.labels = [x for x in p.labels if x not in labels and x != "latest"]
        p = FakePrompt(name, len(self.prompts) + 1, prompt, dict(config or {}),
                       [*labels, "latest"])  # fmt: skip
        self.prompts.append(p)
        return p

    def update_prompt(self, *, name, version, new_labels=()) -> FakePrompt:
        target = self.prompts[version - 1]
        for p in self.prompts:
            if p is not target:
                p.labels = [x for x in p.labels if x not in new_labels]
        target.labels = sorted({*target.labels, *new_labels})
        return target

    def labelled(self, label: str) -> str | None:
        return next((p.config["version"] for p in self.prompts if label in p.labels), None)

    def _list(self, *, name=None, limit=None):
        if not self.prompts:
            return SimpleNamespace(data=[])
        versions = [p.version for p in self.prompts]
        return SimpleNamespace(data=[SimpleNamespace(name="coach", versions=versions)])

    def _get(self, name, *, version=None, label=None):
        return self.prompts[version - 1]

    def get_prompt(self, name, *, label=None, **kw) -> FakePrompt:
        self.get_prompt_calls += 1
        if self.get_prompt_error is not None:
            raise self.get_prompt_error
        for p in self.prompts:
            if label in p.labels:
                return p
        raise LookupError(f"no prompt labelled {label}")

    # ---------------------------------------------------------------- datasets
    def get_dataset(self, name: str) -> SimpleNamespace:
        if name not in self.datasets:
            raise LookupError(name)
        return SimpleNamespace(items=list(self.datasets[name].values()))

    def create_dataset(self, *, name: str, **kw: Any) -> None:
        self.datasets[name] = {}

    def create_dataset_item(self, *, dataset_name: str, id: str, **kw: Any) -> None:
        old = self.datasets[dataset_name].get(id)
        fields = {"input": None, "expected_output": None, "metadata": None, "status": "ACTIVE"}
        if old is not None:
            fields.update(vars(old))
        fields.update(kw)
        fields["id"] = id
        self.datasets[dataset_name][id] = SimpleNamespace(**fields)

    def run_experiment(self, *, name, run_name, data, task, evaluators=(), run_evaluators=(),
                       **kw: Any) -> SimpleNamespace:  # fmt: skip
        results = []
        for item in data:
            with self.start_as_current_observation(name="experiment-item-run"):
                output = task(item=item)
            evals = [e for ev in evaluators for e in ev(output=output, input=item.input)]
            results.append(SimpleNamespace(output=output, evaluations=evals))
        run_evals = [e for ev in run_evaluators for e in ev(item_results=results)]
        self.experiments.append({"name": name, "run_name": run_name, "results": results,
                                 "run_evaluations": run_evals, **kw})  # fmt: skip
        return SimpleNamespace(experiment_url=f"https://example.invalid/{run_name}")


@contextmanager
def fake_propagate(**kw: Any):
    """Stand-in for ``langfuse.propagate_attributes``: records the attributes."""
    fake_propagate.calls.append(kw)
    yield


fake_propagate.calls = []
