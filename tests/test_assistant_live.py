"""Coach conversations against a real model: every eval case, once.

Skipped by default. Run with ``uv run pytest -m live`` after ``uv sync --extra agent``
and Anthropic credentials (``ant auth login`` or ``ANTHROPIC_API_KEY``). Each case costs
a few cents at most on Haiku and takes ~10-30 s.

The cases are ``evals/coach/cases.toml``; this runs each once with the default coach
version and fails on any gate score (see :mod:`cardsim.assistant.scorers`). For pass
rates over repeats and comparisons between versions use ``scripts/coach_eval.py``.
``CARDSIM_LIVE_COACH``, ``CARDSIM_LIVE_MODEL`` and ``CARDSIM_LIVE_EFFORT`` choose
another version, model or effort (the default version runs at ``low`` effort, the web
app's default and where the model slips most).
"""

import os

import pytest

from cardsim.assistant.coaches import CoachConfig
from cardsim.assistant.evals import DEFAULT_CASES, backend_for, load_cases, run_case

pytestmark = pytest.mark.live

CASES = load_cases(DEFAULT_CASES)


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_live_case(case):
    pytest.importorskip("anthropic")
    coach = CoachConfig.load(os.environ.get("CARDSIM_LIVE_COACH"))
    backend = backend_for(
        coach, os.environ.get("CARDSIM_LIVE_MODEL"), os.environ.get("CARDSIM_LIVE_EFFORT")
    )
    run = run_case(case, coach, backend)
    replies = "\n".join(f"  turn {i + 1}: {t.reply!r}" for i, t in enumerate(run.turns))
    assert run.passed, "\n".join(run.failures()) + "\nreplies:\n" + replies
