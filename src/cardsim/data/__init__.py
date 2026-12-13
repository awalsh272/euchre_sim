"""Datasets of decisions: one schema for human play, bots and solver runs.

Two Parquet tables hold every dataset, whatever made it:

* ``deals``: one row per deal, with the whole deal (every card, hidden ones too) and
  every action, so any position is rebuilt by replaying ``actions[:at]`` on it.
* ``decisions``: one row per decision, with the legal moves, the move made and, when
  labelled, the solver's value of every legal move.

A third table, ``reference``, holds independent labels for test decisions, and each
generated dataset has a card (``card.json``). :mod:`cardsim.data.schemas` defines all
of them (pydantic models and the matching Arrow schemas); :mod:`cardsim.data.check`
validates files against them (``cardsim data check``). The layout and the meaning of
every column are in ``docs/datasets.md``.

Needs the ``data`` extra (``uv sync --extra data``): pydantic and pyarrow. Nothing in
the game imports this package.
"""
