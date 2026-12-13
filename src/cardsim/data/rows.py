"""Build dataset rows from a played hand, and write tables to Parquet.

:func:`selfplay_rows` deals a hand from a seed, lets the given policies play it and
returns its :class:`~cardsim.data.schemas.DealRow` and one unlabelled
:class:`~cardsim.data.schemas.DecisionRow` per decision (forced ones included). Labels
are added by the dataset generator. :func:`write_table` writes rows as one Parquet file
with the table's Arrow schema.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import cardsim
from cardsim.core.config import config_to_dict
from cardsim.data import schemas as S
from cardsim.data.replay import decision_context, game_for, infoset_from_state, legal_moves
from cardsim.web.hand_log import git_sha

__all__ = ["selfplay_rows", "write_table"]


def _deal_record(variant: str, state: Any) -> dict[str, Any]:
    if variant == "two_handed":
        from cardsim.web.two_handed import deal_record
    else:
        from cardsim.web.four_handed import deal_record
    return deal_record(state)  # type: ignore[no-any-return]


def selfplay_rows(
    variant: str,
    deal_seed: int,
    policies: Sequence[tuple[str, Any]],
    *,
    dataset: str,
    version: str,
    rules: dict[str, Any] | None = None,
    source: str = "bot",
    rng: np.random.Generator | None = None,
) -> tuple[S.DealRow, list[S.DecisionRow]]:
    """Deal a hand from ``deal_seed``, play it with ``policies`` and return its rows.

    Parameters
    ----------
    variant : str
        Variant name (two-handed in schema 1).
    deal_seed : int
        Seed of the deal (``numpy.random.default_rng(deal_seed)`` deals it).
    policies : sequence of (str, agent)
        Name and agent (with ``act(game, state, rng)``) per seat.
    dataset, version : str
        Dataset name and version (the deal id is ``<dataset>/<version>:<deal_seed>``).
    rules : dict, optional
        Config fields (default: the variant's default rules).
    source : str, default "bot"
        ``"solver"`` or ``"bot"``.
    rng : numpy.random.Generator, optional
        Random source of the policies (default: seeded from ``deal_seed``).

    Returns
    -------
    tuple
        ``(deal_row, decision_rows)``.
    """
    game = game_for(variant, rules or {})
    rules = config_to_dict(game.config)
    state = game.new_state(np.random.default_rng(deal_seed))
    deal = _deal_record(variant, state)
    rng = rng or np.random.default_rng([deal_seed, 1])
    deal_id = f"{dataset}/{version}:{deal_seed}"
    split = S.split_for(variant, deal_seed)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    common = {"cardsim_version": cardsim.__version__, "git_sha": git_sha(),
              "environment": None, "created_at": now}  # fmt: skip
    decisions = []
    while not game.is_terminal(state):
        seat = int(state.to_act)
        at = len(state.history)
        legal, names = legal_moves(game, state)
        action = int(policies[seat][1].act(game, state, rng))
        infoset = infoset_from_state(variant, game, state, seat)
        decisions.append(S.DecisionRow(
            decision_id=S.make_decision_id(deal_id, "selfplay", 0, at), variant=variant,
            deal_id=deal_id, deal_seed=deal_seed, at=at, seat=seat,
            **decision_context(variant, state), line="selfplay", line_no=0, split=split,
            source=source, policy=policies[seat][0], actor=None, infoset=infoset,
            infoset_key=S.infoset_key(infoset), legal=legal, legal_names=names, action=action,
            action_name=names[legal.index(action)], forced=len(legal) == 1, **common,
        ))  # fmt: skip
        state = game.apply(state, action)
    row = S.DealRow(
        deal_id=deal_id, variant=variant, source=source, rules=rules,
        rules_hash=S.rules_hash(rules), deal_seed=deal_seed, dealer=deal["dealer"], deal=deal,
        actions=[(int(p), int(a)) for p, a in state.history], complete=True,
        policy=[name for name, _ in policies], points=list(game.returns(state)),
        tricks=[int(x) for x in state.tricks_won], split=split, **common,
    )  # fmt: skip
    return row, decisions


def write_table(table: str, rows: Sequence[Any], path: str | Path, *,
                variant: str = "two_handed") -> Path:  # fmt: skip
    """Write rows of one table to a Parquet file with the table's Arrow schema.

    Parameters
    ----------
    table : str
        ``"deals"``, ``"decisions"`` or ``"reference"``.
    rows : sequence of row models
        The rows.
    path : str or Path
        The file (folders are made).
    variant : str, default "two_handed"
        For ``decisions``: whose ``infoset`` struct the schema has.

    Returns
    -------
    Path
        The file.
    """
    schema = S.decisions_schema(variant) if table == "decisions" else S.TABLES[table][1]
    data = pa.Table.from_pylist([S.to_arrow_row(table, r) for r in rows], schema=schema)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(data, path)
    return path
