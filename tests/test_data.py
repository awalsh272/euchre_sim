"""Dataset schema 1: row models, Arrow schemas, the infoset, and ``cardsim data check``."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from cardsim.cli import main
from cardsim.data import schemas as S
from cardsim.data.check import check_paths
from cardsim.data.replay import game_for, infoset_from_state, replay_deal
from cardsim.data.rows import selfplay_rows, write_table
from cardsim.games.euchre.two_handed.agents import HeuristicAgent, RulePlayAgent
from cardsim.web.hand_log import HandLog
from cardsim.web.two_handed import WebGame

SEEDS = range(1_000_000, 1_000_008)  # holds train, val (1000004) and test (1000006) deals
POLICIES = [("heuristic", HeuristicAgent()), ("rules", RulePlayAgent())]


# ---------------------------------------------------------------------- helpers
def _label(row: S.DecisionRow, seed: int) -> S.DecisionRow:
    """Give an unforced row made-up but consistent labels."""
    if row.forced:
        return row
    rng = np.random.default_rng([seed, row.at])
    ev = [round(float(x), 3) for x in rng.uniform(-1.5, 1.5, len(row.legal))]
    best = max(ev)
    return row.model_copy(
        update={
            "ev": ev,
            "ev_se": [0.05] * len(ev),
            "ev_std": [0.5] * len(ev),
            "tricks": [6.0] * len(ev),
            "p_make": [0.5] * len(ev),
            "label_engine": "pimc",
            "n_worlds": 100,
            "world_mode": "sample",
            "worlds": "bid",
            "label_seed": seed,
            "label_version": "1",
            "pimc_action": row.legal[ev.index(best)],
            "value": best,
            "ev_lost": best - ev[row.legal.index(row.action)],
        }
    )


def _rows() -> tuple[list[S.DealRow], list[S.DecisionRow]]:
    deals, decisions = [], []
    for seed in SEEDS:
        deal, ds = selfplay_rows("two_handed", seed, POLICIES, dataset="2h-test", version="v1")
        deals.append(deal)
        decisions.extend(_label(d, seed) for d in ds)
    return deals, decisions


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(
    root: Path, deals: list[Any], decisions: list[Any], card_edits: dict[str, Any] | None = None
) -> Path:
    """Write a dataset version folder: Hive-partitioned tables, card, manifest."""
    for split in S.SPLITS:
        ds = [d for d in deals if d.split == split]
        if ds:
            write_table("deals", ds, root / f"deals/split={split}/part-00000.parquet")
        for kind in ("bid", "play"):
            rows = [d for d in decisions if d.split == split and d.kind == kind]
            if rows:
                write_table(
                    "decisions",
                    rows,
                    root / f"decisions/split={split}/kind={kind}/part-00000.parquet",
                )
    test = [d for d in decisions if d.split == "test" and not d.forced]
    refs = [
        S.ReferenceRow(
            decision_id=d.decision_id,
            ref_ev=list(d.ev),
            ref_ev_se=[0.03] * len(d.ev),
            ref_n_worlds=400,
            ref_worlds="bid",
            ref_seed=7,
            label_git_sha=None,
            label_version="1",
            created_at="2026-12-13T00:00:00+00:00",
        )
        for d in test
    ]
    write_table("reference", refs, root / "reference/part-00000.parquet")
    counts: dict[str, Any] = {"deals": Counter(), "decisions": {}, "unforced": {}}
    for d in deals:
        counts["deals"][d.split] += 1
    for d in decisions:
        counts["decisions"].setdefault(d.split, Counter())[d.kind] += 1
        if not d.forced:
            counts["unforced"].setdefault(d.split, Counter())[d.kind] += 1
    files = {p.relative_to(root).as_posix(): _sha(p) for p in sorted(root.rglob("*.parquet"))}
    card = {
        "dataset": "2h-test",
        "version": "v1",
        "schema_version": S.SCHEMA_VERSION,
        "infoset_version": S.INFOSET_VERSION["two_handed"],
        "created": "2026-12-13",
        "git_sha": None,
        "cardsim_version": "0",
        "variant": "two_handed",
        "rules": deals[0].rules,
        "labels": {"play": {"n_worlds": 100, "worlds": "bid"}},
        "reference": {"n_worlds": 400},
        "policy_mix": {"heuristic-vs-rules": 1.0},
        "epsilon": 0.0,
        "seed_ranges": [[SEEDS[0], SEEDS[-1]]],
        "split_rule": "hash 90/5/5",
        "gate": [d.decision_id for d in test[:3]],
        "counts": {**counts, "reference": len(refs)},
        "label_stats": {},
        "timings": {},
        "known_biases": ["made-up labels"],
        "parent": None,
        "files": files,
        **(card_edits or {}),
    }
    (root / "card.json").write_text(json.dumps(card), encoding="utf-8")
    lines = [
        f"{_sha(p)}  {p.relative_to(root).as_posix()}"
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "MANIFEST.sha256"
    ]
    (root / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def rows() -> tuple[list[S.DealRow], list[S.DecisionRow]]:
    return _rows()


@pytest.fixture
def labelled(rows: Any) -> S.DecisionRow:
    return next(d for d in rows[1] if d.ev is not None and len(d.legal) >= 3)


def _messages(report: Any) -> str:
    return "\n".join(str(i) for i in report.issues)


# ---------------------------------------------------------------------- schemas
def test_models_and_arrow_schemas_agree() -> None:
    extra = [n for n, _ in S.VARIANT_COLUMNS["four_handed"]]
    for name, (model, schema) in S.TABLES.items():
        fields = [f for f in model.model_fields if name != "decisions" or f not in extra]
        assert fields == schema.names, name
    for variant, infoset in S.INFOSETS.items():
        assert [f.name for f in S.INFOSET_TYPES[variant]] == list(infoset.model_fields)
    assert S.decisions_schema("two_handed") == S.DECISIONS_SCHEMA  # unchanged by four-handed
    assert S.decisions_schema("four_handed").names == list(S.DecisionRow.model_fields)


def test_split_is_stable_and_roughly_90_5_5() -> None:
    counts = Counter(S.split_for("two_handed", s) for s in range(1_000_000, 1_020_000))
    assert abs(counts["train"] / 20_000 - 0.90) < 0.01
    assert abs(counts["val"] / 20_000 - 0.05) < 0.01
    assert S.split_for("two_handed", 1_000_006) == "test"
    assert S.split_for("four_handed", 1_000_006) == S.split_for("four_handed", 1_000_006)


def test_selfplay_rows_are_valid_and_round_trip(rows: Any, tmp_path: Path) -> None:
    deals, decisions = rows
    assert {d.split for d in deals} == {"train", "val", "test"}
    assert any(d.forced for d in decisions) and any(d.kind == "bid" for d in decisions)
    path = write_table("decisions", decisions, tmp_path / "decisions/part.parquet")
    back = [S.from_arrow_row("decisions", r) for r in pq.read_table(path).to_pylist()]
    assert back == decisions
    path = write_table("deals", deals, tmp_path / "deals/part.parquet")
    assert [S.from_arrow_row("deals", r) for r in pq.read_table(path).to_pylist()] == deals


def test_infoset_hides_what_the_decider_cannot_see(rows: Any) -> None:
    deal = rows[0][0]
    game, states = replay_deal(deal.variant, deal.rules, deal.deal, deal.actions)
    rng = np.random.default_rng(0)
    for state in states[:-1]:
        seat = state.to_act
        mine = infoset_from_state("two_handed", game, state, seat)
        for _ in range(3):  # any world the decider cannot tell apart gives the same infoset
            world = game.determinize(state, seat, rng)
            assert infoset_from_state("two_handed", game, world, seat) == mine
    assert mine["hand"] & mine["played"] == 0


def test_infoset_reads_as_dense_arrays(rows: Any, tmp_path: Path) -> None:
    """A batch of infosets turns into fixed-shape numpy arrays with no Python loop."""
    path = write_table("decisions", rows[1], tmp_path / "decisions/part.parquet")
    t = pq.read_table(path, columns=["infoset", "legal", "ev"])
    inf = t.column("infoset").combine_chunks()
    my_up = inf.field("my_up").flatten().to_numpy().reshape(len(t), 4)
    hand = inf.field("hand").to_numpy()
    assert my_up.dtype == np.int8 and hand.dtype == np.int32
    assert ((my_up >= -1) & (my_up < 24)).all()
    lengths = pc.list_value_length(t.column("legal")).to_numpy()
    assert (lengths >= 1).all()


def test_labelled_row_invariants(labelled: S.DecisionRow) -> None:
    n = len(labelled.legal)
    other = next(a for a in labelled.legal if a != labelled.pimc_action)
    did = S.make_decision_id(labelled.deal_id, "final", 0, labelled.at)
    bad = {
        "action is not legal": {"action": 99},
        "ev is not aligned": {"ev": labelled.ev[:-1]},
        "outside +-2": {"ev": [2.5] * n, "value": 2.5},
        "not finite": {"ev": [math.nan] * n},
        "ev_se is negative": {"ev_se": [-0.1] * n},
        "value is not max": {"value": labelled.value - 0.5},
        "pimc_action does not have the best": {"pimc_action": other},
        "ev_lost is not": {"ev_lost": 1.0 + (labelled.ev_lost or 0)},
        "p_make is outside": {"p_make": [1.5] * n},
        "not sorted": {"legal": list(reversed(labelled.legal))},
        "forced must mean": {"forced": True},
        "decision_id is not": {"decision_id": "0" * 64},
        "infoset_key does not": {"infoset_key": "0" * 64},
        "needs n_worlds": {"n_worlds": None},
        "needs its actor": {
            "source": "human",
            "line": "final",
            "split": None,
            "deal_seed": None,
            "decision_id": did,
        },
        "both in hand and played": {"infoset": {**labelled.infoset, "hand": 1, "played": 1}},
    }
    for why, change in bad.items():
        with pytest.raises(ValidationError, match=re.escape(why)):
            S.DecisionRow.model_validate({**labelled.model_dump(), **change})


def test_deal_row_invariants(rows: Any) -> None:
    deal = rows[0][0]
    good = deal.model_dump()
    for change in (
        {"rules_hash": "0" * 64},
        {"split": "test" if deal.split != "test" else "val"},
        {"deal_seed": 5, "deal_id": "2h-test/v1:5"},
        {"policy": ["x"]},
        {"deal_id": "nope"},
        {"complete": True, "points": None},
    ):
        with pytest.raises(ValidationError):
            S.DealRow.model_validate({**good, **change})


def test_card_rejects_reserved_seeds_and_bad_mix(rows: Any, tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "ds", *rows)
    card = json.loads((root / "card.json").read_text())
    S.DatasetCard.model_validate(card)
    for change in (
        {"seed_ranges": [[150_000, 250_000]]},
        {"policy_mix": {"a": 0.5}},
        {"schema_version": "0"},
        {"version": "1"},
    ):
        with pytest.raises(ValidationError):
            S.DatasetCard.model_validate({**card, **change})


# ---------------------------------------------------------------------- data check
def test_check_passes_a_good_dataset(rows: Any, tmp_path: Path) -> None:
    write_dataset(tmp_path / "generated/2h-test/v1", *rows)
    report = check_paths([tmp_path])
    assert report.ok, _messages(report)
    assert report.counts["datasets"] == 1
    assert report.counts["decisions"] == len(rows[1])


def _tamper_decisions(root: Path, split: str, kind: str, fn: Any) -> None:
    path = root / f"decisions/split={split}/kind={kind}/part-00000.parquet"
    t = pq.read_table(path)
    data = t.to_pylist()
    fn(data)
    pq.write_table(pa.Table.from_pylist(data, schema=t.schema), path)


def _other_move(data: list[dict[str, Any]]) -> None:
    """Change one decision's move to another legal one (a valid row, not the deal's)."""
    row = next(r for r in data if len(r["legal"]) > 1)
    k = 1 - row["legal"].index(row["action"]) if row["legal"].index(row["action"]) < 2 else 0
    row.update(action=row["legal"][k], action_name=row["legal_names"][k], ev_lost=None)


@pytest.mark.parametrize(
    ("tamper", "expect"),
    [
        (_other_move, "seat/action"),
        (lambda d: d[0]["infoset"].update(opp_hand_size=0), "infoset"),
        (lambda d: d[0]["infoset"].update(hand=d[0]["infoset"]["hand"] ^ 1), ""),
        (lambda d: d.append(dict(d[0])), "repeated"),
        (lambda d: d[0].update(policy="pimc"), "policy"),
        (lambda d: d[0].update(trick=(d[0]["trick"] or 0) + 1), "kind/round/trick"),
    ],
)
def test_check_finds_tampered_decisions(
    rows: Any, tmp_path: Path, tamper: Any, expect: str
) -> None:
    root = write_dataset(tmp_path / "ds", *rows)
    _tamper_decisions(root, "train", "play", tamper)
    report = check_paths([root])
    assert not report.ok
    assert expect in _messages(report)


def test_check_finds_dataset_level_problems(rows: Any, tmp_path: Path) -> None:
    deals, decisions = rows
    root = write_dataset(
        tmp_path / "a",
        deals,
        decisions,
        {"gate": [next(d.decision_id for d in decisions if d.split == "train")]},
    )
    msgs = _messages(check_paths([root]))
    assert "gate" in msgs
    root = write_dataset(tmp_path / "b", deals, decisions)
    card = json.loads((root / "card.json").read_text())
    card["counts"]["reference"] += 1
    (root / "card.json").write_text(json.dumps(card))
    msgs = _messages(check_paths([root]))
    assert "counts.reference" in msgs and "SHA-256 differs" in msgs  # card changed after MANIFEST
    root = write_dataset(tmp_path / "c", deals, decisions)
    (root / "decisions/split=train/kind=play/part-00000.parquet").rename(
        root / "decisions/split=val/kind=play/part-00001.parquet"
    )
    msgs = _messages(check_paths([root]))
    assert "under split=val" in msgs and "is not listed" in msgs


def _copy_deals(root: Path) -> None:
    """Two chunks holding the same deals: the train deals file twice."""
    src = root / "deals/split=train/part-00000.parquet"
    (root / "deals/split=train/part-00001.parquet").write_bytes(src.read_bytes())


def _card(**edits: Any) -> Any:
    def fn(root: Path) -> None:
        card = json.loads((root / "card.json").read_text())
        card.update(edits)
        (root / "card.json").write_text(json.dumps(card))

    return fn


def _card_rules(root: Path) -> None:
    card = json.loads((root / "card.json").read_text())
    card["rules"] = {**card["rules"], "stick_the_dealer": not card["rules"].get(
        "stick_the_dealer", False)}  # fmt: skip
    (root / "card.json").write_text(json.dumps(card))


def _card_lists_a_missing_file(root: Path) -> None:
    card = json.loads((root / "card.json").read_text())
    card["files"]["decisions/split=val/kind=bid/part-00009.parquet"] = "0" * 64
    (root / "card.json").write_text(json.dumps(card))


@pytest.mark.parametrize(
    ("tamper", "expect"),
    [
        (_copy_deals, "is repeated"),
        (_card(seed_ranges=[[SEEDS[0], SEEDS[0] + 1]]), "seed_ranges"),
        (_card_rules, "rules differ from the card"),
        (_card_lists_a_missing_file, "does not exist"),
        (lambda root: (root / "MANIFEST.sha256").unlink(), "missing"),
        (lambda root: (root / "card.json").write_text("{"), "card.json"),
    ],
)
def test_check_finds_more_dataset_level_problems(
    rows: Any, tmp_path: Path, tamper: Any, expect: str
) -> None:
    root = write_dataset(tmp_path / "ds", *rows)
    tamper(root)
    report = check_paths([root])
    assert not report.ok
    assert expect in _messages(report)


def test_check_finds_a_deal_that_does_not_replay(rows: Any, tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "ds", *rows)
    path = sorted((root / "deals").rglob("*.parquet"))[0]
    t = pq.read_table(path)
    data = t.to_pylist()
    # The last trick's two cards are played by different seats: repeating the first one
    # puts the wrong seat to act (swapping two moves can still be a legal hand).
    data[0]["actions"][-1] = data[0]["actions"][-2]
    pq.write_table(pa.Table.from_pylist(data, schema=t.schema), path)
    assert "does not replay" in _messages(check_paths([root]))


def test_check_rejects_human_rows_in_generated(rows: Any, tmp_path: Path) -> None:
    d = next(x for x in rows[1] if x.split == "train" and x.kind == "play")
    human = d.model_copy(
        update={
            "source": "human",
            "line": "final",
            "actor": "Dad",
            "split": None,
            "deal_seed": None,
            "deal_id": "abc",
            "decision_id": S.make_decision_id("abc", "final", 0, d.at),
        }
    )
    S.DecisionRow.model_validate(human.model_dump())
    write_table("decisions", [human], tmp_path / "generated/x/v1/decisions/part.parquet")
    assert "human decision in a generated dataset" in _messages(check_paths([tmp_path]))


# ---------------------------------------------------------------------- raw hand logs
@pytest.fixture(scope="module")
def hand_logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("logs")
    g = WebGame(seed=3, samples=10, bot="heuristic", hand_log=HandLog(folder, names=True))
    g.set_player("Dad")
    for i in range(3):
        if i:
            g.new_hand()
        while not g._is_done(g.state):
            g.act(g.tracker.legal_moves()[0])
    g.new_hand()
    g.act(g.tracker.legal_moves()[0])
    g.close_hand_log()  # an abandoned hand too
    return folder


def test_check_passes_hand_logs(hand_logs: Path) -> None:
    report = check_paths([hand_logs])
    assert report.ok, _messages(report)
    assert report.counts["raw_hands"] == 4


def test_check_finds_bad_hand_records(hand_logs: Path, tmp_path: Path) -> None:
    recs = [json.loads(x) for f in hand_logs.glob("*.jsonl") for x in f.read_text().splitlines()]
    good = recs[0]
    illegal = json.loads(json.dumps(good))
    illegal["actions"][5] = illegal["actions"][6]
    bad = [
        "{not json",
        json.dumps({k: v for k, v in good.items() if k != "seat"}),
        json.dumps({**good, "status": "lost"}),
        json.dumps({**good, "surprise": 1}),
        json.dumps(illegal),
    ]
    (tmp_path / "bad.jsonl").write_text("\n".join(bad) + "\n")
    report = check_paths([tmp_path / "bad.jsonl"])
    assert report.counts["issues"] == len(bad)
    msgs = _messages(report)
    assert "not JSON" in msgs and "seat" in msgs and "does not rebuild" in msgs


def test_schema_1_record_without_coach_reviews_passes(hand_logs: Path) -> None:
    rec = json.loads(next(hand_logs.glob("*.jsonl")).read_text().splitlines()[0])
    old = {k: v for k, v in rec.items() if k not in ("coach_reviews", "environment")}
    S.RawHandRecord.model_validate({**old, "schema": 1})
    with pytest.raises(ValidationError):
        S.RawHandRecord.model_validate({**old, "schema": 2})


def test_cli_exit_codes(
    hand_logs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["data", "check", str(hand_logs)])
    assert "OK" in capsys.readouterr().out
    (tmp_path / "bad.jsonl").write_text("{oops\n")
    with pytest.raises(SystemExit) as exc:
        main(["data", "check", str(tmp_path / "bad.jsonl")])
    assert exc.value.code == 1
    assert "not JSON" in capsys.readouterr().out


def test_game_for_default_rules() -> None:
    assert game_for("two_handed", {}).config.tricks_to_make == 7
