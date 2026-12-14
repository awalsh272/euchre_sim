"""Dataset quality: old-format chunks, atomic assemble, profile, drift, push gate, provenance."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

import pyarrow.parquet as pq

from cardsim.cli import main
from cardsim.data import profile as P
from cardsim.data import schemas as S
from cardsim.data.check import check_against, check_paths
from cardsim.data.generate import GenConfig, assemble, generate

SEED = 1_000_000
# Two test-split deals (so the gate has reference labels) and two others; chunks of two.
TEST_SEEDS = [s for s in range(SEED, SEED + 400) if S.split_for("two_handed", s) == "test"][:2]
SEEDS = sorted([SEED, SEED + 1, *TEST_SEEDS])
CFG = {"n_worlds": 12, "ref_n_worlds": 16, "bid_n_worlds": 8, "chunk": 2}


def _old_format(chunk: Path) -> None:
    """Rewrite a chunk as the generator before this change wrote it (v1, D2's chunks)."""
    deals = pq.read_table(chunk / "deals.parquet")
    pq.write_table(deals.drop_columns(["raw_sha256"]), chunk / "deals.parquet")
    done = json.loads((chunk / "done.json").read_text())
    del done["provenance"]
    (chunk / "done.json").write_text(json.dumps(done))


@pytest.fixture(scope="module")
def chunks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A version's finished chunks, the first in the old format (assembled per test)."""
    root = tmp_path_factory.mktemp("datasets")
    cfg = GenConfig("2h-test", "v1", **CFG)  # type: ignore[arg-type]
    folder = generate(root, cfg, SEEDS, progress=False)
    work = folder.parent / "_work" / "v1"
    first = sorted(work.glob("0*"))[0]
    assert "provenance" in json.loads((first / "done.json").read_text())
    _old_format(first)
    return root


@pytest.fixture
def version(chunks: Path, tmp_path: Path) -> Path:
    root = tmp_path / "datasets"
    shutil.copytree(chunks, root)
    folder = root / "2h-test" / "v1"
    assemble(folder)
    return folder


def test_old_and_new_chunks_assemble_and_check(version: Path) -> None:
    report = check_paths([version])
    assert report.ok, [str(i) for i in report.issues]
    deals = [r for f in sorted((version / "deals").rglob("*.parquet"))
             for r in pq.read_table(f).to_pylist()]  # fmt: skip
    assert len(deals) == 4 and all(d["raw_sha256"] is None for d in deals)
    card = S.DatasetCard.model_validate_json((version / "card.json").read_text())
    prov = card.provenance
    assert prov is not None and prov["assemble"]["python"] and prov["assemble"]["uv_lock_sha256"]
    assert set(prov["assemble"]["packages"]) >= {"numpy", "pyarrow", "numba"}
    assert len(prov["generate"]) == 1  # the old chunk recorded none
    assert prov["row_git_sha"] == sorted({d["git_sha"] for d in deals if d["git_sha"]})
    assert "**Code:** assembled by" in (version / "README.md").read_text()
    assert "profile.json" in (version / "MANIFEST.sha256").read_text()
    assert not (version.parent / "_work" / "v1" / "_assembling").exists()


def test_a_card_without_provenance_still_validates(version: Path) -> None:
    card = json.loads((version / "card.json").read_text())
    del card["provenance"]
    S.DatasetCard.model_validate(card)


def test_assemble_is_all_or_nothing(
    chunks: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cardsim.data.generate as G

    root = tmp_path / "datasets"
    shutil.copytree(chunks, root)
    folder = root / "2h-test" / "v1"

    def crash(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(G, "profile_dataset", crash)  # fails after the tables and card
    with pytest.raises(OSError, match="disk full"):
        assemble(folder)
    assert not folder.exists()  # no half-built version
    assert not (folder.parent / "_work" / "v1" / "_assembling").exists()
    monkeypatch.undo()
    folder.mkdir()
    (folder / "part-00000.parquet").write_bytes(b"left by older code")
    with pytest.raises(ValueError, match=r"no card\.json"):
        assemble(folder)
    shutil.rmtree(folder)
    folder.mkdir()  # an empty folder is fine
    assemble(folder)
    assert check_paths([folder]).ok


def test_profile(version: Path) -> None:
    prof = json.loads((version / "profile.json").read_text())
    assert prof == json.loads(json.dumps(P.profile_dataset(version)))  # deterministic
    assert prof["deals"]["n"] == 4 and prof["deals"]["by_split"]["test"] == 2
    assert set(prof["groups"]) == {"play", "bid/heuristic"}  # bids profiled apart
    play = prof["groups"]["play"]
    assert play["labelled"] == play["unforced"] > 0
    assert play["value"]["min"] <= play["value"]["p50"] <= play["value"]["max"]
    assert sum(g["n"] for g in play["grade"].values()) == play["labelled"]
    assert sum(p["n"] for p in play["ev_lost_by_policy"].values()) == play["labelled"]
    gate = prof["gate"]["by_group"]["play"]
    assert gate["n"] > 0 and 0 <= gate["agreement"] <= 1 and gate["regret"]["mean"] >= 0
    assert "deals" in P.summary(prof) and "gate play" in P.summary(prof)


def test_check_verifies_the_profile(version: Path) -> None:
    path = version / "profile.json"
    prof = json.loads(path.read_text())
    prof["groups"]["play"]["value"]["mean"] += 0.5
    path.write_text(json.dumps(prof))
    report = check_paths([version])
    assert any("not the profile of the tables" in i.message for i in report.issues)
    # an older version has none: data profile adds it; the manifest need not list it
    path.unlink()
    assert any("no profile.json" in n for n in check_paths([version]).notes)
    main(["data", "profile", str(version)])
    report = check_paths([version])
    assert report.ok, [str(i) for i in report.issues]


def test_drift_against_another_version(
    version: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    same = check_against(version, version)
    assert same.ok and same.counts["drift_checks"] == 1
    assert any("too few rows" in n for n in same.notes)  # four deals: nothing compared
    monkeypatch.setattr(P, "MIN_N", 1)
    assert check_against(version, version).ok
    base = json.loads((version / "profile.json").read_text())
    other = copy.deepcopy(base)
    other["groups"]["play"]["value"]["mean"] += 0.2
    other["groups"]["play"]["ev_lost"]["mean"] += 0.005  # within tolerance
    del other["groups"]["bid/heuristic"]  # like v1: no bid labels
    path = tmp_path / "other.json"
    path.write_text(json.dumps(other))
    report = check_against(version, path)
    assert [i.where for i in report.issues] == ["groups.play.value.mean"]
    assert any("only in the new version" in n for n in report.notes)
    with pytest.raises(SystemExit):
        main(["data", "check", str(version), "--against", str(path)])
    breaches, _ = P.compare_profiles(base, other, {"value_mean": 1.0})
    assert not breaches


def test_push_runs_the_check_first(version: Path, tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    (version / "README.md").write_text("edited after assembly\n")  # breaks the manifest
    with pytest.raises(SystemExit, match="fails data check"):
        main(["data", "push", str(version), "--to", str(bucket)])
    assert not list(bucket.rglob("*")) if bucket.exists() else True
    main(["data", "push", str(version), "--to", str(bucket), "--skip-check"])
    pushed = bucket / "generated" / "2h-test" / "v1"
    record = json.loads((pushed / "push.json").read_text())
    assert record["skip_check"] is True and record["check"] is None
    assert (pushed / "card.json").exists()


def test_push_records_a_passing_check(version: Path, tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    main(["data", "push", str(version), "--to", str(bucket)])
    record = json.loads((bucket / "generated/2h-test/v1/push.json").read_text())
    assert record["checked"] and record["check"].startswith("OK")
    assert check_paths([version]).ok  # push.json beside the card is allowed
    main(["data", "push", str(version), "--to", str(bucket)])  # a rerun resumes (same bytes)
