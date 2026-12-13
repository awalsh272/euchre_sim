from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from cardsim.data import schemas as S
from cardsim.data.check import check_paths
from cardsim.data.generate import GenConfig, assemble, generate, generate_deal, label_seed
from cardsim.storage import LocalStore, push_folder

SEED = 1_000_000
FAST = {"n_worlds": 16, "ref_n_worlds": 24}


def _cfg(**kw: object) -> GenConfig:
    return GenConfig("2h-test", "v1", **{**FAST, **kw})  # type: ignore[arg-type]


def test_a_deal_is_labelled_and_deterministic() -> None:
    cfg = _cfg()
    a = generate_deal(SEED, cfg)
    b = generate_deal(SEED, cfg)
    assert a[0].actions == b[0].actions
    labelled = [r for r in a[1] if r.ev is not None]
    assert labelled, "plays with a choice are labelled"
    assert [r.ev for r in labelled] == [r.ev for r in b[1] if r.ev is not None]
    for r in a[1]:
        assert (r.ev is not None) == (r.kind == "play" and not r.forced)
        assert r.label_seed in (None, label_seed(SEED, r.at))
        assert r.policy == a[0].policy[r.seat]


def test_the_pimc_seat_plays_its_label_without_exploration() -> None:
    cfg = _cfg(epsilon=0.0, mix={"pimc-vs-pimc": 1.0})
    _, rows, _, _ = generate_deal(SEED + 1, cfg)
    labelled = [r for r in rows if r.ev is not None]
    assert labelled
    assert all(r.action == r.pimc_action and r.grade == "best" for r in labelled)


def test_reserved_seeds_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reserved"):
        generate(tmp_path, _cfg(), range(9_990, 10_010), progress=False)


def test_generate_resume_assemble_check_push(tmp_path: Path) -> None:
    cfg = _cfg(chunk=3)
    seeds = range(SEED, SEED + 6)
    folder = generate(tmp_path, cfg, seeds, progress=False)
    work = folder.parent / "_work" / "v1"
    stamp = {p: p.stat().st_mtime_ns for p in work.glob("*/done.json")}
    assert len(stamp) == 2
    generate(tmp_path, cfg, seeds, progress=False)  # resumes: nothing to redo
    assert {p: p.stat().st_mtime_ns for p in work.glob("*/done.json")} == stamp
    with pytest.raises(ValueError, match="another config"):
        generate(tmp_path, _cfg(chunk=3, epsilon=0.2), seeds, progress=False)

    assemble(folder)
    report = check_paths([folder])
    assert report.ok, report.summary()
    card = S.DatasetCard.model_validate_json((folder / "card.json").read_text())
    assert sum(card.counts.deals.values()) == 6
    assert card.seed_ranges == [(SEED, SEED + 5)]
    assert not list(folder.glob("_*")), "work files stay outside the version folder"
    with pytest.raises(ValueError, match="immutable"):
        assemble(folder)
    (work / "config.json").unlink()
    with pytest.raises(ValueError, match="immutable"):
        generate(tmp_path, cfg, seeds, progress=False)

    store = LocalStore(tmp_path / "bucket")
    keys = push_folder(store, folder, "generated/2h-test/v1")
    assert keys[-2:] == ["generated/2h-test/v1/MANIFEST.sha256", "generated/2h-test/v1/card.json"]
    assert push_folder(store, folder, "generated/2h-test/v1") == []  # already there
    readme = folder / "README.md"
    readme.write_text(readme.read_text() + "edited\n")
    with pytest.raises(FileExistsError, match="immutable"):
        push_folder(store, folder, "generated/2h-test/v1")
    assert json.loads(store.get("generated/2h-test/v1/card.json"))["dataset"] == "2h-test"


def test_a_failing_chunk_does_not_stop_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cardsim.data.generate as G

    real = G.generate_deal

    def flaky(seed: int, cfg: GenConfig, **kw: object) -> object:
        if seed == SEED + 1:
            raise ValueError("boom")
        return real(seed, cfg, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(G, "generate_deal", flaky)
    cfg = _cfg(chunk=2)
    with pytest.raises(
        RuntimeError, match=r"(?s)1 chunk\(s\) failed.*deal 1000001: ValueError: boom"
    ):
        generate(tmp_path, cfg, range(SEED, SEED + 6), progress=False)
    work = tmp_path / "2h-test" / "_work" / "v1"
    assert len(list(work.glob("*/done.json"))) == 2  # the other chunks finished
    monkeypatch.setattr(G, "generate_deal", real)
    generate(tmp_path, cfg, range(SEED, SEED + 6), progress=False)  # a rerun retries it
    assert len(list(work.glob("*/done.json"))) == 3
