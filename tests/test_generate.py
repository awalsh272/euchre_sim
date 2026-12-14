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


def test_a_broken_done_marker_is_played_again(tmp_path: Path) -> None:
    cfg = _cfg(chunk=2)
    seeds = range(SEED, SEED + 4)
    folder = generate(tmp_path, cfg, seeds, progress=False)
    work = folder.parent / "_work" / "v1"
    marker = sorted(work.glob("*/done.json"))[0]
    marker.write_text('{"seeds": [1000000, ')  # a crash while the marker was written
    with pytest.raises(ValueError, match=r"unreadable done\.json"):
        assemble(folder)
    assert not (folder / "card.json").exists()
    generate(tmp_path, cfg, seeds, progress=False)  # replays that chunk only
    assert json.loads(marker.read_text())["seeds"] == [SEED, SEED + 1]
    assert not list(work.glob("*/done.json.tmp"))
    assemble(folder)
    assert check_paths([folder]).ok


def test_chunks_from_the_older_generator_count_as_done(tmp_path: Path) -> None:
    """Markers the generator wrote before the atomic write (v1's, and D2's first chunks)."""
    cfg = _cfg(chunk=2)
    seeds = range(SEED, SEED + 4)
    folder = generate(tmp_path, cfg, seeds, progress=False)
    work = folder.parent / "_work" / "v1"
    old = [  # as the old code wrote them: in place, v1 without "reused"
        {"seeds": [SEED, SEED + 1], "deals": 2, "decisions": 51, "labelled": 36,
         "reference": 2, "wall_s": 6.7, "cpu_s": 6.7, "label_s": 5.6, "reference_s": 1.1},
        {"seeds": [SEED + 2, SEED + 3], "deals": 2, "decisions": 51, "labelled": 39,
         "reference": 2, "reused": "/elsewhere/_work/v0/001000002-001000003", "wall_s": 11.5,
         "cpu_s": 10.7, "bid_label_s": 9.3, "reference_s": 2.2},
    ]  # fmt: skip
    markers = sorted(work.glob("*/done.json"))
    for marker, d in zip(markers, old, strict=True):
        marker.write_text(json.dumps(d), encoding="utf-8")
    stamp = {p: p.stat().st_mtime_ns for p in markers}
    generate(tmp_path, cfg, seeds, progress=False)  # nothing replayed
    assert {p: p.stat().st_mtime_ns for p in markers} == stamp
    generate(tmp_path, cfg, range(SEED, SEED + 6), progress=False)  # extended: same cuts
    assert {p: p.stat().st_mtime_ns for p in markers} == stamp
    assemble(folder)
    card = S.DatasetCard.model_validate_json((folder / "card.json").read_text())
    assert card.seed_ranges == [(SEED, SEED + 5)]
    assert card.timings["reused_chunks"] == 1


def test_overlapping_chunks_are_refused(tmp_path: Path) -> None:
    cfg = _cfg(chunk=2)
    folder = generate(tmp_path, cfg, range(SEED, SEED + 4), progress=False)
    # The same config over a shifted seed list cuts other chunks: 1000001-1000002 holds
    # deals the first run's chunks already have.
    generate(tmp_path, cfg, range(SEED + 1, SEED + 3), progress=False)
    with pytest.raises(ValueError, match="overlap"):
        assemble(folder)


def test_one_writer_per_version(tmp_path: Path) -> None:
    fcntl = pytest.importorskip("fcntl")
    cfg = _cfg(chunk=2)
    work = tmp_path / "2h-test" / "_work" / "v1"
    work.mkdir(parents=True)
    with (work / ".lock").open("a") as other:  # another run holds the version
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="in use"):
            generate(tmp_path, cfg, range(SEED, SEED + 2), progress=False)
        with pytest.raises(RuntimeError, match="in use"):
            assemble(tmp_path / "2h-test" / "v1")
        fcntl.flock(other, fcntl.LOCK_UN)
    assert not list(work.glob("*/done.json"))
    generate(tmp_path, cfg, range(SEED, SEED + 2), progress=False)  # free again
    assert len(list(work.glob("*/done.json"))) == 1


BIDS = {"bid_n_worlds": 16}
LABELS = ("action", "legal", "ev", "ev_se", "tricks", "p_make", "pimc_action", "value",
          "ev_lost", "grade", "label_seed", "worlds", "pass_mode", "suit_rule")  # fmt: skip


def test_bids_are_labelled_without_changing_the_play() -> None:
    plain = generate_deal(SEED, _cfg())
    a = generate_deal(SEED, _cfg(**BIDS))
    assert a[0].actions == plain[0].actions, "bid labels draw no policy randomness"
    bids = [r for r in a[1] if r.kind == "bid" and not r.forced]
    assert bids
    for r in a[1]:
        assert (r.ev is not None) == (not r.forced)
    for r in bids:
        assert r.worlds == "uniform" and r.pass_mode == "heuristic" and r.n_worlds == 16
        assert r.label_seed == label_seed(SEED, r.at)
        assert all(0 <= t <= 12 for t in r.tricks) and all(0 <= p <= 1 for p in r.p_make)
        assert r.value == max(r.ev) and r.ev_lost >= 0
    plays = [(r.at, r.ev) for r in plain[1] if r.ev is not None]
    assert plays == [(r.at, r.ev) for r in a[1] if r.kind == "play" and r.ev is not None]


def test_reusing_a_version_labels_only_its_bids(tmp_path: Path) -> None:
    v1 = generate(tmp_path, _cfg(chunk=3), range(SEED, SEED + 6), progress=False)
    with pytest.raises(ValueError, match="differently"):
        generate(tmp_path, GenConfig("2h-test", "bad", **{**FAST, **BIDS, "chunk": 3,
                                                          "epsilon": 0.2}),
                 range(SEED, SEED + 6), progress=False, reuse="v1")  # fmt: skip
    cfg = GenConfig("2h-test", "v2", **{**FAST, **BIDS, "chunk": 3})  # type: ignore[arg-type]
    v2 = generate(tmp_path, cfg, range(SEED, SEED + 9), progress=False, reuse="v1")
    done = [json.loads(p.read_text()) for p in sorted((tmp_path / "2h-test/_work/v2").glob(
        "*/done.json"))]  # fmt: skip
    assert [bool(d["reused"]) for d in done] == [True, True, False]
    import pyarrow.parquet as pq

    work = tmp_path / "2h-test/_work/v2"
    rows = [S.from_arrow_row("decisions", r) for c in sorted(work.glob("0*"))
            for r in pq.read_table(c / "decisions.parquet").to_pylist()]  # fmt: skip
    for seed in (SEED + 1, SEED + 7):  # reused and fresh: the same rows either way
        _, fresh, _, _ = generate_deal(seed, cfg)
        got = [r for r in rows if r.deal_seed == seed]
        assert [r.decision_id for r in got] == [r.decision_id for r in fresh]
        for x, y in zip(got, fresh, strict=True):
            assert {k: getattr(x, k) for k in LABELS} == {k: getattr(y, k) for k in LABELS}

    assemble(v2, parent="2h-test/v1")
    report = check_paths([v2])
    assert report.ok, report.summary()
    card = S.DatasetCard.model_validate_json((v2 / "card.json").read_text())
    assert card.labels["bid"]["n_worlds"] == 16 and card.timings["reused_chunks"] == 2
    assert card.label_stats["labelled_bids"] > 0
    assert not any("unlabelled" in b for b in card.known_biases)
    assert "Unforced bids are labelled" in (v2 / "README.md").read_text()
    assert len(list((v1.parent / "_work" / "v1").glob("*/done.json"))) == 2  # untouched
