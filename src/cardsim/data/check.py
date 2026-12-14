"""Check data files against schema 1: raw hand logs, dataset tables and dataset cards.

``cardsim data check PATHS`` runs :func:`check_paths`. What it checks:

* **Raw hand logs** (``*.jsonl``): every line is JSON and a valid
  :class:`~cardsim.data.schemas.RawHandRecord` (schema 1 or 2, both variants), and the
  hand rebuilds (:func:`cardsim.analysis.hand_logs.rebuild`: legal actions in turn, the
  human's view matching the true deal).
* **Tables** (``*.parquet`` under a ``deals``, ``decisions`` or ``reference`` folder):
  every row is valid (types and the row invariants of
  :mod:`cardsim.data.schemas`: ``action`` in ``legal``, label lists aligned with
  ``legal``, finite EVs within the variant's bound, ``ev_se >= 0``,
  ``value == max(ev)``...), every deal replays (and its outcome is the game's), every
  ``selfplay`` or ``final`` decision matches its deal replayed to ``at`` (seat, legal
  moves and names, the move made, kind, round, trick and the infoset), ids are unique,
  each deal is in one split, Hive folders (``split=``, ``kind=``, ``variant=``) match
  the rows and no human row sits under a ``generated`` folder.
* **Datasets** (a folder with ``card.json``): the tables as above, plus the card
  (:class:`~cardsim.data.schemas.DatasetCard`), its file hashes and
  ``MANIFEST.sha256``, its counts against the rows, its gate (unforced test decisions),
  reference rows (test decisions, aligned with ``legal``) and no human rows at all. The
  overlap of ``infoset_key`` between splits is reported, not failed. A ``profile.json``
  (:mod:`cardsim.data.profile`) must equal the profile computed from the tables; it
  may be missing from ``MANIFEST.sha256`` (``data profile`` adds it to versions
  assembled before profiles existed), as may ``push.json`` (the record ``data push``
  writes).
* **Drift** (:func:`check_against`, ``data check VERSION --against OTHER``): the
  version's profile against another's, within :data:`cardsim.data.profile.TOLERANCES`.

Problems are collected, not raised, so one run lists them all.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import ValidationError

from cardsim.data import schemas as S
from cardsim.data.replay import decision_context, infoset_from_state, legal_moves, replay_deal

__all__ = [
    "UNLISTED_OK",
    "CheckReport",
    "Issue",
    "check_against",
    "check_dataset",
    "check_paths",
    "check_raw",
    "check_tables",
]

MAX_ISSUES_PER_FILE = 200
"""int: Stop listing problems in one file after this many (the count goes on)."""

UNLISTED_OK = ("profile.json", "push.json")
"""tuple of str: Files a version folder may hold without ``MANIFEST.sha256`` listing
them: the profile (checked against the tables instead) and the push record."""


@dataclass
class Issue:
    """One problem found.

    Attributes
    ----------
    path : str
        The file (or folder).
    where : str
        Line, row or field (``""`` for the whole file).
    message : str
        What is wrong.
    """

    path: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}{':' + self.where if self.where else ''}: {self.message}"


@dataclass
class CheckReport:
    """What a check found.

    Attributes
    ----------
    issues : list of Issue
        Problems (listed up to :data:`MAX_ISSUES_PER_FILE` per file).
    counts : Counter
        What was checked: ``raw_records``, ``raw_hands``, ``deals``, ``decisions``,
        ``reference``, ``datasets``, ``files``, and ``issues`` (all of them, listed or
        not).
    notes : list of str
        Findings that are not failures (e.g. infoset overlap between splits).
    """

    issues: list[Issue] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """bool: Nothing failed."""
        return self.counts["issues"] == 0

    def add(self, path: Path | str, where: str, message: str) -> None:
        """Record a problem (listed if its file has not hit the cap)."""
        self.counts["issues"] += 1
        key = f"issues:{path}"
        self.counts[key] += 1
        if self.counts[key] <= MAX_ISSUES_PER_FILE:
            self.issues.append(Issue(str(path), where, message))

    def summary(self) -> str:
        """Return a one-paragraph summary of the counts."""
        keys = ("files", "raw_records", "raw_hands", "datasets", "deals", "decisions",
                "reference")  # fmt: skip
        parts = [f"{self.counts[k]} {k.replace('_', ' ')}" for k in keys if self.counts[k]]
        verdict = "OK" if self.ok else f"{self.counts['issues']} problem(s)"
        return f"{verdict}: checked {', '.join(parts) or 'nothing'}"


def _error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        e = exc.errors()[0]
        loc = ".".join(str(x) for x in e["loc"])
        more = f" (+{exc.error_count() - 1} more)" if exc.error_count() > 1 else ""
        return f"{loc + ': ' if loc else ''}{e['msg']}{more}"
    return str(exc)


# ---------------------------------------------------------------------- raw hand logs
def check_raw(paths: Iterable[Path], report: CheckReport | None = None) -> CheckReport:
    """Check raw hand-log files.

    Parameters
    ----------
    paths : iterable of Path
        ``.jsonl`` files.
    report : CheckReport, optional
        Add to this report.

    Returns
    -------
    CheckReport
        The report.
    """
    from cardsim.analysis.hand_logs import rebuild

    report = report or CheckReport()
    hands: set[str] = set()
    for path in paths:
        report.counts["files"] += 1
        with path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                where = f"line {n}"
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    report.add(path, where, f"not JSON ({exc.msg})")
                    continue
                report.counts["raw_records"] += 1
                try:
                    S.RawHandRecord.model_validate(rec)
                except ValidationError as exc:
                    report.add(path, where, _error(exc))
                    continue
                hands.add(rec["hand_id"])
                try:
                    rebuild(rec)
                except Exception as exc:  # any failure to replay is a finding
                    report.add(path, where, f"does not rebuild: {exc}")
    report.counts["raw_hands"] += len(hands)
    return report


# ---------------------------------------------------------------------- tables
def _table_of(path: Path) -> str | None:
    for part in reversed(path.parts[:-1]):
        if part in S.TABLES:
            return part
    return None


def _hive(path: Path) -> dict[str, str]:
    return dict(p.split("=", 1) for p in path.parts[:-1] if "=" in p)


def _rows(path: Path, report: CheckReport) -> Iterable[dict[str, Any]]:
    try:
        pf = pq.ParquetFile(path)
    except Exception as exc:
        report.add(path, "", f"not a Parquet file ({exc})")
        return
    for batch in pf.iter_batches(batch_size=4096):
        yield from batch.to_pylist()


@dataclass
class _Tables:
    """What a set of table files holds, kept small enough for millions of rows."""

    deals: dict[str, S.DealRow] = field(default_factory=dict)
    decisions: dict[str, tuple[str | None, str, bool, int, str]] = field(default_factory=dict)
    # decision_id -> (split, kind, forced, n legal, source)
    infosets: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    counts: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    reference: int = 0
    humans: int = 0


def _check_deal(path: Path, where: str, row: S.DealRow, report: CheckReport) -> bool | None:
    try:
        game, states = replay_deal(row.variant, row.rules, row.deal, row.actions)
    except Exception as exc:
        report.add(path, where, f"deal {row.deal_id} does not replay: {exc}")
        return None
    end = states[-1]
    if row.complete != bool(game.is_terminal(end)):
        verb = "do not end" if row.complete else "end"
        report.add(path, where, f"deal {row.deal_id}: complete={row.complete} but the actions "
                                f"{verb} the hand")  # fmt: skip
    elif row.complete:
        points = [float(x) for x in game.returns(end)]
        if not all(math.isclose(a, b) for a, b in zip(points, row.points or [], strict=True)):
            report.add(path, where, f"deal {row.deal_id}: points {row.points} are not {points}")
        if list(row.tricks or []) != [int(x) for x in end.tricks_won]:
            report.add(path, where, f"deal {row.deal_id}: tricks {row.tricks} are not "
                                    f"{list(end.tricks_won)}")  # fmt: skip
    return True


def _check_decision(
    path: Path, where: str, row: S.DecisionRow, deal: S.DealRow, replayed: list[Any] | None,
    report: CheckReport,
) -> None:  # fmt: skip
    if deal.variant != row.variant or deal.source != row.source:
        report.add(path, where, "variant or source differs from its deal")
    if row.split != deal.split or row.deal_seed != deal.deal_seed:
        report.add(path, where, "split or deal_seed differs from its deal")
    if row.line not in ("selfplay", "final") or replayed is None:
        return  # other human lines are not the deal's actions
    game, states = replayed
    if row.at >= len(deal.actions):
        report.add(path, where, f"at={row.at} is past the deal's {len(deal.actions)} actions")
        return
    state = states[row.at]
    seat, action = deal.actions[row.at]
    if (row.seat, row.action) != (seat, action):
        report.add(path, where, f"seat/action ({row.seat}, {row.action}) are not the deal's "
                                f"({seat}, {action}) at {row.at}")  # fmt: skip
    if deal.policy[row.seat] != row.policy:
        want = deal.policy[row.seat]
        report.add(path, where, f"policy {row.policy!r} is not the deal's {want!r}")
    legal, names = legal_moves(game, state)
    if (legal, names) != (row.legal, row.legal_names):
        report.add(path, where, "legal moves are not the replayed position's")
    ctx = decision_context(row.variant, state)
    if (ctx["kind"], ctx["round"], ctx["trick"]) != (row.kind, row.round, row.trick):
        report.add(path, where, f"kind/round/trick are not the replayed position's {ctx}")
    if infoset_from_state(row.variant, game, state, row.seat) != row.infoset:
        report.add(path, where, "infoset is not the one derived from the replayed position")


def check_tables(
    paths: Iterable[Path], report: CheckReport | None = None, *, in_dataset: bool = False
) -> tuple[CheckReport, _Tables]:
    """Check Parquet files of the ``deals``, ``decisions`` and ``reference`` tables.

    Deals are read first, so every decision can be replayed from its deal.

    Parameters
    ----------
    paths : iterable of Path
        ``.parquet`` files, each under a folder named for its table.
    report : CheckReport, optional
        Add to this report.
    in_dataset : bool, default False
        The files are one generated dataset (no human rows allowed at all).

    Returns
    -------
    tuple
        ``(report, tables)``: the report, and a summary of what was read (for the
        dataset checks).
    """
    report = report or CheckReport()
    t = _Tables()
    by_table: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(paths):
        name = _table_of(p)
        if name is None:
            report.add(p, "", "not under a deals, decisions or reference folder")
            continue
        by_table[name].append(p)
    bad_deals: set[str] = set()

    @lru_cache(maxsize=64)  # decisions come grouped by deal; replay each once
    def replayed(deal_id: str) -> list[Any] | None:
        d = t.deals[deal_id]
        try:
            return list(replay_deal(d.variant, d.rules, d.deal, d.actions))
        except ValueError:
            return None

    for path in by_table["deals"]:
        report.counts["files"] += 1
        hive = _hive(path)
        for i, values in enumerate(_rows(path, report)):
            where = f"row {i}"
            report.counts["deals"] += 1
            try:
                row = S.from_arrow_row("deals", values)
            except (ValidationError, ValueError) as exc:
                report.add(path, where, _error(exc))
                continue
            if row.deal_id in t.deals:
                report.add(path, where, f"deal_id {row.deal_id} is repeated")
                continue
            if "split" in hive and hive["split"] != str(row.split):
                report.add(path, where, f"split {row.split} is under split={hive['split']}")
            if "variant" in hive and hive["variant"] != row.variant:
                report.add(path, where, f"variant {row.variant} is under variant={hive['variant']}")
            if row.source == "human" and (in_dataset or "generated" in path.parts):
                report.add(path, where, "a human deal in a generated dataset")
            t.deals[row.deal_id] = row
            t.counts["deals"][str(row.split)] += 1
            if _check_deal(path, where, row, report) is None:
                bad_deals.add(row.deal_id)
    for path in by_table["decisions"]:
        report.counts["files"] += 1
        hive = _hive(path)
        for i, values in enumerate(_rows(path, report)):
            where = f"row {i}"
            report.counts["decisions"] += 1
            try:
                row = S.from_arrow_row("decisions", values)
            except (ValidationError, ValueError) as exc:
                report.add(path, where, _error(exc))
                continue
            if row.decision_id in t.decisions:
                report.add(path, where, f"decision_id {row.decision_id[:12]} is repeated")
                continue
            if "split" in hive and hive["split"] != str(row.split):
                report.add(path, where, f"split {row.split} is under split={hive['split']}")
            if "kind" in hive and hive["kind"] != row.kind:
                report.add(path, where, f"kind {row.kind} is under kind={hive['kind']}")
            if "variant" in hive and hive["variant"] != row.variant:
                report.add(path, where, f"variant {row.variant} is under variant={hive['variant']}")
            if row.source == "human":
                t.humans += 1
                if in_dataset or "generated" in path.parts:
                    report.add(path, where, "a human decision in a generated dataset")
            t.decisions[row.decision_id] = (row.split, row.kind, row.forced, len(row.legal),
                                            row.source)  # fmt: skip
            t.infosets[str(row.split)].add(row.infoset_key)
            t.counts["decisions"][f"{row.split}/{row.kind}"] += 1
            if not row.forced:
                t.counts["unforced"][f"{row.split}/{row.kind}"] += 1
            deal = t.deals.get(row.deal_id)
            if deal is None:
                if by_table["deals"]:
                    report.add(path, where, f"deal {row.deal_id} is not in the deals table")
                continue
            rep = None if row.deal_id in bad_deals else replayed(row.deal_id)
            _check_decision(path, where, row, deal, rep, report)
    for path in by_table["reference"]:
        report.counts["files"] += 1
        for i, values in enumerate(_rows(path, report)):
            where = f"row {i}"
            report.counts["reference"] += 1
            try:
                ref = S.from_arrow_row("reference", values)
            except (ValidationError, ValueError) as exc:
                report.add(path, where, _error(exc))
                continue
            t.reference += 1
            dec = t.decisions.get(ref.decision_id)
            if dec is None:
                if by_table["decisions"]:
                    report.add(path, where, f"decision {ref.decision_id[:12]} is not in decisions")
                continue
            if dec[0] != "test":
                report.add(path, where, "a reference row for a decision not in test")
            if len(ref.ref_ev) != dec[3]:
                report.add(path, where, "ref_ev is not aligned with the decision's legal moves")
    splits = [s for s in S.SPLITS if t.infosets.get(s)]
    for a, b in ((x, y) for i, x in enumerate(splits) for y in splits[i + 1 :]):
        shared = len(t.infosets[a] & t.infosets[b])
        if shared:
            report.notes.append(f"{shared} infoset_key(s) appear in both {a} and {b} "
                                f"(e.g. opening bids; reported, not failed)")  # fmt: skip
    return report, t


# ---------------------------------------------------------------------- datasets
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_dataset(root: Path, report: CheckReport | None = None) -> CheckReport:
    """Check one generated dataset version (a folder with ``card.json``).

    Parameters
    ----------
    root : Path
        The version folder (``.../<dataset>/<version>``).
    report : CheckReport, optional
        Add to this report.

    Returns
    -------
    CheckReport
        The report.
    """
    report = report or CheckReport()
    report.counts["datasets"] += 1
    card_path = root / "card.json"
    try:
        card = S.DatasetCard.model_validate_json(card_path.read_text(encoding="utf-8"))
    except (ValidationError, OSError, ValueError) as exc:
        report.add(card_path, "", _error(exc))
        card = None
    files = sorted(root.rglob("*.parquet"))
    rel = {p.relative_to(root).as_posix(): p for p in files}
    _, t = check_tables(files, report, in_dataset=True)
    manifest = root / "MANIFEST.sha256"
    listed: dict[str, str] = {}
    if not manifest.exists():
        report.add(manifest, "", "missing")
    else:
        for n, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                digest, _, name = line.partition("  ")
                listed[name.strip()] = digest.strip()
                if not (root / name.strip()).is_file():
                    report.add(manifest, f"line {n}", f"{name.strip()} does not exist")
                elif _sha256_file(root / name.strip()) != digest.strip():
                    report.add(manifest, f"line {n}", f"{name.strip()}: SHA-256 differs")
        for p in sorted(root.rglob("*")):
            name = p.relative_to(root).as_posix()
            if p.is_file() and p != manifest and name not in listed and name not in UNLISTED_OK:
                report.add(manifest, "", f"{name} is not listed")
    _check_profile(root, card, report)
    if card is None:
        return report
    if card.variant not in S.N_ACTIONS:
        report.add(card_path, "variant", f"schema {S.SCHEMA_VERSION} has no {card.variant} tables")
    if card.infoset_version != S.INFOSET_VERSION.get(card.variant):
        report.add(card_path, "infoset_version", f"is not {S.INFOSET_VERSION.get(card.variant)}")
    for name, digest in card.files.items():
        if name not in rel:
            report.add(card_path, "files", f"{name} does not exist")
        elif listed.get(name, digest) != digest:
            report.add(card_path, "files", f"{name}: hash differs from MANIFEST.sha256")
    for name in rel:
        if name not in card.files:
            report.add(card_path, "files", f"{name} is not listed")
    for d in t.deals.values():
        if d.variant != card.variant or d.rules != card.rules:
            report.add(card_path, "", f"deal {d.deal_id}: variant or rules differ from the card")
            break
        if not any(a <= (d.deal_seed or -1) <= b for a, b in card.seed_ranges):
            report.add(card_path, "seed_ranges", f"deal seed {d.deal_seed} is outside them")
            break
    want = {
        "deals": {s: n for s, n in card.counts.deals.items() if n},
        "decisions": {f"{s}/{k}": n for s, ks in card.counts.decisions.items()
                      for k, n in ks.items() if n},
        "unforced": {f"{s}/{k}": n for s, ks in card.counts.unforced.items()
                     for k, n in ks.items() if n},
    }  # fmt: skip
    for key, expect in want.items():
        if expect != dict(t.counts[key]):
            report.add(card_path, f"counts.{key}", f"{expect} but the rows give "
                                                   f"{dict(t.counts[key])}")  # fmt: skip
    if card.counts.reference != t.reference:
        report.add(card_path, "counts.reference", f"{card.counts.reference} but {t.reference} rows")
    for did in card.gate:
        dec = t.decisions.get(did)
        if dec is None or dec[0] != "test" or dec[2]:
            report.add(card_path, "gate", f"{did[:12]} is not an unforced test decision")
            break
    return report


def _check_profile(root: Path, card: S.DatasetCard | None, report: CheckReport) -> None:
    """Check that a version's ``profile.json`` is the profile of its tables."""
    from cardsim.data.profile import PROFILE_VERSION, profile_dataset

    path = root / "profile.json"
    if not path.exists():
        report.notes.append(f"{root} has no profile.json (cardsim data profile {root})")
        return
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report.add(path, "", f"not JSON ({exc})")
        return
    if not isinstance(saved, dict) or saved.get("profile_version") != PROFILE_VERSION:
        report.notes.append(f"{path}: profile version {saved.get('profile_version')!r} is not "
                            f"{PROFILE_VERSION!r}, not verified")  # fmt: skip
        return
    try:
        fresh = profile_dataset(root, gate=card.gate if card is not None else [])
    except Exception as exc:  # unreadable tables are reported by the table checks
        report.add(path, "", f"cannot recompute the profile: {exc}")
        return
    if json.loads(json.dumps(fresh)) != saved:
        report.add(path, "", "is not the profile of the tables (recompute it: data profile)")


def check_against(root: str | Path, other: str | Path, report: CheckReport | None = None,
                  tolerances: dict[str, float] | None = None) -> CheckReport:  # fmt: skip
    """Compare a version's profile with another version's (drift).

    Parameters
    ----------
    root : str or Path
        The version checked (its ``profile.json``, else computed from its tables).
    other : str or Path
        The version compared with: a folder or a ``profile.json`` file.
    report : CheckReport, optional
        Add to this report.
    tolerances : dict, optional
        Overrides of :data:`cardsim.data.profile.TOLERANCES`.

    Returns
    -------
    CheckReport
        The report: one issue per statistic beyond its tolerance.
    """
    from cardsim.data.profile import compare_profiles, load_profile

    report = report or CheckReport()
    root, other = Path(root), Path(other)
    try:
        new, old = load_profile(root), load_profile(other)
    except Exception as exc:
        report.add(root, "against", f"cannot profile ({type(exc).__name__}: {exc})")
        return report
    breaches, notes = compare_profiles(new, old, tolerances)
    report.counts["drift_checks"] += 1
    for where, msg in breaches:
        report.add(root / "profile.json", where, f"drift against {other}: {msg}")
    report.notes += [f"against {other}: {n}" for n in notes]
    return report


# ---------------------------------------------------------------------- entry point
def check_paths(paths: Iterable[str | Path]) -> CheckReport:
    """Check files and folders: datasets, loose tables and raw hand logs.

    A folder is searched: each folder with a ``card.json`` is checked as a dataset;
    other ``.parquet`` files as tables (together, so decisions replay from deals);
    ``.jsonl`` files as raw hand logs.

    Parameters
    ----------
    paths : iterable of str or Path
        Files or folders.

    Returns
    -------
    CheckReport
        Everything found.
    """
    report = CheckReport()
    datasets: list[Path] = []
    parquet: list[Path] = []
    raw: list[Path] = []
    for p in map(Path, paths):
        if not p.exists():
            report.add(p, "", "does not exist")
        elif p.is_dir():
            datasets.extend(c.parent for c in p.rglob("card.json"))
            parquet.extend(p.rglob("*.parquet"))
            raw.extend(p.rglob("*.jsonl"))
        elif p.name == "card.json":
            datasets.append(p.parent)
        elif p.suffix == ".parquet":
            parquet.append(p)
        elif p.suffix == ".jsonl":
            raw.append(p)
        else:
            report.add(p, "", "not a .jsonl, .parquet or card.json file")
    datasets = sorted(set(datasets))

    def in_dataset(f: Path) -> bool:
        return any(d in f.parents for d in datasets)

    for d in datasets:
        check_dataset(d, report)
    loose = sorted({f for f in parquet if not in_dataset(f)})
    if loose:
        check_tables(loose, report)
    check_raw(sorted(set(raw)), report)
    return report
