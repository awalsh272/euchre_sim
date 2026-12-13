"""Generate labelled two-handed decision datasets from self-play (step D1 of the data plan).

A dataset version is a folder of Parquet tables (``deals``, ``decisions``, ``reference``)
plus ``card.json``, ``README.md`` and ``MANIFEST.sha256`` (layout and columns in
``docs/datasets.md``). It is built in two stages:

1. :func:`generate` plays deals in chunks of consecutive seeds, in worker processes,
   and writes each chunk's rows to ``<dataset>/_work/<version>/<first>-<last>/`` (beside
   the version folder, which only ever holds published files). A chunk counts as done
   only once its ``done.json`` is written, so an interrupted run resumes where it
   stopped.
2. :func:`assemble` streams the chunks into the Hive-partitioned tables, picks the gate
   list, and writes the card and the manifest.

**Trajectories** (:data:`MIXES`): each deal is played by one matchup, drawn per deal:
PIMC against PIMC, against :class:`~cardsim.games.euchre.two_handed.agents.HeuristicAgent`
or against :class:`~cardsim.games.euchre.two_handed.agents.RulePlayAgent`; PIMC's seat
is drawn too. With chance ``epsilon`` a card play is a uniformly random legal card
instead (off-policy positions). Bids come from each seat's policy (PIMC bids as the
heuristic does).

**Labels**: every card play with more than one legal card, of both seats, gets PIMC
labels per legal card (:func:`label_play`: ``n_worlds`` worlds, weighted by the
opponent's bid when ``worlds="bid"``, as the Hint panel, coach and grader). The PIMC
seat plays its own label's best card, so one solve serves both. Bids and forced plays
are kept unlabelled. Test-split labelled plays also get independent ``reference``
labels (``ref_n_worlds`` worlds, another seed stream), so a policy's regret on test is
not measured with the worlds that chose PIMC's card.

Everything is seeded: the deal by ``deal_seed``, the matchup and exploration by
``[deal_seed, 1]``, each label by :func:`label_seed`, so a version rebuilds identically
from its card.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import cardsim
from cardsim.core.config import config_to_dict
from cardsim.data import schemas as S
from cardsim.data.replay import decision_context, game_for, infoset_from_state, legal_moves
from cardsim.data.rows import write_table
from cardsim.web.hand_log import git_sha

__all__ = [
    "LABEL_VERSION",
    "MIXES",
    "GenConfig",
    "assemble",
    "generate",
    "generate_deal",
    "label_play",
    "label_seed",
]

LABEL_VERSION = "1"
"""str: Version of the labelling code; bump when labels of the same config change."""

PIMC, HEURISTIC, RULES = "pimc", "heuristic", "rules"

MIXES = {"pimc-vs-pimc": (PIMC, PIMC), "pimc-vs-heuristic": (PIMC, HEURISTIC),
         "pimc-vs-rules": (PIMC, RULES)}  # fmt: skip
"""dict: Matchup name to its two policies (PIMC's seat is drawn per deal)."""

BLUNDER, MISTAKE = 0.5, 0.15  # as the review (analysis.two_handed.review)
PART_ROWS = 100_000  # rows per assembled Parquet file
SPLIT_RULE = "sha256(variant:deal_seed) mod 100: 0-89 train, 90-94 val, 95-99 test"

KNOWN_BIASES = [
    "PIMC labels assume hidden cards are revealed after the move (strategy fusion): EVs "
    "are optimistic, most of all early in the hand",
    "play labels sample worlds weighted by the opponent's bid (TRUMP_WEIGHTS), a fitted "
    "model of how bots bid, not of every player",
    "labels average n_worlds sampled worlds: ev_se is their standard error; enumerated "
    "positions (world_mode exhaustive) are exact for that world model",
    "trajectories come from bots (PIMC, heuristic, guide rules) plus epsilon-random card "
    "plays; human-style positions are under-represented",
    "bids are unlabelled in this version",
]


@dataclass(frozen=True)
class GenConfig:
    """What a dataset version is generated with (recorded in its card).

    Parameters
    ----------
    dataset, version : str
        Name (e.g. ``"2h-mix"``) and version (``"v1"``).
    n_worlds : int, default 100
        Worlds per play label.
    worlds : {"bid", "uniform"}, default "bid"
        World weighting of the labels (and of the PIMC policy's choices).
    ref_n_worlds : int, default 400
        Worlds per reference label (test split).
    epsilon : float, default 0.1
        Chance a card play is a random legal card.
    mix : dict of str to float
        Chance of each matchup in :data:`MIXES` (sums to 1).
    chunk : int, default 200
        Deals per chunk (the unit of work and of resuming).
    """

    dataset: str
    version: str
    n_worlds: int = 100
    worlds: str = "bid"
    ref_n_worlds: int = 400
    epsilon: float = 0.1
    mix: dict[str, float] = field(default_factory=lambda: dict.fromkeys(MIXES, 1 / 3))
    chunk: int = 200

    def policy_name(self, policy: str) -> str:
        """Return the name rows carry for a policy, e.g. ``"pimc-100-bid"``."""
        return f"pimc-{self.n_worlds}-{self.worlds}" if policy == PIMC else policy


# ---------------------------------------------------------------------------- labels
def label_seed(deal_seed: int, at: int, stream: int = 0) -> int:
    """Return the seed of one label: stream 0 for labels, 1 for reference labels."""
    digest = hashlib.sha256(f"{deal_seed}:{at}:{stream}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def label_play(game: Any, state: Any, *, n_worlds: int, worlds: str, seed: int) -> dict[str, Any]:
    """Label every legal card of a play decision with PIMC.

    Parameters
    ----------
    game : TwoHandedEuchre
        The game.
    state : TwoHandedState
        A play-phase state with more than one legal card.
    n_worlds : int
        Worlds to sample (fewer consistent worlds are enumerated instead).
    worlds : {"bid", "uniform"}
        World weighting (``"bid"``: by the opponent's bid, as the Hint panel).
    seed : int
        Seed of the worlds.

    Returns
    -------
    dict
        ``legal`` and, aligned with it, ``ev``, ``ev_se``, ``ev_std``, ``tricks`` (the
        decider's expected tricks) and ``p_make``; plus ``world_mode``, ``n_worlds`` and
        ``pimc_action`` (best ``ev``; ties as ``PIMCAgent``: more caller tricks for the
        caller, fewer for the defender, then the lowest card id).
    """
    from cardsim.analysis.play import recommend_play
    from cardsim.analysis.two_handed.play_features import TRUMP_WEIGHTS, opponent_bid

    weight = TRUMP_WEIGHTS[opponent_bid(state, state.to_act)] if worlds == "bid" else None
    rec = recommend_play(game, state, n_samples=n_worlds, seed=seed, trump_weight=weight)
    by_card = {a.action: a.metrics for a in rec.result.actions}
    legal = sorted(by_card)
    me, caller = state.to_act, state.caller
    total = game.config.total_tricks
    sign = 1.0 if me == caller else -1.0

    def mine(m: Any) -> float:
        ct = m["caller_tricks"].mean
        return ct if me == caller else total - ct

    out = {
        "legal": legal,
        "ev": [by_card[a]["ev"].mean for a in legal],
        "ev_se": [by_card[a]["ev"].std_err for a in legal],
        "ev_std": [by_card[a]["ev"].std for a in legal],
        # weighted means drift by ~1e-15 past their bounds (e.g. 12.000000000000002 tricks)
        "tricks": [min(max(mine(by_card[a]), 0.0), float(total)) for a in legal],
        "p_make": [min(max(by_card[a]["make"].mean, 0.0), 1.0) for a in legal],
        "world_mode": rec.result.mode,
        "n_worlds": rec.result.n_worlds,
    }
    out["pimc_action"] = max(
        legal, key=lambda a: (by_card[a]["ev"].mean, sign * by_card[a]["caller_tricks"].mean, -a)
    )
    return out


def _grade(ev_lost: float, close: bool) -> str:
    if ev_lost <= 1e-9:
        return "best"
    if ev_lost >= BLUNDER:
        return "blunder"
    if ev_lost >= MISTAKE:
        return "mistake"
    return "good" if close else "inaccuracy"


def _play_type(game: Any, state: Any, card: int) -> str:
    from cardsim.games.euchre.rules import trump_tables

    if not state.trick:
        return "lead"
    t = trump_tables(state.trump)
    led = t.eff_suit[state.trick[0]]
    if t.eff_suit[card] == led:
        return "follow suit"
    return "trump in" if t.eff_suit[card] == state.trump else "throw off"


# ---------------------------------------------------------------------------- one deal
def _agents() -> dict[str, Any]:
    from cardsim.games.euchre.two_handed.agents import HeuristicAgent, RulePlayAgent

    return {HEURISTIC: HeuristicAgent(), RULES: RulePlayAgent(), PIMC: HeuristicAgent()}


def generate_deal(
    deal_seed: int, cfg: GenConfig, *, agents: dict[str, Any] | None = None
) -> tuple[S.DealRow, list[S.DecisionRow], list[S.ReferenceRow], dict[str, float]]:
    """Play and label one deal.

    Parameters
    ----------
    deal_seed : int
        The deal's seed (not reserved; see :data:`~cardsim.data.schemas.FORBIDDEN_SEEDS`).
    cfg : GenConfig
        Generation config.
    agents : dict, optional
        Policy name to agent (made once per worker; PIMC's entry is its bidder).

    Returns
    -------
    tuple
        ``(deal_row, decision_rows, reference_rows, seconds)``, where ``seconds`` has the
        time spent on ``label`` and ``reference`` labels.
    """
    from cardsim.web.two_handed import deal_record

    agents = agents or _agents()
    variant = "two_handed"
    game = game_for(variant, {})
    rules = config_to_dict(game.config)
    state = game.new_state(np.random.default_rng(deal_seed))
    deal = deal_record(state)
    rng = np.random.default_rng([deal_seed, 1])
    names = list(cfg.mix)
    pair = MIXES[names[int(rng.choice(len(names), p=[cfg.mix[n] for n in names]))]]
    seats = list(pair) if rng.random() < 0.5 else [pair[1], pair[0]]
    policy = [cfg.policy_name(p) for p in seats]
    deal_id = f"{cfg.dataset}/{cfg.version}:{deal_seed}"
    split = S.split_for(variant, deal_seed)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    sha = git_sha()
    common = {"cardsim_version": cardsim.__version__, "git_sha": sha, "environment": None,
              "created_at": now}  # fmt: skip
    rows: list[S.DecisionRow] = []
    refs: list[S.ReferenceRow] = []
    secs = {"label": 0.0, "reference": 0.0}
    while not game.is_terminal(state):
        seat, at = int(state.to_act), len(state.history)
        legal, legal_names = legal_moves(game, state)
        ctx = decision_context(variant, state)
        forced = len(legal) == 1
        lab: dict[str, Any] | None = None
        if ctx["kind"] == "play" and not forced:
            t0 = time.perf_counter()
            lab = label_play(game, state, n_worlds=cfg.n_worlds, worlds=cfg.worlds,
                             seed=label_seed(deal_seed, at))  # fmt: skip
            secs["label"] += time.perf_counter() - t0
            if lab["legal"] != legal:
                raise RuntimeError(f"{deal_id} at {at}: labels do not cover the legal moves")
        if ctx["kind"] == "play" and not forced and rng.random() < cfg.epsilon:
            action = int(legal[int(rng.integers(len(legal)))])
        elif seats[seat] == PIMC and lab is not None:
            action = int(lab["pimc_action"])
        else:
            action = int(agents[seats[seat]].act(game, state, rng))
        extra: dict[str, Any] = {}
        if lab is not None:
            i = legal.index(action)
            best = max(lab["ev"])
            b = legal.index(lab["pimc_action"])
            lost = best - lab["ev"][i]
            close = lost < 2 * lab["ev_se"][b]
            extra = {k: lab[k] for k in ("ev", "ev_se", "ev_std", "tricks", "p_make",
                                          "world_mode", "n_worlds", "pimc_action")}  # fmt: skip
            extra |= {"label_engine": "pimc", "worlds": cfg.worlds,
                      "label_seed": label_seed(deal_seed, at), "label_git_sha": sha,
                      "label_version": LABEL_VERSION, "value": best, "ev_lost": lost,
                      "grade": _grade(lost, close), "close_call": bool(close)}  # fmt: skip
        if ctx["kind"] == "play":
            extra["play_type"] = _play_type(game, state, action)
        infoset = infoset_from_state(variant, game, state, seat)
        row = S.DecisionRow(
            decision_id=S.make_decision_id(deal_id, "selfplay", 0, at), variant=variant,
            deal_id=deal_id, deal_seed=deal_seed, at=at, seat=seat, **ctx, line="selfplay",
            line_no=0, split=split, source="solver", policy=policy[seat], actor=None,
            infoset=infoset, infoset_key=S.infoset_key(infoset), legal=legal,
            legal_names=legal_names, action=action,
            action_name=legal_names[legal.index(action)], forced=forced, **extra, **common,
        )  # fmt: skip
        rows.append(row)
        if lab is not None and split == "test" and cfg.ref_n_worlds:
            t0 = time.perf_counter()
            ref = label_play(game, state, n_worlds=cfg.ref_n_worlds, worlds=cfg.worlds,
                             seed=label_seed(deal_seed, at, 1))  # fmt: skip
            secs["reference"] += time.perf_counter() - t0
            refs.append(S.ReferenceRow(
                decision_id=row.decision_id, ref_ev=ref["ev"], ref_ev_se=ref["ev_se"],
                ref_n_worlds=ref["n_worlds"], ref_worlds=cfg.worlds,
                ref_seed=label_seed(deal_seed, at, 1), label_git_sha=sha,
                label_version=LABEL_VERSION, created_at=now,
            ))  # fmt: skip
        state = game.apply(state, action)
    deal_row = S.DealRow(
        deal_id=deal_id, variant=variant, source="solver", rules=rules,
        rules_hash=S.rules_hash(rules), deal_seed=deal_seed, dealer=deal["dealer"], deal=deal,
        actions=[(int(p), int(a)) for p, a in state.history], complete=True, policy=policy,
        points=list(game.returns(state)), tricks=[int(x) for x in state.tricks_won],
        split=split, **common,
    )  # fmt: skip
    return deal_row, rows, refs, secs


# ---------------------------------------------------------------------------- chunks
def _work_dir(folder: Path) -> Path:
    """Return the work folder of a version folder: ``<dataset>/_work/<version>``."""
    return folder.parent / "_work" / folder.name


def _chunk_dir(work: Path, seeds: Sequence[int]) -> Path:
    return work / f"{seeds[0]:09d}-{seeds[-1]:09d}"


def _run_chunk(job: tuple[str, list[int], dict[str, Any]]) -> dict[str, Any]:
    folder, seeds, cfg_d = job
    out = Path(folder)
    cfg = GenConfig(**cfg_d)
    agents = _agents()
    t0, cpu0 = time.perf_counter(), time.process_time()
    deals, decisions, refs = [], [], []
    secs: Counter[str] = Counter()
    for seed in seeds:
        try:
            d, rows, rr, s = generate_deal(seed, cfg, agents=agents)
        except Exception as exc:
            raise RuntimeError(f"deal {seed}: {type(exc).__name__}: {exc}") from None
        deals.append(d)
        decisions += rows
        refs += rr
        secs.update(s)
    if out.exists():
        shutil.rmtree(out)
    write_table("deals", deals, out / "deals.parquet")
    write_table("decisions", decisions, out / "decisions.parquet")
    write_table("reference", refs, out / "reference.parquet")
    done = {"seeds": [seeds[0], seeds[-1]], "deals": len(deals), "decisions": len(decisions),
            "labelled": sum(r.ev is not None for r in decisions), "reference": len(refs),
            "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - cpu0,
            **{f"{k}_s": v for k, v in secs.items()}}  # fmt: skip
    (out / "done.json").write_text(json.dumps(done), encoding="utf-8")
    return done


def generate(
    root: str | Path, cfg: GenConfig, seeds: Iterable[int], *, workers: int = 1,
    progress: bool = True,
) -> Path:  # fmt: skip
    """Play and label deals in chunks; resumable (done chunks are skipped).

    Parameters
    ----------
    root : str or Path
        Datasets folder; the version goes in ``<root>/<dataset>/<version>/``.
    cfg : GenConfig
        Generation config. A rerun must use the same one (it is saved and compared).
    seeds : iterable of int
        Deal seeds (none reserved; see :data:`~cardsim.data.schemas.FORBIDDEN_SEEDS`).
    workers : int, default 1
        Worker processes.
    progress : bool, default True
        Print a line per finished chunk.

    Returns
    -------
    Path
        The version folder.

    Raises
    ------
    ValueError
        If a seed is reserved, or the folder holds a run with another config.
    """
    seeds = sorted(set(seeds))
    bad = [s for s in seeds if any(a <= s <= b for a, b in S.FORBIDDEN_SEEDS)]
    if bad:
        raise ValueError(f"reserved seeds (e.g. {bad[0]}); generation starts at "
                         f"{S.GENERATION_SEED_START}")  # fmt: skip
    folder = Path(root) / cfg.dataset / cfg.version
    work = _work_dir(folder)
    work.mkdir(parents=True, exist_ok=True)
    cfg_path = work / "config.json"
    if cfg_path.exists():
        if json.loads(cfg_path.read_text()) != asdict(cfg):
            raise ValueError(f"{folder} was generated with another config: {cfg_path}")
    elif (folder / "card.json").exists():
        raise ValueError(f"{folder} is an assembled version; versions are immutable")
    else:
        cfg_path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    chunks = [seeds[i : i + cfg.chunk] for i in range(0, len(seeds), cfg.chunk)]
    todo = [c for c in chunks if not (_chunk_dir(work, c) / "done.json").exists()]
    if progress:
        print(f"{len(chunks) - len(todo)} chunks done, {len(todo)} to run "
              f"({sum(map(len, todo))} deals, {workers} workers)", flush=True)  # fmt: skip
    jobs = [(str(_chunk_dir(work, c)), list(c), asdict(cfg)) for c in todo]
    t0 = time.perf_counter()
    failed: list[str] = []
    if workers <= 1:
        for i, job in enumerate(jobs, 1):
            try:
                _report(_run_chunk(job), i, len(jobs), t0, progress)
            except Exception as exc:
                failed.append(_failure(job, exc, progress))
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_run_chunk, job): job for job in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    _report(fut.result(), i, len(jobs), t0, progress)
                except Exception as exc:  # one bad chunk must not stop the others
                    failed.append(_failure(futures[fut], exc, progress))
    if failed:
        raise RuntimeError(f"{len(failed)} chunk(s) failed (rerun to retry them):\n"
                           + "\n".join(failed))  # fmt: skip
    return folder


def _failure(job: tuple[str, list[int], dict[str, Any]], exc: BaseException,
             progress: bool) -> str:  # fmt: skip
    msg = f"chunk {job[1][0]}-{job[1][-1]}: {str(exc).splitlines()[0][:300]}"
    if progress:
        print(f"FAILED {msg}", flush=True)
    return msg


def _report(r: dict[str, Any], i: int, n: int, t0: float, progress: bool) -> None:
    if progress:
        el = time.perf_counter() - t0
        print(f"chunk {r['seeds'][0]}-{r['seeds'][1]}: {r['deals']} deals, "
              f"{r['labelled']} labelled plays in {r['wall_s']:.0f} s; {i}/{n}, "
              f"{el / 60:.1f} min elapsed, ~{el / i * (n - i) / 60:.0f} min left",
              flush=True)  # fmt: skip


# ---------------------------------------------------------------------------- assemble
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class _Writers:
    """One rolling Parquet writer per partition folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.open: dict[str, tuple[pq.ParquetWriter, int, int]] = {}  # part -> (w, n, rows)

    def write(self, part: str, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        w, n, rows = self.open.get(part, (None, -1, PART_ROWS))
        if rows >= PART_ROWS:
            if w is not None:
                w.close()
            n += 1
            path = self.root / part / f"part-{n:05d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            w, rows = pq.ParquetWriter(path, table.schema), 0
        w.write_table(table)
        self.open[part] = (w, n, rows + table.num_rows)

    def close(self) -> None:
        for w, _, _ in self.open.values():
            w.close()


def assemble(folder: str | Path, *, gate_size: int = 2000, parent: str | None = None) -> Path:
    """Turn a version's finished chunks into its tables, card and manifest.

    Parameters
    ----------
    folder : str or Path
        The version folder :func:`generate` wrote.
    gate_size : int, default 2000
        Unforced test decisions in the frozen gate list (lowest ``decision_id`` first).
    parent : str, optional
        The version this one extends (``"<dataset>/<version>"``).

    Returns
    -------
    Path
        The folder, now with ``card.json`` (the chunks stay in ``_work/<version>/``).

    Raises
    ------
    ValueError
        If it is already assembled or has no finished chunk.
    """
    folder = Path(folder)
    if (folder / "card.json").exists():
        raise ValueError(f"{folder} is already assembled (versions are immutable)")
    work = _work_dir(folder)
    cfg = GenConfig(**json.loads((work / "config.json").read_text()))
    chunks = sorted(p.parent for p in work.glob("*/done.json"))
    if not chunks:
        raise ValueError(f"{folder}: no finished chunks")
    done = [json.loads((c / "done.json").read_text()) for c in chunks]
    writers = _Writers(folder)
    counts: dict[str, Any] = {"deals": Counter(), "decisions": {}, "unforced": {}}
    test_ids: list[str] = []
    se_sum, se_n, exhaustive, labelled, n_ref = 0.0, 0, 0, 0, 0
    rules = None
    try:
        for c in chunks:
            deals = pq.read_table(c / "deals.parquet")
            decs = pq.read_table(c / "decisions.parquet")
            refs = pq.read_table(c / "reference.parquet")
            if rules is None and deals.num_rows:
                rules = json.loads(deals.column("rules")[0].as_py())
            for split in S.SPLITS:
                part = deals.filter(pc.equal(deals["split"], split))
                writers.write(f"deals/split={split}", part)
                counts["deals"][split] += part.num_rows
                for kind in ("bid", "play"):
                    sel = pc.and_(pc.equal(decs["split"], split),
                                          pc.equal(decs["kind"], kind))  # fmt: skip
                    part = decs.filter(sel)
                    writers.write(f"decisions/split={split}/kind={kind}", part)
                    if part.num_rows:
                        counts["decisions"].setdefault(split, Counter())[kind] += part.num_rows
                        unforced = part.filter(pc.invert(part["forced"]))
                        counts["unforced"].setdefault(split, Counter())[kind] += unforced.num_rows
            writers.write("reference", refs)
            n_ref += refs.num_rows
            lab = decs.filter(pc.is_valid(decs["value"]))
            labelled += lab.num_rows
            exhaustive += pc.sum(pc.equal(lab["world_mode"], "exhaustive")).as_py() or 0
            se = pc.list_flatten(lab["ev_se"])
            se_sum += pc.sum(se).as_py() or 0.0
            se_n += len(se)
            test = lab.filter(pc.equal(lab["split"], "test"))
            test_ids += test["decision_id"].to_pylist()
    finally:
        writers.close()
    gate = sorted(test_ids)[:gate_size]
    files = {p.relative_to(folder).as_posix(): _sha(p)
             for p in sorted(folder.rglob("*.parquet"))}  # fmt: skip
    wall = sum(d["wall_s"] for d in done)
    card = S.DatasetCard(
        dataset=cfg.dataset, version=cfg.version, schema_version=S.SCHEMA_VERSION,
        infoset_version=S.INFOSET_VERSION["two_handed"],
        created=datetime.now(UTC).date().isoformat(), git_sha=git_sha(),
        cardsim_version=cardsim.__version__, variant="two_handed", rules=rules or {},
        labels={"play": {"engine": "pimc", "n_worlds": cfg.n_worlds, "worlds": cfg.worlds,
                         "label_version": LABEL_VERSION,
                         "seed": "label_seed(deal_seed, at, 0)"},
                "bid": None},
        reference={"n_worlds": cfg.ref_n_worlds, "worlds": cfg.worlds,
                   "seed": "label_seed(deal_seed, at, 1)", "split": "test"},
        policy_mix=cfg.mix, epsilon=cfg.epsilon,
        seed_ranges=_ranges(seeds_from_chunks(done)), split_rule=SPLIT_RULE,
        gate=gate,
        counts={"deals": dict(counts["deals"]),
                "decisions": {s: dict(k) for s, k in counts["decisions"].items()},
                "unforced": {s: dict(k) for s, k in counts["unforced"].items()},
                "reference": n_ref},
        label_stats={"labelled_plays": labelled,
                     "mean_ev_se": se_sum / se_n if se_n else None,
                     "exhaustive_share": exhaustive / labelled if labelled else None},
        timings={"chunks": len(done), "chunk_wall_s": wall,
                 "cpu_s": sum(d["cpu_s"] for d in done),
                 "label_s": sum(d.get("label_s", 0.0) for d in done),
                 "reference_s": sum(d.get("reference_s", 0.0) for d in done),
                 "machine": f"{platform.machine()} {platform.system()} "
                            f"{os.cpu_count()} cores"},
        known_biases=KNOWN_BIASES, parent=parent, files=files,
    )  # fmt: skip
    (folder / "card.json").write_text(card.model_dump_json(indent=2), encoding="utf-8")
    (folder / "README.md").write_text(render_card(card), encoding="utf-8")
    lines = [f"{_sha(p)}  {p.relative_to(folder).as_posix()}"
             for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name != "MANIFEST.sha256"]  # fmt: skip
    (folder / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def seeds_from_chunks(done: Sequence[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return the (first, last) seed of each finished chunk, sorted."""
    return sorted((int(d["seeds"][0]), int(d["seeds"][1])) for d in done)


def _ranges(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge touching or overlapping seed spans."""
    out: list[list[int]] = []
    for a, b in spans:
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def render_card(card: S.DatasetCard) -> str:
    """Render a dataset card as Markdown (the version's ``README.md``)."""
    c = card.counts
    rows = []
    for split in S.SPLITS:
        dec = c.decisions.get(split, {})
        unf = c.unforced.get(split, {})
        rows.append(f"| {split} | {c.deals.get(split, 0):,} | {dec.get('play', 0):,} | "
                    f"{unf.get('play', 0):,} | {dec.get('bid', 0):,} |")  # fmt: skip
    t = card.timings
    lines = [
        f"# {card.dataset} {card.version}",
        "",
        f"Two-handed euchre decisions from self-play, labelled by PIMC "
        f"({card.labels['play']['n_worlds']} worlds, `worlds={card.labels['play']['worlds']}`). "
        f"Schema {card.schema_version}, infoset {card.infoset_version}, cardsim "
        f"{card.cardsim_version} (`{(card.git_sha or '')[:10]}`), created {card.created}.",
        "",
        "| split | deals | plays | unforced plays (labelled) | bids |",
        "|---|---|---|---|---|",
        *rows,
        "",
        f"- **Policy mix:** {', '.join(f'{k} {v:.2f}' for k, v in card.policy_mix.items())}; "
        f"epsilon {card.epsilon} (random card plays).",
        f"- **Seeds:** {', '.join(f'{a}-{b}' for a, b in card.seed_ranges)}. "
        f"**Split rule:** {card.split_rule}.",
        f"- **Reference:** {c.reference:,} test decisions at "
        f"{(card.reference or {}).get('n_worlds')} worlds, another seed stream.",
        f"- **Gate:** {len(card.gate):,} unforced test decisions (lowest id first).",
        f"- **Label stats:** mean ev_se {card.label_stats.get('mean_ev_se') or 0:.4f}, "
        f"enumerated share {card.label_stats.get('exhaustive_share') or 0:.3f}.",
        f"- **Compute:** {t.get('cpu_s', 0) / 3600:.1f} core-hours "
        f"({t.get('label_s', 0) / 3600:.1f} labels, {t.get('reference_s', 0) / 3600:.1f} "
        f"reference) on {t.get('machine')}.",
        f"- **Parent:** {card.parent or 'none'}.",
        "",
        "## Known biases",
        "",
        *(f"- {b}" for b in card.known_biases),
        "",
        "Columns and layout: `docs/datasets.md` in the cardsim repository. Check with "
        "`cardsim data check <this folder>`.",
        "",
    ]
    return "\n".join(lines)
