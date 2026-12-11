"""Card-play rules: fit them on the PIMC decision log, then judge them in playouts.

Usage::

    uv run --with tabulate --with scikit-learn python scripts/two_handed/play_rules.py fit play_2k_w100
    uv run --with tabulate python scripts/two_handed/play_rules.py regret play_2k_w100
    uv run python scripts/two_handed/play_rules.py versus-heuristic --n 20000 --run-id rules_vs_h_20k
    uv run python scripts/two_handed/play_rules.py versus-pimc --source play_2k_w100 \\
        --run-id rules_vs_pimc_2k_w100 [--variants default,...] [--workers 10]
    uv run --with tabulate python scripts/two_handed/play_rules.py analyse RUN_ID

``fit`` (phase 1) fits depth-2 and depth-3 trees, one per decision type, predicting the
class of card PIMC played from the visible-card features of
:mod:`cardsim.analysis.two_handed.play_features`, out of fold (5 folds by seed). Each tree is
scored on agreement with PIMC and on **PIMC regret**: the EV PIMC gives up by playing
the tree's class (a card of that class picked as :class:`RulePlayAgent` would). Regret
is double-dummy per world, so it ranks candidates; playouts decide.

``regret`` scores :class:`RulePlayAgent` variants (each rule dropped in turn, each
source tie-break) and ``HeuristicAgent`` the same way, by decision type. It needs the
logged states, which it rebuilds by replaying each logged playout (cached in
``states.pkl`` in the run directory).

``versus-heuristic`` plays deals ``start ..`` with both seats bidding by
``HeuristicAgent``: each variant on one seat against the heuristic on the other, both
ways round, plus heuristic against heuristic. Gains are paired on the deal.

``versus-pimc`` plays the deals of a ``play_study.py`` run with each variant against
``PIMCAgent`` (seats both ways round), and pairs them with that run's heuristic against
PIMC playouts (``hp``, ``ph``) and PIMC against PIMC (``pp``) on the same deals.

Variants are named ``default`` (all :data:`DEFAULT_PLAY_RULES`, covered stacks
first), ``-RULE`` (drop one rule), ``src=bare`` / ``src=hand`` (source tie-break),
``only=RULE`` (that rule alone) and ``heuristic``; combine with ``+``, e.g.
``-pull_trump+src=hand``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cardsim.analysis.two_handed.guides import folds
from cardsim.analysis.two_handed.play_features import decision_features, opponent_trump_odds
from cardsim.core.cards import popcount
from cardsim.games.euchre.rules import EUCHRE_SPEC, trump_tables
from cardsim.games.euchre.two_handed.agents import (
    DEFAULT_PLAY_RULES,
    PLAY_RULES,
    HeuristicAgent,
    PIMCAgent,
    PlayView,
    RulePlayAgent,
    play_fallback,
)
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

sys.path.insert(0, str(Path(__file__).parent))
from play_study import load_log
from study_common import fmt, mean_se

TYPES = ("lead", "follow", "void_off_led", "void_trump_led")


def _lead_low_by(*parts: str):
    """Build a low-lead rule ordered by ``parts`` (picker ablation)."""

    def rule(v: PlayView) -> int | None:
        if v.lead is not None:
            return None
        off = [c for c in v.legal if not v.is_trump(c)]
        if not off:
            return None
        t = v.tables
        keys = {"higher": v.opp_shows_higher, "source": v.source_rank,
                "length": v.suit_length, "strength": lambda c: t.strength[c]}  # fmt: skip
        return min(off, key=lambda c: (*(keys[k](c) for k in parts), c))

    return rule


def _cannot_win(v: PlayView) -> bool:
    """Whether the player is void in the led suit and no legal card wins the trick."""
    lead, t = v.lead, v.tables
    if lead is None or any(t.eff_suit[c] == t.eff_suit[lead] for c in v.legal):
        return False
    return not any(t.beats(lead, c) for c in v.legal)


def _discard_by(*parts: str):
    """Build a discard rule (void, cannot win) ordered by ``parts``."""

    def rule(v: PlayView) -> int | None:
        if not _cannot_win(v):
            return None
        t = v.tables
        keys = {"length": v.suit_length, "source": v.source_rank,
                "strength": lambda c: t.strength[c]}  # fmt: skip
        return min(v.legal, key=lambda c: (v.is_trump(c), v.is_boss(c),
                                           *(keys[k](c) for k in parts), c))  # fmt: skip

    return rule


def rule_trump_in(v: PlayView) -> int | None:
    """Void in an off-suit lead: trump in with two or more trumps.

    Or with one trump while the opponent shows no face-up trump; otherwise throw the
    lowest off-suit card.
    """
    lead, t = v.lead, v.tables
    if lead is None or v.is_trump(lead):
        return None
    if any(t.eff_suit[c] == t.eff_suit[lead] for c in v.legal):
        return None
    trumps = [c for c in v.legal if v.is_trump(c)]
    if not trumps:
        return None
    opp_up = bool(v.state.up_mask(1 - v.player) & t.trump_mask)
    if len(trumps) >= 2 or not opp_up:
        winners = [c for c in trumps if t.beats(lead, c)]
        return v.lowest(winners) if winners else None
    off = [c for c in v.legal if not v.is_trump(c)]
    return v.lowest(off) if off else None


def _cash_boss(stack_only: bool):
    """Build a rule that leads an off-suit boss (from a face-up stack only, if asked)."""

    def rule(v: PlayView) -> int | None:
        if v.lead is not None:
            return None
        hand = v.state.hands[v.player]
        bosses = [c for c in v.legal if not v.is_trump(c) and v.is_boss(c)
                  and not (stack_only and hand >> c & 1)]  # fmt: skip
        if not bosses:
            return None
        t = v.tables
        return min(bosses, key=lambda c: (v.source_rank(c), t.strength[c], c))

    return rule


EXPERIMENTAL = {
    "cash_stack_boss": _cash_boss(stack_only=True),
    "cash_boss": _cash_boss(stack_only=False),
    "lead_low_plain": _lead_low_by("strength", "source"),
    "lead_low_nohigher": _lead_low_by("source", "strength"),
    "lead_low_nosource": _lead_low_by("higher", "strength", "source"),
    "lead_low_length": _lead_low_by("higher", "source", "length", "strength"),
    "lead_low_strength_first": _lead_low_by("higher", "strength", "source"),
    "discard_short": _discard_by("length", "strength", "source"),
    "discard_low": _discard_by("strength", "source"),
    "trump_in": rule_trump_in,
}
"""dict: Rules tried in playouts and not kept; registered into PLAY_RULES here only."""
PLAY_RULES.update(EXPERIMENTAL)
FEATURES = ["caller", "trick", "dealer", "tricks_me", "tricks_opp", "need", "my_trumps",
            "my_trumps_hand", "my_trumps_up", "my_boss_trumps", "my_off_bosses",
            "opp_up_trumps", "opp_trump_shown_out", "unseen_trumps", "p_opp_trump",
            "exp_opp_trumps", "my_covered", "opp_covered", "my_voids", "opp_voids_shown",
            "n_legal"]  # fmt: skip


def decision_type(dec: pd.DataFrame) -> pd.Series:
    """Return each decision's type: lead, follow, void_off_led or void_trump_led."""
    t = np.where(dec["leading"] == 1, "lead",
                 np.where(dec["can_follow"] == 1, "follow",
                          np.where(dec["led_trump"] == 1, "void_trump_led", "void_off_led")))  # fmt: skip
    return pd.Series(t, index=dec.index)


# ----------------------------------------------------------------------- variants
def make_agent(variant: str):
    """Build the agent a variant name describes (see the module docstring)."""
    if variant == "heuristic":
        return HeuristicAgent()
    rules, source = list(DEFAULT_PLAY_RULES), "covered"
    for part in variant.split("+"):
        if part == "default":
            continue
        if part.startswith("-"):
            rules.remove(part[1:])
        elif part.startswith("src="):
            source = part[4:]
        elif part.startswith("rules="):
            rules = part[6:].split("/")
        elif part.startswith("only="):
            rules = [part[5:]] if part[5:] != "none" else []
        else:
            raise ValueError(f"unknown variant part {part!r}")
    return RulePlayAgent(rules=tuple(rules), source=source)


def default_variants() -> list[str]:
    """Return the variants a playout run tries by default (ablation and source A/B)."""
    return (["default", "only=none"] + [f"-{r}" for r in DEFAULT_PLAY_RULES]
            + ["src=bare", "src=hand"])  # fmt: skip


# ------------------------------------------------------------------------ replay
def run_bidder(manifest: dict) -> HeuristicAgent:
    """Return the ``HeuristicAgent`` a play-study run bid with.

    Runs before the count bidder (no ``heuristic_rule`` in the manifest) bid with the
    strength rule, ``suit_strength >= 6``; runs before the linear suit rule picked the
    suit by ``suit_strength``.
    """
    rule = manifest.get("heuristic_rule", "suit_strength>=6")
    return HeuristicAgent(
        call_rule="strength" if rule.startswith("suit_strength") else "count",
        suit_rule="linear" if "linear suit" in rule else "strength",
    )


def _replay_one(
    args: tuple[dict, HeuristicAgent, int, str, dict[int, list[str]]],
) -> list[tuple[int, object]]:
    """Replay one logged playout; return ``(player, state)`` at each logged decision."""
    config, bidder, seed, tag, choices = args
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = game.new_state(np.random.default_rng(seed))
    heur = bidder
    rng = np.random.default_rng(0)
    while state.trump < 0:
        state = game.apply(state, heur.act(game, state, rng))
    nd = 1 - state.dealer
    kinds = {nd: tag[0], state.dealer: tag[1]}
    pos = {0: 0, 1: 0}
    out = []
    while not game.is_terminal(state):
        p = state.to_act
        legal = game.legal_actions(state)
        if len(legal) == 1:
            card = legal[0]
        elif kinds[p] == "h":
            card = heur.act(game, state, rng)
        else:
            card = EUCHRE_SPEC.parse(choices[p][pos[p]])
            pos[p] += 1
            out.append((p, state))
        state = game.apply(state, card)
    for p in (0, 1):
        if kinds[p] == "p" and pos[p] != len(choices.get(p, [])):
            raise RuntimeError(f"seed {seed} {tag}: replay used {pos[p]} logged choices")
    return out


def logged_states(run: Path, dec: pd.DataFrame, workers: int) -> list:
    """Return the state of every logged decision, in the order of ``dec``.

    Rebuilt by replaying each playout (the deal, heuristic bids, logged PIMC cards,
    heuristic and forced cards) and cached in ``run/states.pkl``.
    """
    cache = run / "states.pkl"
    if cache.exists():
        states = pickle.loads(cache.read_bytes())
        if len(states) == len(dec):
            return states
    manifest = json.loads((run / "manifest.json").read_text())
    config, bidder = manifest["config"], run_bidder(manifest)
    order = dec.assign(_i=np.arange(len(dec)),
                       _k=dec["decision"].str.rsplit("-", n=1).str[1].astype(int))  # fmt: skip
    jobs, index = [], []
    for (seed, tag), g in order.groupby(["seed", "playout"], sort=False):
        g = g.sort_values(["player", "_k"])
        choices = {p: list(gp["choice"]) for p, gp in g.groupby("player")}
        jobs.append((config, bidder, int(seed), tag, choices))
        index.append({p: list(gp["_i"]) for p, gp in g.groupby("player")})
    states: list = [None] * len(dec)
    with ProcessPoolExecutor(workers) as pool:
        for idx, got in zip(index, pool.map(_replay_one, jobs, chunksize=20), strict=True):
            pos = {p: 0 for p in idx}
            for p, st in got:
                states[idx[p][pos[p]]] = st
                pos[p] += 1
    cache.write_bytes(pickle.dumps(states))
    return states


def check_states(dec: pd.DataFrame, states: list, n: int = 500) -> None:
    """Check that replayed states reproduce the logged features (a sample of ``n``)."""
    cols = ["trick", "my_trumps", "my_boss_trumps", "my_off_bosses", "opp_up_trumps",
            "unseen_trumps", "my_covered", "opp_covered"]  # fmt: skip
    rng = np.random.default_rng(0)
    for i in rng.choice(len(dec), size=min(n, len(dec)), replace=False):
        row = dec.iloc[i]
        f = decision_features(states[i], int(row["player"]))
        bad = [c for c in cols if f[c] != row[c]]
        if bad:
            raise RuntimeError(f"replay mismatch at {row['decision']}: {bad}")


# --------------------------------------------------------------------------- fit
CLASS_TARGET = {
    "lead": lambda d: d["choice_cls"],
    "follow": lambda d: np.where(d["choice_wins"] == 1, "win", "duck"),
    "void_off_led": lambda d: np.where(
        d["choice_cls"].isin(["trump", "trump_boss"]), "trump_in", "discard"
    ),
}
"""dict: Per decision type, the class of PIMC's card the trees predict."""


def class_pick(state, player: int, cls: str, legal: list[int]) -> int:
    """Pick a card of class ``cls`` as :class:`RulePlayAgent` would (fallback if none).

    ``trump_boss``: the highest boss trump; ``trump``: the lowest winning trump if
    following, else the lowest trump; ``off_boss``: the lowest off-suit boss;
    ``off_low``: the lowest off-suit card; ``trump_in``: the lowest winning trump;
    ``discard``: the lowest off-suit card; ``win``: the lowest winning card; ``duck``:
    the lowest card that does not win.
    """
    v = PlayView(state, player, tuple(legal))
    t = v.tables
    trumps = [c for c in legal if v.is_trump(c)]
    off = [c for c in legal if not v.is_trump(c)]
    if cls == "trump_boss":
        cards = [c for c in trumps if v.is_boss(c)]
        return v.highest(cards) if cards else play_fallback(v)
    if cls in ("trump", "trump_in"):
        if v.lead is not None:
            win = [c for c in trumps if t.beats(v.lead, c)]
            trumps = win or trumps
        return v.lowest(trumps) if trumps else play_fallback(v)
    if cls == "off_boss":
        cards = [c for c in off if v.is_boss(c)]
        return v.lowest(cards) if cards else play_fallback(v)
    if cls == "win":
        win = [c for c in legal if t.beats(v.lead, c)]
        return v.lowest(win) if win else play_fallback(v)
    if cls == "duck":
        lose = [c for c in legal if not t.beats(v.lead, c)]
        return v.lowest(lose) if lose else play_fallback(v)
    if cls in ("off_low", "discard"):
        cards = [c for c in off if not v.is_boss(c)] or off
        return v.lowest(cards) if cards else play_fallback(v)
    raise ValueError(cls)


def _lookup(cand: pd.DataFrame) -> dict[tuple[str, str], tuple[float, int]]:
    return {(d, c): (r, ch) for d, c, r, ch in
            zip(cand["decision"], cand["card"], cand["regret"], cand["chosen"], strict=True)}  # fmt: skip


def _score(dec, picks, look) -> tuple[np.ndarray, np.ndarray]:
    reg = np.array(
        [look[(d, EUCHRE_SPEC.name(c))][0] for d, c in zip(dec["decision"], picks, strict=True)]
    )
    agree = np.array(
        [look[(d, EUCHRE_SPEC.name(c))][1] for d, c in zip(dec["decision"], picks, strict=True)]
    )
    return reg, agree


def _table(rows: list[list], headers: list[str]) -> str:
    from tabulate import tabulate

    return tabulate(rows, headers, tablefmt="github", disable_numparse=True)


def _legal(state) -> list[int]:
    return TwoHandedEuchre().legal_actions(state)


def cmd_fit(a: argparse.Namespace) -> None:
    """Phase 1: fit shallow trees out of fold and score them by agreement and regret."""
    from sklearn.tree import DecisionTreeClassifier, export_text

    run = Path(a.results) / a.run_id
    _, dec, cand = load_log(run)
    states = logged_states(run, dec, a.workers)
    check_states(dec, states)
    dec = dec.assign(caller=(dec["role"] == "caller").astype(int), type=decision_type(dec),
                     fold=folds(dec), _i=np.arange(len(dec)))  # fmt: skip
    look = _lookup(cand)
    wins = cand.loc[cand["chosen"] == 1].set_index("decision")["wins"]
    dec["choice_wins"] = dec["decision"].map(wins).to_numpy()
    heur = HeuristicAgent()
    rows = []
    for typ, target in CLASS_TARGET.items():
        g = dec[dec["type"] == typ]
        y = pd.Series(target(g), index=g.index)
        g_states = [states[i] for i in g["_i"]]
        legal = [_legal(s) for s in g_states]
        h_picks = [heur._play(s, lg) for s, lg in zip(g_states, legal, strict=True)]
        h_reg, h_agree = _score(g, h_picks, look)
        o_picks = [class_pick(s, int(p), c, lg) for s, p, c, lg in
                   zip(g_states, g["player"], y, legal, strict=True)]  # fmt: skip
        o_reg, _ = _score(g, o_picks, look)
        rows.append(
            [typ, "heuristic", len(g), "", f"{h_agree.mean():.0%}", fmt(*mean_se(h_reg)[:2])]
        )
        rows.append([typ, "PIMC's class, our pick", len(g), "100%", "", fmt(*mean_se(o_reg)[:2])])
        for depth in (1, 2, 3):
            pred = pd.Series(index=g.index, dtype=object)
            for k in range(5):
                tr, te = g["fold"] != k, g["fold"] == k
                m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=0)
                m.fit(g.loc[tr, FEATURES], y[tr])
                pred[te] = m.predict(g.loc[te, FEATURES])
            picks = [class_pick(s, int(p), c, lg) for s, p, c, lg in
                     zip(g_states, g["player"], pred, legal, strict=True)]  # fmt: skip
            reg, agree = _score(g, picks, look)
            rows.append([typ, f"tree depth {depth} (out of fold)", len(g),
                         f"{(pred == y).mean():.0%}", f"{agree.mean():.0%}",
                         fmt(*mean_se(reg)[:2])])  # fmt: skip
        m = DecisionTreeClassifier(max_depth=a.depth, min_samples_leaf=200, random_state=0)
        m.fit(g[FEATURES], y)
        print(f"### {typ}: depth-{a.depth} tree on all decisions\n")
        print("```\n" + export_text(m, feature_names=FEATURES, show_weights=False) + "```\n")
    print(_table(rows, ["Decision", "Policy", "n", "Class agrees", "Card agrees",
                        "PIMC regret per decision"]))  # fmt: skip


def cmd_regret(a: argparse.Namespace) -> None:
    """Score agent variants on the logged decisions by PIMC regret, per decision type."""
    run = Path(a.results) / a.run_id
    _, dec, cand = load_log(run)
    states = logged_states(run, dec, a.workers)
    dec = dec.assign(type=decision_type(dec))
    look = _lookup(cand)
    legal = [_legal(s) for s in states]
    variants = a.variants.split(",") if a.variants else ["heuristic", *default_variants()]
    rows, base = [], None
    for var in variants:
        agent = make_agent(var)
        if isinstance(agent, HeuristicAgent):
            picks = [agent._play(s, lg) for s, lg in zip(states, legal, strict=True)]
        else:
            picks = [agent.choose(s, lg)[0] for s, lg in zip(states, legal, strict=True)]
        reg, agree = _score(dec, picks, look)
        if base is None:
            base = reg
        row = [var, f"{agree.mean():.0%}", fmt(*mean_se(reg)[:2]), fmt(*mean_se(reg - base)[:2])]
        for typ in TYPES:
            m = (dec["type"] == typ).to_numpy()
            row.append(f"{reg[m].mean():.3f}")
        rows.append(row)
    print(
        f"{len(dec)} logged decisions; regret is PIMC EV given up per decision "
        f"(double-dummy per world). Paired difference against {variants[0]}.\n"
    )
    print(_table(rows, ["Variant", "Agrees with PIMC", "Regret", f"vs {variants[0]}",
                        *[f"{t} regret" for t in TYPES]]))  # fmt: skip


# --------------------------------------------------------------------- playouts
def _play_out(game, state, agents, rng) -> float:
    """Play to the end; return the non-dealer's net points."""
    nd = 1 - state.dealer
    while not game.is_terminal(state):
        state = game.apply(state, agents[state.to_act].act(game, state, rng))
    r = game.returns(state)
    return r[nd] - r[1 - nd]


def _bid(game, seed: int, bidder: HeuristicAgent):
    state = game.new_state(np.random.default_rng(seed))
    heur, rng = bidder, np.random.default_rng(0)
    while state.trump < 0 and not game.is_terminal(state):
        state = game.apply(state, heur.act(game, state, rng))
    return state


def versus_deal(args: tuple[dict, HeuristicAgent, int, list[str], str, int]) -> dict:
    """Worker: each variant on each seat against an opponent, on one deal."""
    config, bidder, seed, variants, opponent, worlds = args
    t0 = time.perf_counter()
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = _bid(game, seed, bidder)
    nd, d = 1 - state.dealer, state.dealer
    row = {"seed": seed, "caller": "non_dealer" if state.caller == nd else "dealer"}
    opp = HeuristicAgent() if opponent == "heuristic" else PIMCAgent(n_worlds=worlds)
    if opponent == "heuristic":
        row["hh"] = _play_out(game, state, [opp, opp], None)
    for k, var in enumerate(variants):
        me = make_agent(var)
        for j, (seat, tag) in enumerate(((nd, "nd"), (d, "d"))):
            agents = [None, None]
            agents[seat], agents[1 - seat] = me, opp
            rng = np.random.default_rng([seed, k, j])
            row[f"{var}|{tag}"] = _play_out(game, state, agents, rng)
    row["seconds"] = time.perf_counter() - t0
    return row


def _git() -> dict:
    def out(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    return {"git_sha": out("git", "rev-parse", "HEAD"),
            "git_dirty": bool(out("git", "status", "--porcelain", "--untracked-files=no"))}  # fmt: skip


def _run_playouts(
    a: argparse.Namespace, opponent: str, seeds: list[int], extra: dict, bidder: HeuristicAgent
) -> None:
    config = asdict(TwoHandedEuchreConfig())
    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "playouts.csv"
    variants = a.variants.split(",") if a.variants else default_variants()
    done = set(pd.read_csv(path)["seed"]) if path.exists() else set()
    if done:
        old = list(pd.read_csv(path, nrows=0).columns)
        want = {f"{v}|{s}" for v in variants for s in ("nd", "d")}
        if not want <= set(old):
            raise SystemExit(f"{path} was run with other variants; use a new --run-id")
    todo = [s for s in seeds if s not in done]
    manifest = {"kind": "play_rules_playouts", "opponent": opponent, "config": config,
                "seeds": [seeds[0], seeds[-1]], "n_deals": len(seeds), "variants": variants,
                "worlds": a.worlds if opponent == "pimc" else None,
                "heuristic_rule": bidder.rule_name, **extra, **_git(),
                "notes": ["both seats bid with HeuristicAgent; the contract is the same "
                          "in every playout of a deal",
                          "each playout is one realization: per-deal values are noisy, "
                          "paired means are not"]}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(done)} deals done, {len(todo)} to play", flush=True)
    t0 = time.perf_counter()
    cols = None if not done else list(pd.read_csv(path, nrows=0).columns)
    jobs = [(config, bidder, s, variants, opponent, a.worlds) for s in todo]
    with ProcessPoolExecutor(a.workers) as pool, open(path, "a", newline="") as f:
        w = None
        for i, row in enumerate(pool.map(versus_deal, jobs, chunksize=a.chunk), 1):
            if w is None:
                cols = cols or list(row)
                w = csv.DictWriter(f, cols)
                if not done:
                    w.writeheader()
            w.writerow(row)
            if i % a.every == 0 or i == len(todo):
                f.flush()
                el = time.perf_counter() - t0
                print(f"{i}/{len(todo)} deals, {el:.0f} s", flush=True)
    manifest["elapsed_seconds"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def cmd_versus_heuristic(a: argparse.Namespace) -> None:
    """Play each variant against ``HeuristicAgent`` on fresh deals."""
    _run_playouts(a, "heuristic", list(range(a.start, a.start + a.n)), {}, HeuristicAgent())


def cmd_versus_pimc(a: argparse.Namespace) -> None:
    """Play each variant against ``PIMCAgent`` on the deals of a play-study run."""
    src = Path(a.results) / a.source
    seeds = sorted(pd.read_csv(src / "deals.csv")["seed"])
    if a.n:
        seeds = seeds[: a.n]
    manifest = json.loads((src / "manifest.json").read_text())
    if a.worlds != manifest["worlds"]:
        raise SystemExit(f"--worlds must match the source run ({manifest['worlds']})")
    _run_playouts(a, "pimc", seeds, {"source": a.source}, run_bidder(manifest))


# -------------------------------------------------------------------- calibrate
SITUATIONS = {
    ("caller", "non_dealer"): "called",
    ("caller", "dealer"): "stuck",
    ("defender", "non_dealer"): "passed",
    ("defender", "dealer"): "dealer_defending",
}
"""dict: The opponent's bid situation, by (their role, their seat)."""


def calibrate_deal(args: tuple[dict, HeuristicAgent, int]) -> list[dict]:
    """Worker: self-play one deal with :class:`RulePlayAgent`; log trump odds vs truth."""
    config, bidder, seed = args
    game = TwoHandedEuchre(TwoHandedEuchreConfig(**config))
    state = _bid(game, seed, bidder)
    agent = RulePlayAgent()
    rows = []
    while not game.is_terminal(state):
        p, opp = state.to_act, 1 - state.to_act
        odds = opponent_trump_odds(state, p)
        if odds["opp_hand"] > 0:
            t = trump_tables(state.trump)
            role = "caller" if state.caller == opp else "defender"
            seat = "dealer" if state.dealer == opp else "non_dealer"
            rows.append({"seed": seed, "situation": SITUATIONS[(role, seat)],
                         "trick": sum(state.tricks_won) + 1, **odds,
                         "true_opp_trumps": popcount(state.hands[opp] & t.trump_mask)})  # fmt: skip
        state = game.apply(state, agent.act(game, state, None))
    return rows


def cmd_calibrate(a: argparse.Namespace) -> None:
    """Phase 3: the uniform model's opponent-trump odds against the real hands, by bid."""
    out = Path(a.results) / a.run_id
    path = out / "calibration.csv"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        config = asdict(TwoHandedEuchreConfig())
        bidder = HeuristicAgent(call_rule=a.call_rule, suit_rule=a.suit_rule)
        jobs = [(config, bidder, s) for s in range(a.start, a.start + a.n)]
        with ProcessPoolExecutor(a.workers) as pool:
            rows = [r for got in pool.map(calibrate_deal, jobs, chunksize=200) for r in got]
        pd.DataFrame(rows).to_csv(path, index=False)
        manifest = {"kind": "play_rules_calibration", "config": config,
                    "seeds": [a.start, a.start + a.n - 1], "n_deals": a.n,
                    "heuristic_rule": bidder.rule_name, "play": "RulePlayAgent self-play",
                    **_git()}  # fmt: skip
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    df = pd.read_csv(path)
    print(
        f"{df['seed'].nunique()} deals, {len(df)} decisions (both seats, every card "
        "played while the opponent holds cards in hand)\n"
    )
    print("## Uniform odds against the opponent's real hand, by the opponent's bid\n")
    bands = [-0.01, 0.0001, 0.25, 0.5, 0.75, 0.9, 1.0]
    df["band"] = pd.cut(df["p_opp_trump"], bands)
    rows = []
    for (sit, band), g in df.groupby(["situation", "band"], observed=True):
        if band.right <= 0.0001:
            continue
        has = g["true_opp_trumps"] > 0
        p = has.mean()
        rows.append([sit, str(band), len(g), f"{g['p_opp_trump'].mean():.0%}",
                     f"{p:.0%} ± {np.sqrt(p * (1 - p) / len(g)):.0%}",
                     f"{g['exp_opp_trumps'].mean():.2f}", f"{g['true_opp_trumps'].mean():.2f}"])  # fmt: skip
    print(_table(rows, ["Opponent", "Model band", "n", "Model: has trump", "Actual",
                        "Model: E[trumps]", "Actual mean"]))  # fmt: skip
    print("\n## Extra trumps in the opponent's hand over the uniform model, by trick\n")
    rows = []
    df["excess"] = df["true_opp_trumps"] - df["exp_opp_trumps"]
    tb = pd.cut(df["trick"], [0, 3, 6, 9, 12], labels=["1-3", "4-6", "7-9", "10-12"])
    for sit in SITUATIONS.values():
        g = df[df["situation"] == sit]
        per_deal = g.groupby("seed")["excess"].mean()  # deals are independent, rows not
        row = [sit, len(g), fmt(*mean_se(per_deal)[:2])]
        for lab in ("1-3", "4-6", "7-9", "10-12"):
            row.append(f"{g.loc[tb[g.index] == lab, 'excess'].mean():+.2f}")
        rows.append(row)
    print("SE from per-deal means (decisions within a deal are correlated).\n")
    print(_table(rows, ["Opponent", "n", "Extra trumps (mean ± SE)", "tricks 1-3", "4-6",
                        "7-9", "10-12"]))  # fmt: skip
    print("\n## Trump-weighted model, fitted by maximum likelihood\n")
    print(
        "Each unseen trump is w times as likely as another unseen card to be in the "
        "opponent's hand (Fisher's noncentral hypergeometric; w = 1 is the uniform model). "
        "Fitted on even seeds, scored on odd seeds.\n"
    )
    rows = []
    for sit in SITUATIONS.values():
        g = df[(df["situation"] == sit) & (df["opp_allowed_trumps"] > 0)]
        fit, test = g[g["seed"] % 2 == 0], g[g["seed"] % 2 == 1]
        w = fit_trump_weight(fit)
        has = (test["true_opp_trumps"] > 0).to_numpy()
        p1, pw = trump_weight_odds(test, 1.0), trump_weight_odds(test, w)
        rows.append([sit, len(g), f"{w:.2f}", f"{has.mean():.0%}", f"{p1.mean():.0%}",
                     f"{pw.mean():.0%}", f"{np.mean((p1 - has) ** 2):.4f}",
                     f"{np.mean((pw - has) ** 2):.4f}"])  # fmt: skip
    print(_table(rows, ["Opponent", "n", "w", "Actual: has trump", "Uniform model",
                        "Weighted model", "Brier, uniform", "Brier, weighted"]))  # fmt: skip


def _fisher_pmf(hand: int, allowed: int, trumps: int, w: float) -> np.ndarray:
    """Distribution of trumps in a hand of ``hand`` cards drawn from ``allowed`` unseen
    cards holding ``trumps`` trumps, each trump ``w`` times as likely to be drawn."""
    from math import comb

    xs = range(max(0, hand - (allowed - trumps)), min(hand, trumps) + 1)
    pmf = np.zeros(min(hand, trumps) + 1)
    for x in xs:
        pmf[x] = comb(trumps, x) * comb(allowed - trumps, hand - x) * w**x
    return pmf / pmf.sum()


def trump_weight_odds(g: pd.DataFrame, w: float) -> np.ndarray:
    """Chance the opponent's hand holds trump under trump weight ``w``, per row."""
    return np.array([1.0 - _fisher_pmf(h, a, u, w)[0] for h, a, u in
                     zip(g["opp_hand"], g["opp_allowed"], g["opp_allowed_trumps"], strict=True)])  # fmt: skip


def fit_trump_weight(g: pd.DataFrame) -> float:
    """Maximum-likelihood trump weight ``w`` for the true trump counts in ``g``."""
    keys = list(zip(g["opp_hand"], g["opp_allowed"], g["opp_allowed_trumps"],
                    g["true_opp_trumps"], strict=True))  # fmt: skip
    counts = pd.Series(keys).value_counts()
    best, best_ll = 1.0, -np.inf
    for w in np.exp(np.linspace(np.log(0.25), np.log(8), 141)):
        ll = sum(n * np.log(_fisher_pmf(h, a, u, w)[x]) for (h, a, u, x), n in counts.items())
        if ll > best_ll:
            best, best_ll = float(w), ll
    return best


def cmd_analyse(a: argparse.Namespace) -> None:
    """Print paired gains of each variant over the heuristic (and PIMC, if available)."""
    out = Path(a.results) / a.run_id
    man = json.loads((out / "manifest.json").read_text())
    df = pd.read_csv(out / "playouts.csv")
    variants = man["variants"]
    if man["opponent"] == "heuristic":
        base_nd, base_d, label = df["hh"], df["hh"], "heuristic vs heuristic"
    else:
        src = pd.read_csv(Path(a.results) / man["source"] / "deals.csv").set_index("seed")
        src = src.loc[df["seed"]].reset_index()
        base_nd, base_d, label = src["hp_net"], src["ph_net"], "heuristic vs PIMC (source run)"
        pimc_gain = ((src["pp_net"] - src["hp_net"]) + (src["ph_net"] - src["pp_net"])) / 2
    print(
        f"{len(df)} deals against {man['opponent']}; gains in net points per deal over "
        f"{label}, paired on the deal; 'either seat' is the mean of the two seats.\n"
    )
    rows = []
    for var in variants:
        nd = df[f"{var}|nd"] - base_nd  # non-dealer seat: variant's net minus baseline's
        d = base_d - df[f"{var}|d"]  # dealer seat: the non-dealer's net falls when we gain
        both = (nd + d) / 2
        row = [var, fmt(*mean_se(nd)[:2]), fmt(*mean_se(d)[:2]), fmt(*mean_se(both)[:2])]
        if man["opponent"] == "pimc":
            m = mean_se(both)[0]
            row.append(f"{m / pimc_gain.mean():.0%}")
        rows.append(row)
    heads = ["Variant", "non-dealer seat", "dealer seat", "either seat"]
    if man["opponent"] == "pimc":
        heads.append("share of PIMC's gain")
        print(
            f"PIMC's own gain over the heuristic against PIMC on these deals: "
            f"{fmt(*mean_se(pimc_gain)[:2])}\n"
        )
    print(_table(rows, heads))
    if "default" in variants:
        print("\nAgainst the default variant (paired):\n")
        ref = (df["default|nd"] - df["default|d"]) / 2
        rows = []
        for var in variants:
            if var == "default":
                continue
            x = (df[f"{var}|nd"] - df[f"{var}|d"]) / 2 - ref
            rows.append([var, fmt(*mean_se(x)[:2])])
        print(_table(rows, ["Variant", "minus default, either seat"]))
    print(f"\nSeconds per deal (one core): {df['seconds'].mean():.2f}")


def main() -> None:
    """Parse arguments and run a subcommand."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    sub = ap.add_subparsers(required=True)
    f = sub.add_parser("fit")
    f.add_argument("run_id")
    f.add_argument("--depth", type=int, default=2)
    f.set_defaults(func=cmd_fit)
    r = sub.add_parser("regret")
    r.add_argument("run_id")
    r.add_argument("--variants", default="")
    r.set_defaults(func=cmd_regret)
    for name, func in (("versus-heuristic", cmd_versus_heuristic),
                       ("versus-pimc", cmd_versus_pimc)):  # fmt: skip
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--variants", default="")
        p.add_argument("--n", type=int, default=0 if name == "versus-pimc" else 20000)
        p.add_argument("--start", type=int, default=0)
        p.add_argument("--worlds", type=int, default=100)
        p.add_argument("--chunk", type=int, default=50 if name == "versus-heuristic" else 1)
        p.add_argument("--every", type=int, default=1000 if name == "versus-heuristic" else 20)
        if name == "versus-pimc":
            p.add_argument("--source", required=True)
        p.set_defaults(func=func)
    c = sub.add_parser("calibrate")
    c.add_argument("--run-id", required=True)
    c.add_argument("--n", type=int, default=20000)
    c.add_argument("--start", type=int, default=300000)
    c.add_argument("--call-rule", default="count", choices=["count", "strength"])
    c.add_argument("--suit-rule", default="linear", choices=["linear", "strength"])
    c.set_defaults(func=cmd_calibrate)
    s = sub.add_parser("analyse")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_analyse)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
