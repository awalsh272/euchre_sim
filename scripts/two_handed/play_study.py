"""Card-play study: log PIMC play decisions and measure what good play is worth.

Usage::

    uv run python scripts/two_handed/play_study.py run --n 2000 --worlds 100 --run-id play_2k_w100 \\
        [--start 0] [--workers 10]
    uv run --with tabulate --with scikit-learn python scripts/two_handed/play_study.py analyse \\
        play_2k_w100

Each deal (seed ``start + i``, dealt as in ``cardsim study``) is bid by
``HeuristicAgent`` on both seats, then played out four times with the same contract:

- ``pp``: :class:`PIMCAgent` on both seats (decisions logged);
- ``ph``: PIMC non-dealer against a heuristic dealer (PIMC decisions logged);
- ``hp``: heuristic non-dealer against a PIMC dealer (PIMC decisions logged);
- ``hh``: heuristic on both seats.

``ph - hh`` is what PIMC play is worth to the non-dealer seat over the heuristic's play,
``hh - hp`` the same for the dealer seat, paired on the deal.

``decisions.csv`` also records ``true_opp_trumps`` (trumps really in the opponent's
hand, for calibrating the uniform-world odds) and ``stuck`` (the dealer was stuck).

Every PIMC decision with more than one legal card is logged with the visible-card
features of :mod:`cardsim.analysis.two_handed.play_features`: one row per decision in
``decisions.csv`` and one row per legal card in ``candidates.csv`` (its PIMC EV, mean
tricks for the player, and features). ``deals.csv`` holds the four playouts' net
points. Rows are appended as deals finish, so an interrupted run resumes.

The PIMC EVs are double-dummy per world (strategy fusion): they flatter plays whose
value depends on seeing hidden cards, and they put no value on information a play
gives away or gains (turning up a face-down card). Fitted rules are judged by playouts,
never by these EVs alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cardsim.analysis.play import recommend_play
from cardsim.analysis.two_handed.play_features import candidate_features, decision_features
from cardsim.core.cards import popcount
from cardsim.games.euchre.rules import SUIT_NAMES, trump_tables
from cardsim.games.euchre.two_handed.agents import HeuristicAgent
from cardsim.games.euchre.two_handed.config import TwoHandedEuchreConfig
from cardsim.games.euchre.two_handed.game import TwoHandedEuchre

sys.path.insert(0, str(Path(__file__).parent))
from study_common import fmt, mean_se

PLAYOUTS = ("pp", "ph", "hp", "hh")
DEAL_COLUMNS = ["seed", "dealer", "caller", "trump", "caller_seat",
                *(f"{p}_net" for p in PLAYOUTS), *(f"{p}_caller_tricks" for p in PLAYOUTS),
                "seconds"]  # fmt: skip


class LoggingPIMC:
    """PIMC play agent (as ``PIMCAgent``) that logs every decision it makes.

    Parameters
    ----------
    worlds : int
        Worlds per decision.
    tag : str
        Playout label written to each record.
    seed : int
        Deal seed written to each record.
    tricks_to_make : int
        For the ``need`` feature.
    """

    def __init__(self, worlds: int, tag: str, seed: int, tricks_to_make: int) -> None:
        self.worlds, self.tag, self.seed, self.to_make = worlds, tag, seed, tricks_to_make
        self.decisions: list[dict] = []
        self.candidates: list[dict] = []
        self._bidder = HeuristicAgent()

    def act(self, game, state, rng) -> int:
        """Choose a card by PIMC (ties as ``PIMCAgent``) and log the decision."""
        if game.is_terminal(state) or state.trump < 0:
            return self._bidder.act(game, state, rng)
        legal = game.legal_actions(state)
        if len(legal) == 1:
            return legal[0]
        rec = recommend_play(game, state, n_samples=self.worlds, rng=rng)
        p = state.to_act
        sign = 1.0 if p == state.caller else -1.0

        def key(a) -> tuple[float, float, int]:
            return (a.metrics["ev"].mean, sign * a.metrics["caller_tricks"].mean, -a.action)

        ranked = sorted(rec.result.actions, key=key, reverse=True)
        choice = ranked[0].action
        did = f"{self.seed}-{self.tag}-{p}-{len(self.decisions)}"
        feats = decision_features(state, p, tricks_to_make=self.to_make)
        best_ev = ranked[0].metrics["ev"].mean
        second = ranked[1].metrics["ev"].mean
        cand = candidate_features(state, p, choice)
        self.decisions.append({
            "decision": did, "seed": self.seed, "playout": self.tag, "player": p,
            **feats, "n_legal": len(legal), "n_worlds": rec.result.n_worlds,
            "choice": cand["card"], "choice_source": cand["source"],
            "choice_cls": cand["cls"], "best_ev": best_ev, "margin": best_ev - second,
            "stuck": int(state.caller == state.dealer),
            "true_opp_trumps": popcount(state.hands[1 - p] & trump_tables(state.trump).trump_mask),
        })  # fmt: skip
        for a in rec.result.actions:
            ev = a.metrics["ev"]
            tricks = a.metrics["caller_tricks"].mean
            self.candidates.append({
                "decision": did, **candidate_features(state, p, a.action),
                "ev": ev.mean, "ev_se": ev.std_err,
                "my_tricks": tricks if sign > 0 else 12 - tricks,
                "regret": best_ev - ev.mean, "chosen": int(a.action == choice),
            })  # fmt: skip
        return choice


def _play_out(game, state, agents, rng):
    while not game.is_terminal(state):
        state = game.apply(state, agents[state.to_act].act(game, state, rng))
    return state


def play_deal(args: tuple[dict, int, int]) -> tuple[dict, list[dict], list[dict]]:
    """Worker: the four playouts of one deal, plus the logged PIMC decisions."""
    config, seed, worlds = args
    t0 = time.perf_counter()
    cfg = TwoHandedEuchreConfig(**config)
    game = TwoHandedEuchre(cfg)
    state = game.new_state(np.random.default_rng(seed))
    heur = HeuristicAgent()
    rng = np.random.default_rng(0)
    while state.trump < 0:  # both seats bid with the heuristic
        state = game.apply(state, heur.act(game, state, rng))
    nd, d = 1 - state.dealer, state.dealer
    row = {"seed": seed, "dealer": d, "caller": "non_dealer" if state.caller == nd else "dealer",
           "trump": SUIT_NAMES[state.trump], "caller_seat": state.caller}  # fmt: skip
    decisions, candidates = [], []
    for k, tag in enumerate(PLAYOUTS):
        agents: list = [None, None]
        for seat, kind in ((nd, tag[0]), (d, tag[1])):
            agents[seat] = (LoggingPIMC(worlds, tag, seed, cfg.tricks_to_make)
                            if kind == "p" else heur)  # fmt: skip
        end = _play_out(game, state, agents, np.random.default_rng([seed, k]))
        r = game.returns(end)
        row[f"{tag}_net"] = r[nd] - r[d]
        row[f"{tag}_caller_tricks"] = end.tricks_won[end.caller]
        for a in agents:
            if isinstance(a, LoggingPIMC):
                decisions += a.decisions
                candidates += a.candidates
                a.decisions, a.candidates = [], []
    row["seconds"] = time.perf_counter() - t0
    return row, decisions, candidates


def _git() -> dict:
    def out(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    return {"git_sha": out("git", "rev-parse", "HEAD"),
            "git_dirty": bool(out("git", "status", "--porcelain", "--untracked-files=no"))}  # fmt: skip


def _append(path: Path, rows: list[dict], header: list[str] | None) -> list[str]:
    if not rows:
        return header or []
    cols = header or list(rows[0])
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, cols)
        if new:
            w.writeheader()
        w.writerows(rows)
    return cols


def cmd_run(a: argparse.Namespace) -> None:
    """Play deals ``start .. start+n-1``."""
    config = asdict(TwoHandedEuchreConfig())
    out = Path(a.results) / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    deals = out / "deals.csv"
    done = set(pd.read_csv(deals)["seed"]) if deals.exists() else set()
    seeds = list(range(a.start, a.start + a.n))
    todo = [s for s in seeds if s not in done]
    manifest = {
        "kind": "play_study",
        "config": config,
        "seeds": [seeds[0], seeds[-1]],
        "n_deals": len(seeds),
        "worlds": a.worlds,
        "workers": a.workers,
        "heuristic_rule": HeuristicAgent().rule_name,
        **_git(),
        "notes": [
            "both seats bid with HeuristicAgent; the contract is the same in all four playouts",
            "PIMC players choose from their own view only; PIMC EVs are double-dummy per "
            "world (strategy fusion) and value no information effects",
            "each playout is one realization: per-deal values are noisy, means are not",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(done)} deals done, {len(todo)} to play", flush=True)
    t0 = time.perf_counter()
    cols: dict[str, list[str] | None] = {"decisions": None, "candidates": None}
    for name in cols:
        p = out / f"{name}.csv"
        if p.exists():
            cols[name] = list(pd.read_csv(p, nrows=0).columns)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [(config, s, a.worlds) for s in todo]
        for i, (row, dec, cand) in enumerate(pool.map(play_deal, jobs, chunksize=1), 1):
            # decisions first, deal row last: a deal counts as done only when complete
            cols["decisions"] = _append(out / "decisions.csv", dec, cols["decisions"])
            cols["candidates"] = _append(out / "candidates.csv", cand, cols["candidates"])
            _append(deals, [row], DEAL_COLUMNS)
            if i % 10 == 0 or i == len(todo):
                el = time.perf_counter() - t0
                print(f"{i}/{len(todo)} deals, {el:.0f} s, {el / i:.2f} s/deal wall",
                      flush=True)  # fmt: skip
    manifest["elapsed_seconds"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------- analyse
def load_log(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read a run's deals, decisions and candidates, with unique decision ids.

    Runs logged before December 2026 gave both PIMC seats of a ``pp`` playout the same
    ids (``seed-playout-i``). Candidate rows follow the decision rows in file order,
    ``n_legal`` rows each, so ids are rebuilt as ``seed-playout-player-i`` from the
    decisions file and repeated onto the candidates.

    Parameters
    ----------
    out : pathlib.Path
        Run directory.

    Returns
    -------
    tuple of pandas.DataFrame
        ``deals``, ``decisions`` and ``candidates`` (only finished deals).
    """
    deals = pd.read_csv(out / "deals.csv")
    dec = pd.read_csv(out / "decisions.csv", keep_default_na=False)
    cand = pd.read_csv(out / "candidates.csv", keep_default_na=False)
    if len(cand) != dec["n_legal"].sum():
        raise ValueError(f"{out}: candidates do not line up with decisions")
    parts = dec["decision"].str.split("-")
    if parts.str.len().eq(3).all():  # old ids: add the player
        dec["decision"] = (parts.str[0] + "-" + parts.str[1] + "-" + dec["player"].astype(str)
                           + "-" + parts.str[2])  # fmt: skip
    cand["decision"] = np.repeat(dec["decision"].to_numpy(), dec["n_legal"].to_numpy())
    if dec["decision"].duplicated().any():
        raise ValueError(f"{out}: duplicate decision ids")
    dec = dec[dec["seed"].isin(deals["seed"])]
    cand = cand[cand["decision"].isin(dec["decision"])]
    return deals, dec, cand


def _table(rows: list[list], headers: list[str]) -> str:
    from tabulate import tabulate

    return tabulate(rows, headers, tablefmt="github", disable_numparse=True)


def _rate(x: pd.Series) -> str:
    p, n = x.mean(), len(x)
    return f"{p:.0%} ± {np.sqrt(p * (1 - p) / n):.0%}" if n >= 30 else "too few"


def cmd_analyse(a: argparse.Namespace) -> None:
    """Print the pilot tables."""
    out = Path(a.results) / a.run_id
    deals, dec, cand = load_log(out)
    n = len(deals)
    print(f"{n} deals, {len(dec)} logged decisions, {len(cand)} candidate cards\n")

    print("## What PIMC play is worth over the heuristic's play (net points per deal)\n")
    rows = []
    nd_gain = deals["ph_net"] - deals["hh_net"]
    d_gain = deals["hh_net"] - deals["hp_net"]
    for lab, x in [("non-dealer seat: ph - hh", nd_gain), ("dealer seat: hh - hp", d_gain),
                   ("either seat (mean of the two)", (nd_gain + d_gain) / 2)]:  # fmt: skip
        rows.append([lab, fmt(*mean_se(x)[:2])])
    for who in ("non_dealer", "dealer"):
        g = deals["caller"] == who
        caller_gain, defender_gain = (nd_gain, d_gain) if who == "non_dealer" else (d_gain, nd_gain)
        rows.append([f"{who} called (n={g.sum()}): PIMC as caller",
                     fmt(*mean_se(caller_gain[g])[:2])])  # fmt: skip
        rows.append([f"{who} called (n={g.sum()}): PIMC as defender",
                     fmt(*mean_se(defender_gain[g])[:2])])  # fmt: skip
    print(_table(rows, ["Comparison", "Gain ± SE"]))

    pp = dec[dec["playout"] == "pp"]
    print(f"\n## Leads (PIMC vs PIMC, n={int(pp['leading'].sum())})\n")
    lead = pp[pp["leading"] == 1]
    rows = []
    for (role, bt), g in lead.groupby(["role", lead["my_boss_trumps"].clip(upper=2)]):
        rows.append([role, f"{bt}{'+' if bt == 2 else ''}", len(g),
                     _rate(g["choice_cls"].isin(["trump_boss", "trump"])),
                     _rate(g["choice_cls"] == "trump_boss"), _rate(g["choice_cls"] == "off_boss"),
                     _rate(g["choice_source"] != "hand")])  # fmt: skip
    print(_table(rows, ["Role", "Boss trumps held", "n", "Leads trump", "Leads boss trump",
                        "Leads off-suit boss", "From a stack"]))  # fmt: skip

    print("\n## Source of the card played, by class (PIMC vs PIMC, all decisions)\n")
    rows = []
    for cls, g in pp.groupby("choice_cls"):
        rows.append([cls, len(g)] + [f"{(g['choice_source'] == s).mean():.0%}"
                                     for s in ("hand", "covered", "bare")])  # fmt: skip
    print(_table(rows, ["Class played", "n", "hand", "covered stack", "bare stack"]))

    print("\n## Near-ties between sources (same class, |EV gap| < 0.02)\n")
    c = cand.merge(dec[["decision", "playout", "leading"]], on="decision")
    c = c[c["playout"] == "pp"]
    best = c[c["chosen"] == 1].set_index("decision")
    alt = c[c["chosen"] == 0].merge(
        best[["cls", "source"]].add_suffix("_best"), left_on="decision", right_index=True
    )
    alt = alt[(alt["cls"] == alt["cls_best"]) & (alt["source"] != alt["source_best"])]
    alt = alt[alt["regret"] < 0.02]
    print(
        f"{alt['decision'].nunique()} of {len(pp)} decisions have a same-class card from "
        "another source within 0.02 EV: PIMC cannot tell these apart, so the choice "
        "between them is for the A/B playouts."
    )

    print("\n## Following (PIMC vs PIMC)\n")
    fol = pp[pp["leading"] == 0]
    rows = []
    for (lt, cf), g in fol.groupby(["led_trump", "can_follow"]):
        wins = cand[cand["decision"].isin(g["decision"]) & (cand["chosen"] == 1)]["wins"]
        rows.append(["trump" if lt else "off-suit", "yes" if cf else "no", len(g),
                     _rate(wins), _rate(g["choice_cls"].isin(["trump", "trump_boss"]))])  # fmt: skip
    print(_table(rows, ["Led", "Can follow", "n", "Wins the trick", "Plays trump"]))

    print("\n## Opponent's hand holds trump (uniform model) vs what PIMC leads\n")
    lead = lead.assign(band=pd.cut(lead["p_opp_trump"], [-0.01, 0.0001, 0.5, 0.8, 1.0],
                                   labels=["0 (none possible)", "<50%", "50-80%", ">80%"]))  # fmt: skip
    rows = []
    for (role, band), g in lead.groupby(["role", "band"], observed=True):
        rows.append([role, band, len(g), _rate(g["choice_cls"].isin(["trump", "trump_boss"]))])
    print(_table(rows, ["Role", "P(opp hand has trump)", "n", "Leads trump"]))

    print("\n## Calibration: uniform odds vs the opponent's real hand (all logged decisions)\n")
    cal = dec[dec["opp_hand"] > 0].assign(
        band=pd.cut(dec["p_opp_trump"], [-0.01, 0.0001, 0.25, 0.5, 0.75, 0.9, 1.0])
    )
    rows = []
    for (role, band), g in cal.groupby(["role", "band"], observed=True):
        opp = "caller" if role == "defender" else "defender"
        rows.append([opp, str(band), len(g), f"{g['p_opp_trump'].mean():.0%}",
                     _rate(g["true_opp_trumps"] > 0), f"{g['exp_opp_trumps'].mean():.2f}",
                     f"{g['true_opp_trumps'].mean():.2f}"])  # fmt: skip
    print(_table(rows, ["Opponent is", "Odds band", "n", "Model: has trump", "Actual",
                        "Model: E[trumps]", "Actual mean"]))  # fmt: skip

    print(f"\nSeconds per deal (four playouts, one core): {deals['seconds'].mean():.1f}")


def main() -> None:
    """Parse arguments and run a subcommand."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--worlds", type=int, default=100)
    r.add_argument("--workers", type=int, default=os.cpu_count())
    r.add_argument("--run-id", required=True)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("analyse")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_analyse)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
